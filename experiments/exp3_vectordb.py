"""Experiment 3 (performance row) - vector database comparison on the study corpus.

    python -m experiments.exp3_vectordb run [--validation]

Measures, for FAISS, ChromaDB, Qdrant (embedded local mode) and LanceDB:
ingestion time, top-10 query latency (median and 95th percentile), peak resident
memory and index size on disk. The vectors are the framework embedding of the
study corpus itself, so the collection is small (tens of chunks, not the
10,000-chunk slice of the original plan). At this size the differences between
engines are expected to be near the measurement floor; the table reports them
as measured and the paper must say so. Each engine runs in its own process,
five repeats, and the median over repeats is reported.
"""

from __future__ import annotations

import argparse
import csv
import shutil
import subprocess
import sys
import time

import numpy as np

from . import common as C
from .exp4_embeddings import PeakRSS

ENGINES = ["faiss", "chromadb", "qdrant", "lancedb"]
REPEATS, TOP = 5, 10


def _dir_mb(p) -> float:
    return round(sum(f.stat().st_size for f in p.rglob("*") if f.is_file()) / 2**20, 4) if p.exists() else 0.0


def _bench(engine: str, D: np.ndarray, Q: np.ndarray, ids: list[str], work) -> dict:
    """Ingest D, then run every query in Q; returns timings. Raises ImportError if the engine is absent."""
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)
    if engine == "faiss":
        import faiss

        t0 = time.perf_counter()
        index = faiss.IndexFlatIP(D.shape[1])
        index.add(D)
        faiss.write_index(index, str(work / "index.faiss"))
        ingest = time.perf_counter() - t0
        search = lambda q: index.search(q[None, :], TOP)
    elif engine == "chromadb":
        import chromadb

        t0 = time.perf_counter()
        col = chromadb.PersistentClient(path=str(work)).create_collection("bench", metadata={"hnsw:space": "cosine"})
        col.add(ids=ids, embeddings=D.tolist())
        ingest = time.perf_counter() - t0
        search = lambda q: col.query(query_embeddings=[q.tolist()], n_results=TOP)
    elif engine == "qdrant":
        from qdrant_client import QdrantClient
        from qdrant_client.models import Distance, PointStruct, VectorParams

        t0 = time.perf_counter()
        cl = QdrantClient(path=str(work))
        cl.create_collection("bench", vectors_config=VectorParams(size=D.shape[1], distance=Distance.COSINE))
        cl.upsert("bench", [PointStruct(id=i, vector=v.tolist(), payload={"chunk_id": ids[i]}) for i, v in enumerate(D)])
        ingest = time.perf_counter() - t0
        search = lambda q: cl.query_points("bench", query=q.tolist(), limit=TOP)
    elif engine == "lancedb":
        import lancedb

        t0 = time.perf_counter()
        tbl = lancedb.connect(str(work)).create_table("bench", data=[{"chunk_id": ids[i], "vector": v.tolist()} for i, v in enumerate(D)])
        ingest = time.perf_counter() - t0
        search = lambda q: tbl.search(q.tolist()).limit(TOP).to_list()
    else:
        raise ValueError(engine)
    for q in Q[:3]:
        search(q)  # warm-up, not timed
    lat = []
    for q in Q:
        t0 = time.perf_counter()
        search(q)
        lat.append(1000 * (time.perf_counter() - t0))
    return {"ingest_ms": 1000 * ingest, "query_ms_p50": float(np.median(lat)), "query_ms_p95": float(np.quantile(lat, 0.95)),
            "index_mb": _dir_mb(work)}


def run_one(engine: str, validation: bool) -> None:
    out = C.results_dir("exp3", validation)
    D, Q = np.load(out / "doc_vectors.npy"), np.load(out / "query_vectors.npy")
    ids = (out / "ids.txt").read_text(encoding="utf-8").splitlines()
    mem = PeakRSS()
    try:
        reps = [_bench(engine, D, Q, ids, out / "work" / f"{engine}_{r}") for r in range(REPEATS)]
    except ImportError as e:
        C.append_jsonl(out / "results.jsonl", {"engine": engine, "status": f"not installed ({e.name})"})
        return
    row = {"engine": engine, "status": "ok", "n_vectors": int(D.shape[0]), "dim": int(D.shape[1]), "n_queries": int(Q.shape[0]),
           "repeats": REPEATS, "peak_rss_mb": mem.stop()}
    # growth over the runner's own baseline, which is what the engine itself added
    row["rss_growth_mb"] = round(max(0.0, row["peak_rss_mb"] - mem.start_mb), 1)
    for k in reps[0]:
        row[k] = float(np.median([r[k] for r in reps]))
        row[k + "_min"], row[k + "_max"] = float(min(r[k] for r in reps)), float(max(r[k] for r in reps))
    C.append_jsonl(out / "results.jsonl", row)
    print(f"{engine}: ingest {row['ingest_ms']:.1f} ms  query p50 {row['query_ms_p50']:.3f} ms  peak RSS {row['peak_rss_mb']} MB")


def run(validation: bool) -> None:
    from opera_rag.embed import build_embedder

    out = C.results_dir("exp3", validation)
    chunks = C.load_chunks(validation)
    qs = C.load_questions(validation, 200)
    emb = build_embedder(C.embedding_cfg(validation))
    D = np.asarray(emb.encode_documents([c.text for c in chunks]), dtype=np.float32)
    Q = np.vstack([emb.encode_query(q["question"]) for q in qs]).astype(np.float32)
    np.save(out / "doc_vectors.npy", D), np.save(out / "query_vectors.npy", Q)
    (out / "ids.txt").write_text("\n".join(c.chunk_id for c in chunks), encoding="utf-8")
    (out / "results.jsonl").unlink(missing_ok=True)
    for engine in ENGINES:
        cmd = [sys.executable, "-m", "experiments.exp3_vectordb", "one", "--engine", engine] + (["--validation"] if validation else [])
        subprocess.run(cmd, cwd=C.ROOT)
    shutil.rmtree(out / "work", ignore_errors=True)
    rows = C.read_jsonl(out / "results.jsonl")
    with (out / "table_vectordb.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["engine", "status", "n_vectors", "dim", "ingest_ms", "query_ms_p50", "query_ms_p95", "peak_rss_mb", "rss_growth_mb", "index_mb"])
        for r in rows:
            w.writerow([r["engine"], r["status"]] + [round(r[k], 4) if isinstance(r.get(k), float) else r.get(k, "")
                                                    for k in ("n_vectors", "dim", "ingest_ms", "query_ms_p50", "query_ms_p95", "peak_rss_mb", "rss_growth_mb", "index_mb")])
    C.write_manifest(out, validation, {"embedding": emb.model_id, "n_vectors": int(D.shape[0]),
                                       "note": "peak_rss_mb is the whole runner process; rss_growth_mb is its growth after the vectors were loaded, i.e. what the engine added."})
    print(f"wrote {out / 'table_vectordb.csv'}")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=["run", "one"])
    p.add_argument("--engine", choices=ENGINES)
    p.add_argument("--validation", action="store_true")
    a = p.parse_args(argv)
    run(a.validation) if a.cmd == "run" else run_one(a.engine, a.validation)


if __name__ == "__main__":
    main()
