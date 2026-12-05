"""Experiment 4 (re-run to specification) - embedding model comparison with nDCG@10.

    python -m experiments.exp4_embeddings run [--validation]
    python -m experiments.exp4_embeddings analyze

Retrieval-only: no generator and no judge. Each model embeds the same chunks and
the full question set; relevance labels are the chunks each question was written
from. Exact cosine search, so the vector store plays no part in the comparison.
Each model runs in its own process so that peak memory is attributable to it.

Reports nDCG@10, Recall@5, MRR@10, encode latency per chunk, query latency,
dimensionality and peak resident memory. Adds snowflake-arctic-embed-m-v1.5,
which the 2026-01 benchmark omitted.
"""

from __future__ import annotations

import argparse
import csv
import subprocess
import sys
import time

import numpy as np

from . import common as C

BGE_Q = "Represent this sentence for searching relevant passages: "
# name: (backend, model id, query prefix, document prefix)
MODELS = {
    "snowflake-arctic-embed-m-v1.5": ("st", C.ARCTIC, C.ARCTIC_PREFIX, ""),
    "bge-small-en-v1.5": ("st", "BAAI/bge-small-en-v1.5", BGE_Q, ""),
    "bge-base-en-v1.5": ("st", "BAAI/bge-base-en-v1.5", BGE_Q, ""),
    "e5-small-v2": ("st", "intfloat/e5-small-v2", "query: ", "passage: "),
    "e5-base-v2": ("st", "intfloat/e5-base-v2", "query: ", "passage: "),
    "all-MiniLM-L6-v2": ("st", "sentence-transformers/all-MiniLM-L6-v2", "", ""),
    "nomic-embed-text": ("ollama", "nomic-embed-text", "search_query: ", "search_document: "),
}


class PeakRSS:
    """Samples this process's resident memory every 20 ms and keeps the maximum.

    Sampling is used instead of ru_maxrss because on Linux that counter is inherited
    from the parent process across exec, which would credit every child with the
    parent's peak.
    """

    def __init__(self):
        import threading

        import psutil

        self._p, self.peak, self._stop = psutil.Process(), 0.0, threading.Event()
        self.start_mb = self._p.memory_info().rss / 2**20
        self._t = threading.Thread(target=self._loop, daemon=True)
        self._t.start()

    def _loop(self):
        while not self._stop.is_set():
            self.peak = max(self.peak, self._p.memory_info().rss / 2**20)
            self._stop.wait(0.02)

    def stop(self) -> float:
        self._stop.set()
        self._t.join()
        self.peak = max(self.peak, self._p.memory_info().rss / 2**20)
        return round(self.peak, 1)


def _encode(backend, model_id, texts, validation, fit_on=None):
    if validation:
        from opera_rag.embed import build_embedder

        emb = build_embedder(C.embedding_cfg(True))
        emb.encode_documents(fit_on or texts)
        return np.vstack([emb.encode_query(t) for t in texts]) if fit_on else emb.encode_documents(texts)
    if backend == "ollama":
        import requests

        out = []
        for i in range(0, len(texts), 16):
            r = requests.post(f"{C.OLLAMA}/api/embed", json={"model": model_id, "input": texts[i:i + 16]}, timeout=600)
            r.raise_for_status()
            out += r.json()["embeddings"]
        v = np.asarray(out, dtype=np.float32)
        return v / np.linalg.norm(v, axis=1, keepdims=True)
    from sentence_transformers import SentenceTransformer

    global _ST
    if "_ST" not in globals():
        _ST = SentenceTransformer(model_id)
    return np.asarray(_ST.encode(texts, batch_size=16, normalize_embeddings=True, show_progress_bar=False), dtype=np.float32)


def run_one(name: str, validation: bool) -> None:
    backend, model_id, qp, dp = MODELS.get(name, ("stub", name, "", ""))
    out = C.results_dir("exp4", validation)
    chunks = C.load_chunks(validation)
    qs = C.load_questions(validation)
    ids = [c.chunk_id for c in chunks]
    docs = [dp + c.text for c in chunks]
    mem = PeakRSS()
    if not validation:
        _encode(backend, model_id, docs[:2], validation)  # load weights before timing
    t0 = time.perf_counter()
    D = _encode(backend, model_id, docs, validation)
    enc_s = time.perf_counter() - t0
    t0 = time.perf_counter()
    Q = _encode(backend, model_id, [qp + q["question"] for q in qs], validation, fit_on=docs if validation else None)
    q_s = time.perf_counter() - t0
    order = np.argsort(-(Q @ D.T), axis=1)[:, :10]
    ndcg, rec5, mrr = [], [], []
    for qi, q in enumerate(qs):
        rel = set(q["source_chunk_ids"])
        hits = [1.0 if ids[j] in rel else 0.0 for j in order[qi]]
        dcg = sum(h / np.log2(r + 2) for r, h in enumerate(hits))
        idcg = sum(1 / np.log2(r + 2) for r in range(min(len(rel), 10)))
        ndcg.append(dcg / idcg)
        rec5.append(sum(hits[:5]) / len(rel))
        mrr.append(next((1 / (r + 1) for r, h in enumerate(hits) if h), 0.0))
    row = {"model": name, "model_id": model_id, "dim": int(D.shape[1]), "n_chunks": len(chunks), "n_questions": len(qs),
           "ndcg_at_10": float(np.mean(ndcg)), "recall_at_5": float(np.mean(rec5)), "mrr_at_10": float(np.mean(mrr)),
           "ndcg_ci": C.bootstrap_ci(ndcg, np.mean)[1:], "encode_ms_per_chunk": 1000 * enc_s / len(chunks),
           "query_ms": 1000 * q_s / len(qs), "peak_rss_mb": mem.stop(),
           "by_type": {t: float(np.mean([n for n, q in zip(ndcg, qs) if q["type"] == t])) for t in sorted({q["type"] for q in qs})}}
    C.append_jsonl(out / "results.jsonl", row)
    print(f"{name}: nDCG@10 {row['ndcg_at_10']:.3f}  Recall@5 {row['recall_at_5']:.3f}  {row['encode_ms_per_chunk']:.1f} ms/chunk")


def run(validation: bool) -> None:
    out = C.results_dir("exp4", validation)
    done = {r["model"] for r in C.read_jsonl(out / "results.jsonl")}
    names = ["lsa-tfidf-256d-STUB"] if validation else list(MODELS)
    for name in names:
        if name in done:
            continue
        cmd = [sys.executable, "-m", "experiments.exp4_embeddings", "one", "--model", name] + (["--validation"] if validation else [])
        if subprocess.run(cmd, cwd=C.ROOT).returncode != 0:
            print(f"!! {name} failed; continuing. Re-run to retry it.")
    C.write_manifest(out, validation, {"models": MODELS})
    analyze(validation)


def analyze(validation: bool) -> None:
    out = C.results_dir("exp4", validation)
    rows = sorted(C.read_jsonl(out / "results.jsonl"), key=lambda r: -r["ndcg_at_10"])
    with (out / "table_embeddings.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["model", "dim", "ndcg_at_10", "ndcg_ci_lo", "ndcg_ci_hi", "recall_at_5", "mrr_at_10",
                    "encode_ms_per_chunk", "query_ms", "peak_rss_mb"])
        for r in rows:
            w.writerow([r["model"], r["dim"]] + [round(v, 4) for v in (r["ndcg_at_10"], *r["ndcg_ci"], r["recall_at_5"], r["mrr_at_10"])]
                       + [round(r["encode_ms_per_chunk"], 2), round(r["query_ms"], 2), r["peak_rss_mb"]])
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(5.6, 3.6))
        for r in rows:
            ax.scatter(r["encode_ms_per_chunk"], r["ndcg_at_10"], color="#222222", s=18)
            ax.annotate(r["model"], (r["encode_ms_per_chunk"], r["ndcg_at_10"]), fontsize=6, xytext=(4, 3), textcoords="offset points")
        ax.set_xlabel("Encode latency (ms per chunk)"), ax.set_ylabel("nDCG@10")
        if validation:
            ax.set_title("VALIDATION - NOT A RESULT", color="red", fontsize=9)
        fig.tight_layout()
        fig.savefig(out / "figure_embedding_quality_vs_latency.png", dpi=300)
        fig.savefig(out / "figure_embedding_quality_vs_latency.pdf")
    except ImportError:
        pass
    print(f"wrote {out / 'table_embeddings.csv'}")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=["run", "one", "analyze"])
    p.add_argument("--model")
    p.add_argument("--validation", action="store_true")
    a = p.parse_args(argv)
    {"run": lambda: run(a.validation), "one": lambda: run_one(a.model, a.validation), "analyze": lambda: analyze(a.validation)}[a.cmd]()


if __name__ == "__main__":
    main()
