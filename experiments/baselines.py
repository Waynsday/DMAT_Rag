"""Experiments 1, 2 and 5: the development-stack baselines, re-run to specification.

    python -m experiments.baselines exp1      # simple RAG baseline on one document
    python -m experiments.baselines exp2      # scaling the same pipeline to the full corpus
    python -m experiments.baselines exp5      # RAGAS-style scores with the cloud judge  (EGRESS)

These repeat the early notebooks (E1, E2.1, E2.2) on this machine and on the present corpus, keeping
what defined them: text extraction with Docling, 1000/200 recursive chunking, nomic-embed-text
embeddings and Llama 3 8B through Ollama, ChromaDB as the vector store, dense retrieval only, and the
notebooks' own prompts, queries and evaluation questions. What changed, and why:

  * No LangChain or LangSmith. The pipeline is a few direct calls, and timings are taken locally,
    so nothing is sent to a tracing service. Experiment 5's judge is the only egress.
  * Chunks come from the framework's splitter, so they are the same chunks every other experiment
    uses and the corpus fingerprint in the manifest is comparable.
  * Experiment 2 measures indexing as documents are added one at a time, and repeats each query.
  * Experiment 5 scores the notebook's five questions and, in addition, the 100-question stratified
    subsample of the question set that Experiment 6 uses, with the same rubrics as judge J1 there.

--validation uses stub components (no Ollama, no network) and writes to results/_validation/.
"""

from __future__ import annotations

import argparse
import csv
import shutil
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import common as C

EMBED_MODEL = "nomic-embed-text"
GEN_MODEL = "llama3:8b"
RAGAS_METRICS = ["faithfulness", "answer_relevancy", "context_precision", "answer_correctness"]
REFUSAL_MARKERS = ("do not know", "don't know", "cannot answer", "not provided in the context", "no information",
                   "does not contain", "doesn't contain", "not mentioned", "i'm sorry", "i am sorry")

# ---- Experiment 1 (notebook E1) ---------------------------------------------------------------
EXP1_DOC = C.ROOT / "docs" / "TEST_AIResearch_ConceptNote.pdf"
EXP1_TOP_K = 2
EXP1_PROMPT = """Use the context provided to answer the user's question below. If you do not know the answer based on the context provided, tell the user that you do not know the answer to their question based on the context provided and that you are sorry.
context: {context}

question: {query}

answer: """
EXP1_QUERIES = [
    ("in_context", "What are the three pillars of the AI Research Program? Please enumerate and explain each one."),
    ("out_of_context", "According to the 2024 state of the union address, Who invaded Ukraine?"),
    ("summary", "Please provide a brief two paragraph summary of the content of the document."),
]

# ---- Experiment 2 (notebook E2.1) -------------------------------------------------------------
EXP2_TOP_K = 4
EXP2_REPEATS = 5
EXP2_PROMPT = """You are an educational assistant for a laboratory course on ergonomics. All the context you retrieve are from a series of laboratory manuals in this ergonomics laboratory course.Use the context provided to answer the user's question below. If you do not know the answer based on the context provided, tell the user that you do not know the answer to their question based on the context provided and that you should request assistance from your lecturer.
context: {context}

question: {query}

answer: """
EXP2_QUERIES = [
    ("in_scope_corpus_wide", "What are the laboratory manuals for this course?"),
    ("in_scope_procedure", "Please give me a detailed step by step guide on how to perform experiment 3"),
    ("out_of_scope", "How many planets are there in the solar system?"),
]

# ---- Experiment 5 (notebook E2.2) -------------------------------------------------------------
EXP5_TOP_K = 4
EXP5_N_SAMPLE = 100
EXP5_PROMPT = """You are an educational assistant for a laboratory course on ergonomics. All the context you retrieve are from a series of laboratory manuals in this ergonomics laboratory course.

Your task is to provide accurate, helpful answers based solely on the provided context. Follow these guidelines:

1. **Answer Quality**: Provide clear, comprehensive answers that directly address the question.
2. **Context Usage**: Base your answer ONLY on the information provided in the context. Do not use external knowledge.
3. **Uncertainty Handling**: If the context does not contain sufficient information to answer the question, explicitly state: "Based on the provided laboratory manuals, I do not know the answer to this question. Please request assistance from your lecturer."
4. **Structure**: Organize your answer logically. If the question has multiple parts, address each part clearly.
5. **Citations**: When possible, reference specific concepts or measurements from the context (e.g., "According to the manual..." or "The guidelines state...").

**Context:**
{context}

**Question:**
{query}

**Answer:**"""
EXP5_ORIGINAL = [
    ("What is the purpose of ergonomics in workplace design?",
     "Ergonomics aims to design workplaces that fit the worker, reducing injury risk and improving productivity."),
    ("What are the key factors to consider when evaluating workstation ergonomics?",
     "Key factors include posture, reach distances, viewing angles, lighting, and equipment adjustability."),
    ("How should a computer monitor be positioned for optimal ergonomics?",
     "The monitor should be positioned at eye level, about an arm's length away, with the top of the screen at or slightly below eye level."),
    ("What is the recommended sitting posture for office work?",
     "Feet flat on floor, knees at 90 degrees, back supported, elbows at 90 degrees, wrists straight."),
    ("What are common ergonomic risk factors in manual handling?",
     "Heavy loads, awkward postures, repetitive motions, excessive force, and vibration."),
]


# ---- the development-stack pipeline -----------------------------------------------------------
@dataclass
class Hit:
    chunk_id: str
    source_doc: str
    text: str


def embed(texts: list[str], validation: bool, _stub={}) -> np.ndarray:
    """nomic-embed-text through Ollama, no prefixes (as in the notebooks). Stub: hashed bag of words."""
    if validation:
        out = np.zeros((len(texts), 256), dtype=np.float32)
        for i, t in enumerate(texts):
            for w in t.lower().split():
                out[i, hash(w) % 256] += 1.0
        return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-9)
    import requests

    vecs = []
    for i in range(0, len(texts), 16):
        r = requests.post(f"{C.OLLAMA}/api/embed", json={"model": EMBED_MODEL, "input": texts[i:i + 16]}, timeout=600)
        r.raise_for_status()
        vecs += r.json()["embeddings"]
    return np.asarray(vecs, dtype=np.float32)


class Store:
    """A ChromaDB collection (cosine distance) holding the chunks of one experiment."""

    _opened: set = set()

    def __init__(self, path: Path, validation: bool):
        import chromadb

        if path.exists() and str(path) not in Store._opened:   # left over from an earlier run
            shutil.rmtree(path, ignore_errors=True)
        Store._opened.add(str(path))
        self.path, self.validation = path, validation
        self.client = chromadb.PersistentClient(path=str(path))
        try:
            self.client.delete_collection("chunks")
        except Exception:
            pass
        self.col = self.client.create_collection("chunks", metadata={"hnsw:space": "cosine"})

    def add(self, chunks) -> float:
        """Embed and index; returns seconds spent embedding."""
        t0 = time.perf_counter()
        vecs = embed([c.text for c in chunks], self.validation)
        t_embed = time.perf_counter() - t0
        self.col.add(ids=[c.chunk_id for c in chunks], embeddings=vecs.tolist(), documents=[c.text for c in chunks],
                     metadatas=[{"source_doc": c.source_doc} for c in chunks])
        return t_embed

    def search(self, query: str, k: int) -> list[Hit]:
        q = embed([query], self.validation)
        r = self.col.query(query_embeddings=q.tolist(), n_results=min(k, self.col.count()))
        return [Hit(i, m["source_doc"], d) for i, d, m in zip(r["ids"][0], r["documents"][0], r["metadatas"][0])]

    def size_mb(self) -> float:
        return round(sum(f.stat().st_size for f in self.path.rglob("*") if f.is_file()) / 2**20, 3)


def ask(store: Store, template: str, query: str, k: int, validation: bool) -> dict:
    """Retrieve, fill the prompt, generate; returns the answer with its contexts and timings."""
    t0 = time.perf_counter()
    hits = store.search(query, k)
    t_retr = time.perf_counter() - t0
    prompt = template.format(context="\n\n".join(h.text for h in hits), query=query)
    g = C.generate(GEN_MODEL, prompt, hits, validation, stream_timing=True)
    ttft = g["ttft"] if g["ttft"] is not None else g["seconds"]
    return {"query": query, "answer": g["text"], "context_ids": [h.chunk_id for h in hits],
            "contexts": [h.text for h in hits], "retrieval_s": round(t_retr, 4), "ttft_s": round(t_retr + ttft, 4),
            "gen_s": round(g["seconds"], 4), "total_s": round(t_retr + g["seconds"], 4),
            "completion_tokens": g["completion_tokens"],
            "refusal": any(m in g["text"].lower() for m in REFUSAL_MARKERS)}


def _write_csv(path: Path, rows: list[dict]) -> None:
    if rows:
        with path.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)


def _lead(r: dict) -> str:
    return "answer begins: " + " ".join(r["answer"].split())[:90]


def _stack(top_k: int) -> dict:
    return {"extractor": "docling", "chunk_size": 1000, "chunk_overlap": 200, "embedding": EMBED_MODEL,
            "vector_store": "chromadb (cosine)", "retrieval": "dense only", "top_k": top_k, "generator": GEN_MODEL,
            "temperature": 0.0}


# ---- Experiment 1 ------------------------------------------------------------------------------
def exp1(a) -> None:
    out = C.results_dir("exp1", a.validation)
    corpus = out / "_corpus"
    corpus.mkdir(exist_ok=True)
    if not EXP1_DOC.exists():
        raise SystemExit(f"{EXP1_DOC} is missing; Experiment 1 runs on that one document.")
    shutil.copy2(EXP1_DOC, corpus / EXP1_DOC.name)
    chunks = C.load_chunks(a.validation, corpus)
    store = Store(out / "chroma", a.validation)
    t_embed = store.add(chunks)
    (out / "responses.jsonl").unlink(missing_ok=True)
    rows = {}
    for kind, q in EXP1_QUERIES:
        r = ask(store, EXP1_PROMPT, q, EXP1_TOP_K, a.validation)
        rows[kind] = r
        C.append_jsonl(out / "responses.jsonl", {"kind": kind, **r})
        print(f"[{kind}] refusal={r['refusal']} {r['total_s']:.1f}s :: {r['answer'][:110]!r}")
    n_chars = sum(len(c.text) for c in chunks)
    checks = [
        ("Text extraction", n_chars > 0, f"{n_chars} characters in {len(chunks)} chunks"),
        ("Vector store generation", store.col.count() == len(chunks), f"{store.col.count()} vectors, embedded in {t_embed:.1f} s"),
        ("Context retrieval", all(len(r["context_ids"]) == EXP1_TOP_K for r in rows.values()), f"top-{EXP1_TOP_K} returned for every query"),
        ("In-context response (should answer)", not rows["in_context"]["refusal"], _lead(rows["in_context"])),
        ("Out-of-context response (should decline)", rows["out_of_context"]["refusal"], _lead(rows["out_of_context"])),
        ("Summary response (should answer)", not rows["summary"]["refusal"], _lead(rows["summary"])),
        ("Cloud model interchangeability", None, "not exercised in this re-run (would send the document off the machine)"),
    ]
    _write_csv(out / "table_capability.csv", [{"capability": c, "result": {True: "pass", False: "FAIL", None: "not tested"}[ok],
                                                "evidence": ev} for c, ok, ev in checks])
    C.write_manifest(out, a.validation, {"experiment": "exp1", "document": EXP1_DOC.name, "n_chunks": len(chunks),
                                          "corpus_fingerprint": C.corpus_fingerprint(chunks), "stack": _stack(EXP1_TOP_K)})
    print(f"wrote {out}")


# ---- Experiment 2 ------------------------------------------------------------------------------
def exp2(a) -> None:
    out = C.results_dir("exp2", a.validation)
    chunks = C.load_chunks(a.validation)
    docs = sorted({c.source_doc for c in chunks})
    # (a) indexing cost as the corpus grows, one document at a time
    scaling = []
    for n in range(1, len(docs) + 1):
        subset = [c for c in chunks if c.source_doc in docs[:n]]
        rss0 = C.self_rss_mb()
        store = Store(out / "chroma_scaling" / f"{n}_documents", a.validation)
        t0 = time.perf_counter()
        t_embed = store.add(subset)
        t_total = time.perf_counter() - t0
        scaling.append({"n_documents": n, "n_chunks": len(subset), "embed_s": round(t_embed, 3),
                        "index_s": round(t_total - t_embed, 3), "embed_ms_per_chunk": round(1000 * t_embed / len(subset), 2),
                        "index_mb": store.size_mb(), "runner_rss_mb": round(C.self_rss_mb(), 1),
                        "runner_rss_growth_mb": round(C.self_rss_mb() - rss0, 1),
                        "ollama_rss_mb": 0.0 if a.validation else round(C.ollama_processes_rss_mb(), 1)})
        print(f"{n} documents, {len(subset)} chunks: embed {t_embed:.1f}s, index {store.size_mb()} MB")
        del store
    _write_csv(out / "table_scaling.csv", scaling)
    # (b) the three notebook queries on the full corpus, repeated
    store = Store(out / "chroma", a.validation)
    store.add(chunks)
    ask(store, EXP2_PROMPT, "warm-up", EXP2_TOP_K, a.validation)  # load the generator; not recorded
    (out / "queries.jsonl").unlink(missing_ok=True)
    table = []
    for kind, q in EXP2_QUERIES:
        runs = []
        for rep in range(EXP2_REPEATS):
            r = ask(store, EXP2_PROMPT, q, EXP2_TOP_K, a.validation)
            runs.append(r)
            C.append_jsonl(out / "queries.jsonl", {"kind": kind, "repeat": rep, **r})
        row = {"query_kind": kind, "query": q, "repeats": EXP2_REPEATS, "refused": sum(r["refusal"] for r in runs)}
        for f in ("total_s", "ttft_s", "retrieval_s", "gen_s"):
            v = [r[f] for r in runs]
            row[f + "_median"], row[f + "_min"], row[f + "_max"] = round(float(np.median(v)), 3), round(min(v), 3), round(max(v), 3)
        table.append(row)
        print(f"[{kind}] median total {row['total_s_median']}s, ttft {row['ttft_s_median']}s, refused {row['refused']}/{EXP2_REPEATS}")
    _write_csv(out / "table_queries.csv", table)
    C.write_manifest(out, a.validation, {"experiment": "exp2", "n_documents": len(docs), "n_chunks": len(chunks),
                                          "corpus_fingerprint": C.corpus_fingerprint(chunks), "stack": _stack(EXP2_TOP_K),
                                          "ollama_memory": None if a.validation else C.ollama_memory_mb()})
    print(f"wrote {out}")


# ---- Experiment 5 ------------------------------------------------------------------------------
def exp5(a) -> None:
    out = C.results_dir("exp5", a.validation)
    chunks = C.load_chunks(a.validation)
    sets = {"original5": [{"qid": f"O{i + 1}", "question": q, "reference": ref, "type": "original"}
                          for i, (q, ref) in enumerate(EXP5_ORIGINAL)],
            "sample100": C.load_questions(a.validation, EXP5_N_SAMPLE)}
    gpath, spath = out / "generations.jsonl", out / "scores.jsonl"
    done = C.done_keys(gpath, ("set", "qid"))
    todo = [(s, q) for s, qs in sets.items() for q in qs if (s, q["qid"]) not in done]
    if todo:
        store = Store(out / "chroma", a.validation)
        store.add(chunks)
        for s, q in C.progress(todo, len(todo), "exp5 generate"):
            r = ask(store, EXP5_PROMPT, q["question"], EXP5_TOP_K, a.validation)
            C.append_jsonl(gpath, {"set": s, "qid": q["qid"], "type": q["type"], "question": q["question"],
                                   "reference": q["reference"], "answer": r["answer"], "contexts": r["contexts"],
                                   "context_ids": r["context_ids"], "refusal": r["refusal"], "total_s": r["total_s"],
                                   "hit": bool(set(q.get("source_chunk_ids", [])) & set(r["context_ids"])) if "source_chunk_ids" in q else None})
    gens = C.read_jsonl(gpath)
    done = C.done_keys(spath, ("set", "qid", "metric"))
    todo = [(g, m) for g in gens for m in RAGAS_METRICS if (g["set"], g["qid"], m) not in done]
    for g, m in C.progress(todo, len(todo), f"exp5 judge ({C.CLOUD_JUDGE}, EGRESS)"):
        r = C.judge_once(C.CLOUD_JUDGE, m, g, a.validation)
        C.append_jsonl(spath, {"set": g["set"], "qid": g["qid"], "metric": m, "judge_model": C.CLOUD_JUDGE, **r})
    scores = C.read_jsonl(spath)
    table = []
    for s in sets:
        per_metric = {}
        for m in RAGAS_METRICS:
            v = [r["score"] for r in scores if r["set"] == s and r["metric"] == m and r["score"] is not None]
            lo, hi = C.bootstrap_ci(v, stat=np.mean)[-2:] if len(v) > 1 else (float("nan"), float("nan"))
            per_metric[m] = float(np.mean(v)) if v else float("nan")
            table.append({"question_set": s, "metric": m, "n": len(v), "mean": round(per_metric[m], 4),
                          "ci95_lo": round(lo, 4), "ci95_hi": round(hi, 4),
                          "unparseable": sum(1 for r in scores if r["set"] == s and r["metric"] == m and r["score"] is None)})
        g_s = [g for g in gens if g["set"] == s]
        hits = [g["hit"] for g in g_s if g["hit"] is not None]
        table.append({"question_set": s, "metric": "overall (mean of the four)", "n": len(g_s),
                      "mean": round(float(np.mean(list(per_metric.values()))), 4), "ci95_lo": "", "ci95_hi": "", "unparseable": ""})
        table.append({"question_set": s, "metric": "refusal rate", "n": len(g_s),
                      "mean": round(float(np.mean([g["refusal"] for g in g_s])), 4) if g_s else "", "ci95_lo": "", "ci95_hi": "", "unparseable": ""})
        if hits:
            table.append({"question_set": s, "metric": "retrieval hit rate", "n": len(hits),
                          "mean": round(float(np.mean(hits)), 4), "ci95_lo": "", "ci95_hi": "", "unparseable": ""})
    _write_csv(out / "table_exp5.csv", table)
    _write_csv(out / "table_original5_per_question.csv",
               [{"qid": g["qid"], "question": g["question"], "refusal": g["refusal"],
                 **{m: next((r["score"] for r in scores if r["set"] == "original5" and r["qid"] == g["qid"] and r["metric"] == m), None)
                    for m in RAGAS_METRICS}} for g in gens if g["set"] == "original5"])
    C.write_manifest(out, a.validation, {"experiment": "exp5", "n_chunks": len(chunks), "corpus_fingerprint": C.corpus_fingerprint(chunks),
                                          "stack": _stack(EXP5_TOP_K), "judge": C.CLOUD_JUDGE, "metrics": RAGAS_METRICS,
                                          "n_questions": {s: len(q) for s, q in sets.items()}, "egress": not a.validation})
    for r in table:
        if r["metric"].startswith("overall"):
            print(f"{r['question_set']}: overall {r['mean']}")
    print(f"wrote {out}")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("experiment", choices=["exp1", "exp2", "exp5"])
    p.add_argument("--validation", action="store_true")
    a = p.parse_args(argv)
    {"exp1": exp1, "exp2": exp2, "exp5": exp5}[a.experiment](a)


if __name__ == "__main__":
    main()
