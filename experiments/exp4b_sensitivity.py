"""Experiment 4, end-to-end sensitivity check - does the embedding model change answer quality?

    python -m experiments.exp4b_sensitivity [--n 100] [--validation]

Experiment 4 ranks seven embedding models on retrieval metrics alone and finds them
statistically inseparable. This check carries each of the seven through the full pipeline:
same 100 questions as Experiment 6, same generator (Qwen2.5 7B), same prompt template and
top-k, same local judge (J2, JSON-constrained). Only the embedding model changes.

Two retrieval strategies are run for each model: dense-only, where the embedding model is
the whole retriever, and hybrid RRF (k=60), the framework default, where BM25 shares the work.

Writes results/exp4b/: generations.jsonl, scores.jsonl, table_sensitivity.csv
(per model and strategy: mean scores, retrieval hit rate, and the paired difference in overall
score against the framework default with a 95% bootstrap interval over questions), manifest.json.
Safe to interrupt and run again.
"""

from __future__ import annotations

import argparse
import csv

import numpy as np

from opera_rag.config import RetrievalConfig
from opera_rag.retrieve import HybridRetriever

from . import common as C
from .exp4_embeddings import MODELS, _encode
from .exp6_judge import TEMPLATE, TOP_K
from .run_all import keep_awake

DEFAULT = "snowflake-arctic-embed-m-v1.5"
STRATS = ["dense", "hybrid_rrf60"]
JUDGE = C.GEN_QWEN  # judge J2


class PrefixedEmbedder:
    """Any Experiment 4 model behind the framework's embedder interface, with its documented prefixes."""

    quantization = "none"

    def __init__(self, name: str):
        self.backend, self.model_id, self.qp, self.dp = MODELS[name]
        if self.backend == "st":
            from sentence_transformers import SentenceTransformer

            self._m = SentenceTransformer(self.model_id)
        self.dim = int(self._enc(["dimension probe"]).shape[1])

    def _enc(self, texts):
        if self.backend == "ollama":
            return _encode("ollama", self.model_id, texts, False)
        return np.asarray(self._m.encode(texts, batch_size=16, normalize_embeddings=True, show_progress_bar=False), dtype=np.float32)

    def encode_documents(self, texts):
        return self._enc([self.dp + t for t in texts])

    def encode_query(self, text):
        return self._enc([self.qp + text])[0]


def embedder(name: str, validation: bool):
    if validation:
        from opera_rag.embed import build_embedder

        return build_embedder(C.embedding_cfg(True))
    return PrefixedEmbedder(name)


def run(a) -> None:
    out = C.results_dir("exp4b", a.validation)
    gpath, spath = out / "generations.jsonl", out / "scores.jsonl"
    qs, chunks = C.load_questions(a.validation, a.n), C.load_chunks(a.validation)
    done = C.done_keys(gpath, ["model", "strategy", "qid"])
    for name in MODELS:
        todo = [(s, q) for s in STRATS for q in qs if (name, s, q["qid"]) not in done]
        if not todo:
            continue
        emb = embedder(name, a.validation)
        hr = HybridRetriever(chunks, emb, RetrievalConfig(candidate_k=20), out / "lancedb" / name, "opera_rag_chunks")
        for s, q in C.progress(todo, len(todo), f"generate {name}"):
            ctx = C.retrieve(hr, q["question"], C.STRATEGIES[s], TOP_K, a.validation)
            res = C.generate(C.GEN_QWEN, C.build_prompt(TEMPLATE, q["question"], ctx), ctx, a.validation)
            C.append_jsonl(gpath, {"model": name, "strategy": s, "qid": q["qid"], "type": q["type"], "question": q["question"],
                                   "reference": q["reference"], "contexts": [c.text for c in ctx],
                                   "context_ids": [c.chunk_id for c in ctx],
                                   "hit": bool(set(q["source_chunk_ids"]) & {c.chunk_id for c in ctx}),
                                   "answer": C.answer_text(res["text"]), "gen_seconds": round(res["seconds"], 3)})
        del hr, emb
    gens = C.read_jsonl(gpath)
    done = C.done_keys(spath, ["model", "strategy", "qid", "metric"])
    todo = [(g, m) for g in gens for m in C.METRICS if (g["model"], g["strategy"], g["qid"], m) not in done]
    print(f"judge J2: {len(todo)} to do")
    for g, m in C.progress(todo, len(todo), "J2"):
        s = C.judge_once(JUDGE, m, g, a.validation)
        C.append_jsonl(spath, {"model": g["model"], "strategy": g["strategy"], "qid": g["qid"], "metric": m,
                               "score": s["score"], "seconds": round(s["seconds"], 3), "raw": s["raw"]})
    analyze(a)
    C.write_manifest(out, a.validation, {"n_questions": len(qs), "top_k": TOP_K, "template": TEMPLATE, "generator": C.GEN_QWEN,
                                         "judge": JUDGE, "strategies": STRATS, "models": MODELS,
                                         "corpus_fingerprint": C.corpus_fingerprint(chunks)})


def analyze(a) -> None:
    out = C.results_dir("exp4b", a.validation)
    gens, scores = C.read_jsonl(out / "generations.jsonl"), C.read_jsonl(out / "scores.jsonl")
    per = {}  # (model, strategy, qid) -> {metric: score}
    for r in scores:
        if r["score"] is not None:
            per.setdefault((r["model"], r["strategy"], r["qid"]), {})[r["metric"]] = r["score"]
    overall = {k: float(np.mean(list(v.values()))) for k, v in per.items()}
    rows = []
    for name in MODELS:
        for s in STRATS:
            g = [x for x in gens if (x["model"], x["strategy"]) == (name, s)]
            qids = [x["qid"] for x in g if (name, s, x["qid"]) in overall]
            if not qids:
                continue
            row = {"model": name, "strategy": s, "n": len(qids), "unparseable": 5 * len(g) - sum(len(per.get((name, s, x["qid"]), {})) for x in g),
                   "retrieval_hit_rate": float(np.mean([x["hit"] for x in g]))}
            ov = [overall[(name, s, q)] for q in qids]
            row["overall"], row["overall_ci_lo"], row["overall_ci_hi"] = C.bootstrap_ci(ov, np.mean)
            for m in C.METRICS:
                v = [per[(name, s, q)][m] for q in qids if m in per[(name, s, q)]]
                row[m] = float(np.mean(v)) if v else float("nan")
            both = [q for q in qids if (DEFAULT, s, q) in overall]
            if name != DEFAULT and both:
                d = [overall[(name, s, q)] - overall[(DEFAULT, s, q)] for q in both]
                row["diff_vs_default"], row["diff_ci_lo"], row["diff_ci_hi"] = C.bootstrap_ci(d, np.mean)
            rows.append(row)
    cols = ["model", "strategy", "n", "overall", "overall_ci_lo", "overall_ci_hi"] + C.METRICS + \
           ["retrieval_hit_rate", "diff_vs_default", "diff_ci_lo", "diff_ci_hi", "unparseable"]
    with (out / "table_sensitivity.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for r in sorted(rows, key=lambda r: (r["strategy"], -r["overall"])):
            w.writerow([round(r[c], 4) if isinstance(r.get(c), float) else r.get(c, "") for c in cols])
    print(f"wrote {out / 'table_sensitivity.csv'} ({len(rows)} rows)")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--n", type=int, default=100)
    p.add_argument("--validation", action="store_true")
    p.add_argument("--analyze-only", action="store_true")
    a = p.parse_args(argv)
    keep_awake()
    analyze(a) if a.analyze_only else run(a)


if __name__ == "__main__":
    main()
