"""Experiment 7 - retrieval x depth x prompt ablation (Sections 4.9 and 5.4).

    python -m experiments.exp7_ablation generate [--n 40]
    python -m experiments.exp7_ablation judge [--judge J3]
    python -m experiments.exp7_ablation analyze

54 cells: retrieval strategy (6) x top-k (3, 5, 8) x prompt template (3), generator
fixed at Qwen2.5-7B Q4_K_M. Run it only after Experiment 6 has shown which local
judge tracks the cloud reference; pass that judge with --judge. The default is J3
(Llama 3.1), which is from a different model family than the generator.
"""

from __future__ import annotations

import argparse
import csv
import itertools
import time

import numpy as np

from . import common as C
from .exp6_judge import JUDGES

TOP_KS = [3, 5, 8]
TEMPLATES = ["plain", "structured", "claim_first"]


def cells():
    return list(itertools.product(C.STRATEGIES, TOP_KS, TEMPLATES))


def stage_generate(a):
    out = C.results_dir("exp7", a.validation)
    path = out / "generations.jsonl"
    qs = C.load_questions(a.validation, a.n)
    chunks = C.load_chunks(a.validation)
    hr = C.build_index(chunks, a.validation, out / "lancedb")
    done = C.done_keys(path, ["strategy", "top_k", "template", "qid"])
    todo = [(s, k, t, q) for (s, k, t) in cells() for q in qs if (s, k, t, q["qid"]) not in done]
    print(f"generate: {len(todo)} to do, {len(done)} done ({len(cells())} cells x {len(qs)} questions)")
    for s, k, t, q in C.progress(todo, len(todo), "generate"):
        t0 = time.perf_counter()
        ctx = C.retrieve(hr, q["question"], C.STRATEGIES[s], k, a.validation)
        ret_s = time.perf_counter() - t0
        res = C.generate(C.GEN_QWEN, C.build_prompt(t, q["question"], ctx), ctx, a.validation)
        C.append_jsonl(path, {"strategy": s, "top_k": k, "template": t, "qid": q["qid"], "type": q["type"],
                              "question": q["question"], "reference": q["reference"],
                              "contexts": [c.text for c in ctx], "context_ids": [c.chunk_id for c in ctx],
                              "hit": bool(set(q["source_chunk_ids"]) & {c.chunk_id for c in ctx}),
                              "raw": res["text"], "answer": C.answer_text(res["text"]),
                              "retrieval_s": round(ret_s, 4), "gen_s": round(res["seconds"], 3),
                              "prompt_tokens": res["prompt_tokens"], "completion_tokens": res["completion_tokens"],
                              "ollama_rss_mb": 0.0 if a.validation else C.ollama_processes_rss_mb(),
                              "runner_rss_mb": C.self_rss_mb(),
                              **({"ollama_model_mb": 0.0, "ollama_vram_mb": 0.0} if a.validation else C.ollama_memory_mb())})
    C.write_manifest(out, a.validation, {"n_questions": len(qs), "generator": C.GEN_QWEN,
                                         "corpus_fingerprint": C.corpus_fingerprint(chunks)})


def stage_judge(a):
    out = C.results_dir("exp7", a.validation)
    path = out / "scores.jsonl"
    gens = C.read_jsonl(out / "generations.jsonl")
    done = C.done_keys(path, ["judge", "strategy", "top_k", "template", "qid", "metric"])
    todo = [(g, m) for g in gens for m in C.METRICS
            if (a.judge, g["strategy"], g["top_k"], g["template"], g["qid"], m) not in done]
    print(f"judge {a.judge}: {len(todo)} to do")
    for g, m in C.progress(todo, len(todo), a.judge):
        s = C.judge_once(JUDGES[a.judge], m, g, a.validation)
        C.append_jsonl(path, {"judge": a.judge, "strategy": g["strategy"], "top_k": g["top_k"], "template": g["template"],
                              "qid": g["qid"], "metric": m, "score": s["score"], "seconds": round(s["seconds"], 3)})


def stage_analyze(a):
    out = C.results_dir("exp7", a.validation)
    gens, scores = C.read_jsonl(out / "generations.jsonl"), [r for r in C.read_jsonl(out / "scores.jsonl") if r["judge"] == a.judge]
    rows = []
    for s, k, t in cells():
        g = [x for x in gens if (x["strategy"], x["top_k"], x["template"]) == (s, k, t)]
        if not g:
            continue
        sc = [x for x in scores if (x["strategy"], x["top_k"], x["template"]) == (s, k, t) and x["score"] is not None]
        row = {"strategy": s, "top_k": k, "template": t, "n": len(g),
               "retrieval_hit_rate": float(np.mean([x["hit"] for x in g])),
               "latency_s_median": float(np.median([x["retrieval_s"] + x["gen_s"] for x in g])),
               "latency_s_p95": float(np.quantile([x["retrieval_s"] + x["gen_s"] for x in g], 0.95)),
               "retrieval_ms_median": 1000 * float(np.median([x["retrieval_s"] for x in g])),
               "prompt_tokens_mean": float(np.mean([x["prompt_tokens"] for x in g])),
               "ollama_rss_mb_peak": max(x["ollama_rss_mb"] for x in g), "runner_rss_mb_peak": max(x["runner_rss_mb"] for x in g),
               "ollama_model_mb_peak": max((x.get("ollama_model_mb") or 0.0) for x in g),
               "ollama_vram_mb_peak": max((x.get("ollama_vram_mb") or 0.0) for x in g)}
        for m in C.METRICS:
            v = [x["score"] for x in sc if x["metric"] == m]
            row[m] = float(np.mean(v)) if v else float("nan")
        row["overall"] = float(np.nanmean([row[m] for m in C.METRICS])) if sc else float("nan")
        rows.append(row)
    # a cell is on the frontier if no other cell is both at least as good and at least as fast, and strictly better on one
    for r in rows:
        r["pareto"] = not any((o["overall"] >= r["overall"] and o["latency_s_median"] <= r["latency_s_median"]) and
                              (o["overall"] > r["overall"] or o["latency_s_median"] < r["latency_s_median"]) for o in rows)
    rows.sort(key=lambda r: (-(r["overall"] if r["overall"] == r["overall"] else -1), r["latency_s_median"]))
    cols = ["strategy", "top_k", "template", "n", "overall"] + C.METRICS + ["retrieval_hit_rate", "latency_s_median", "latency_s_p95",
            "retrieval_ms_median", "prompt_tokens_mean", "ollama_rss_mb_peak", "ollama_model_mb_peak", "ollama_vram_mb_peak", "runner_rss_mb_peak", "pareto"]
    with (out / "table_ablation.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for r in rows:
            w.writerow([round(r[c], 4) if isinstance(r[c], float) else r[c] for c in cols])
    with (out / "table_main_effects.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["factor", "level", "overall_mean", "retrieval_hit_rate", "latency_s_median"])
        for factor in ("strategy", "top_k", "template"):
            for level in sorted({r[factor] for r in rows}, key=str):
                sub = [r for r in rows if r[factor] == level]
                w.writerow([factor, level] + [round(float(np.nanmean([r[c] for r in sub])), 4) for c in ("overall", "retrieval_hit_rate", "latency_s_median")])
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(5.6, 3.8))
        marks = dict(zip(C.STRATEGIES, "osD^vP"))
        for s in C.STRATEGIES:
            sub = [r for r in rows if r["strategy"] == s]
            ax.scatter([r["latency_s_median"] for r in sub], [r["overall"] for r in sub], marker=marks[s], s=22,
                       facecolors="none", edgecolors="#222222", linewidths=0.8, label=s)
        front = sorted((r for r in rows if r["pareto"]), key=lambda r: r["latency_s_median"])
        ax.plot([r["latency_s_median"] for r in front], [r["overall"] for r in front], "--", color="#555555", linewidth=0.9)
        ax.set_xlabel("Median end-to-end latency (s)"), ax.set_ylabel(f"Overall score (judge {a.judge})")
        ax.legend(fontsize=6, frameon=False)
        if a.validation:
            ax.set_title("VALIDATION - NOT A RESULT", color="red", fontsize=9)
        fig.tight_layout()
        fig.savefig(out / "figure_quality_vs_latency.png", dpi=300)
        fig.savefig(out / "figure_quality_vs_latency.pdf")
    except ImportError:
        pass
    print(f"wrote {out / 'table_ablation.csv'} ({len(rows)} cells)")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stage", choices=["generate", "judge", "analyze"])
    p.add_argument("--judge", choices=list(JUDGES), default="J3")
    p.add_argument("--n", type=int, default=40)
    p.add_argument("--validation", action="store_true")
    a = p.parse_args(argv)
    {"generate": stage_generate, "judge": stage_judge, "analyze": stage_analyze}[a.stage](a)


if __name__ == "__main__":
    main()
