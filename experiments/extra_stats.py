"""Supplementary statistics computed from existing result files (no model calls).

    python -m experiments.extra_stats

Writes:
  results/exp6/table_human_agreement.csv  each judge against the human labels on the labelled items
  results/exp7/table_contrasts.csv        paired main-effect contrasts with 95% bootstrap intervals over questions
"""

from __future__ import annotations

import csv

import numpy as np
from scipy.stats import pearsonr, spearmanr

from . import common as C

CONTRASTS = [("strategy", "hybrid_rrf60", "dense"), ("strategy", "hybrid_rrf60", "bm25"), ("strategy", "hybrid_rrf10", "hybrid_rrf60"),
             ("strategy", "hybrid_cc05", "hybrid_rrf60"), ("strategy", "hybrid_rrf60_rerank", "hybrid_rrf60"),
             ("top_k", 5, 3), ("top_k", 8, 5), ("top_k", 8, 3),
             ("template", "structured", "plain"), ("template", "claim_first", "structured"), ("template", "claim_first", "plain")]


def human_agreement() -> None:
    out = C.results_dir("exp6", False)
    excluded = C.label_exclusions(out)
    labels = {(r["retriever"], r["generator"], r["qid"], r["metric"]): r["score"] for r in C.read_jsonl(out / "human_labels.jsonl")
              if (r["retriever"], r["generator"], r["qid"]) not in excluded}
    scores = [r for r in C.read_jsonl(out / "scores.jsonl") if r["run"] == 0 and r["score"] is not None]
    rows = []
    for j in ("J1", "J2", "J3"):
        tab = {(r["retriever"], r["generator"], r["qid"], r["metric"]): r["score"] for r in scores if r["judge"] == j}
        for m in ("faithfulness", "answer_relevancy", "answer_correctness"):
            keys = [k for k in labels if k[3] == m and k in tab]
            h, p = np.array([labels[k] for k in keys]), np.array([tab[k] for k in keys])
            rows.append([j, m, len(keys), round(float(pearsonr(h, p)[0]), 4), round(float(spearmanr(h, p)[0]), 4),
                         round(float(np.mean(p - h)), 4), round(float(np.mean(np.abs(p - h))), 4),
                         round(float(h.mean()), 4), round(float(p.mean()), 4)])
    with (out / "table_human_agreement.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["judge", "metric", "n", "pearson", "spearman", "mean_bias_judge_minus_human", "mean_abs_diff", "human_mean", "judge_mean"])
        w.writerows(rows)
    print(f"wrote {out / 'table_human_agreement.csv'}")


def contrasts() -> None:
    out = C.results_dir("exp7", False)
    per: dict[tuple, list] = {}
    for r in C.read_jsonl(out / "scores.jsonl"):
        if r["score"] is not None:
            per.setdefault((r["strategy"], r["top_k"], r["template"], r["qid"]), []).append(r["score"])
    ov = {k: float(np.mean(v)) for k, v in per.items()}
    qids = sorted({k[3] for k in ov})
    idx = {"strategy": 0, "top_k": 1, "template": 2}
    rng = np.random.default_rng(0)

    def level(i, val):
        return np.array([np.mean([v for k, v in ov.items() if k[i] == val and k[3] == q]) for q in qids])

    with (out / "table_contrasts.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["factor", "level_a", "level_b", "n_questions", "mean_diff_a_minus_b", "ci_lo", "ci_hi"])
        for fac, a, b in CONTRASTS:
            d = level(idx[fac], a) - level(idx[fac], b)
            bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(5000)]
            w.writerow([fac, a, b, len(d), round(float(d.mean()), 4), round(float(np.percentile(bs, 2.5)), 4), round(float(np.percentile(bs, 97.5)), 4)])
    print(f"wrote {out / 'table_contrasts.csv'}")


if __name__ == "__main__":
    human_agreement()
    contrasts()
