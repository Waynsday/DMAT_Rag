"""Experiment 6 - offline judge calibration (Sections 4.8 and 5.3).

Stages, each resumable; run them in this order from the dmat_dev root:

    python -m experiments.exp6_judge generate            # 9 configurations x N questions
    python -m experiments.exp6_judge judge --judge J2    # local Qwen2.5 judge
    python -m experiments.exp6_judge judge --judge J3    # local Llama 3.1 judge
    python -m experiments.exp6_judge judge --judge J1    # cloud reference (the one egress step)
    python -m experiments.exp6_judge repro               # 3 repeated local-judge runs, 20 items
    python -m experiments.label                          # human labels (browser)
    python -m experiments.exp6_judge analyze             # tables + figure

Options: --n 100 (stratified subsample of the question set), --validation.

Design: retriever in {dense, bm25, hybrid_rrf60} x generator in {Qwen2.5, Llama 3.1,
Mistral}, top-k = 5, structured prompt. Each answer is generated once and scored by
every judge with identical prompts, so judges are compared on identical inputs.
"""

from __future__ import annotations

import argparse
import csv
import itertools

import numpy as np

from . import common as C

RETRIEVERS = ["dense", "bm25", "hybrid_rrf60"]
GENERATORS = {"qwen2.5-7b": C.GEN_QWEN, "llama3.1-8b": C.GEN_LLAMA, "mistral-7b": C.GEN_MISTRAL}
JUDGES = {"J1": C.CLOUD_JUDGE, "J2": C.GEN_QWEN, "J3": C.GEN_LLAMA}
FAMILY = {"J2": "qwen2.5-7b", "J3": "llama3.1-8b"}  # generator sharing each local judge's lineage
TOP_K, TEMPLATE = 5, "structured"
USD_PER_MTOK = {"in": 0.15, "out": 0.60}  # gpt-4o-mini list price; confirm before reporting


def configs():
    return [(r, g) for g in GENERATORS for r in RETRIEVERS]  # grouped by generator: one model load each


def stage_generate(a):
    out = C.results_dir("exp6", a.validation)
    path = out / "generations.jsonl"
    qs = C.load_questions(a.validation, a.n)
    chunks = C.load_chunks(a.validation)
    hr = C.build_index(chunks, a.validation, out / "lancedb")
    done = C.done_keys(path, ["retriever", "generator", "qid"])
    todo = [(r, g, q) for (r, g) in configs() for q in qs if (r, g, q["qid"]) not in done]
    print(f"generate: {len(todo)} to do, {len(done)} already done")
    for r, g, q in C.progress(todo, len(todo), "generate"):
        ctx = C.retrieve(hr, q["question"], C.STRATEGIES[r], TOP_K, a.validation)
        res = C.generate(GENERATORS[g], C.build_prompt(TEMPLATE, q["question"], ctx), ctx, a.validation)
        C.append_jsonl(path, {"retriever": r, "generator": g, "qid": q["qid"], "type": q["type"],
                              "question": q["question"], "reference": q["reference"],
                              "contexts": [c.text for c in ctx], "context_ids": [c.chunk_id for c in ctx],
                              "raw": res["text"], "answer": C.answer_text(res["text"]), "gen_seconds": round(res["seconds"], 3)})
    C.write_manifest(out, a.validation, {"n_questions": len(qs), "top_k": TOP_K, "template": TEMPLATE,
                                         "corpus_fingerprint": C.corpus_fingerprint(chunks),
                                         "generators": GENERATORS, "judges": JUDGES})


def _judge_loop(a, path, items, judge, run):
    done = C.done_keys(path, ["judge", "run", "retriever", "generator", "qid", "metric"])
    todo = [(it, m) for it in items for m in C.METRICS
            if (judge, run, it["retriever"], it["generator"], it["qid"], m) not in done]
    print(f"judge {judge} run {run}: {len(todo)} to do")
    for it, m in C.progress(todo, len(todo), f"{judge} r{run}"):
        s = C.judge_once(JUDGES[judge], m, it, a.validation, seed=42 + run)
        C.append_jsonl(path, {"judge": judge, "run": run, "retriever": it["retriever"], "generator": it["generator"],
                              "qid": it["qid"], "metric": m, "score": s["score"], "seconds": round(s["seconds"], 3),
                              "prompt_tokens": s["prompt_tokens"], "completion_tokens": s["completion_tokens"], "raw": s["raw"]})


def stage_judge(a):
    out = C.results_dir("exp6", a.validation)
    gens = C.read_jsonl(out / "generations.jsonl")
    if not gens:
        raise SystemExit("Run the generate stage first.")
    _judge_loop(a, out / "scores.jsonl", gens, a.judge, 0)


def _repro_items(gens, k=20, seed=11):
    qids = sorted({g["qid"] for g in gens})
    rng = np.random.default_rng(seed)
    keep = set(rng.choice(qids, size=min(k, len(qids)), replace=False))
    return [g for g in gens if g["qid"] in keep]


def stage_repro(a):
    """Three repeated runs of each local judge on a 20-question held-out subsample (all 9 configurations)."""
    out = C.results_dir("exp6", a.validation)
    items = _repro_items(C.read_jsonl(out / "generations.jsonl"))
    for judge in ("J2", "J3"):
        for run in (1, 2, 3):
            _judge_loop(a, out / "scores_repro.jsonl", items, judge, run)


# ------------------------------- analysis ---------------------------------

def _table(rows, judge, run=0):
    """{(retriever, generator, qid, metric): score} for one judge and run; unparseable scores dropped."""
    return {(r["retriever"], r["generator"], r["qid"], r["metric"]): r["score"]
            for r in rows if r["judge"] == judge and r["run"] == run and r["score"] is not None}


def _config_means(tab, metric=None, exclude_gen=None):
    acc: dict[tuple, list] = {}
    for (r, g, _q, m), s in tab.items():
        if (metric is None or m == metric) and g != exclude_gen:
            acc.setdefault((r, g), []).append(s)
    return {k: float(np.mean(v)) for k, v in acc.items()}


def _boot_corr(x, y, fn, n_boot=2000, seed=0):
    x, y = np.asarray(x, float), np.asarray(y, float)
    rng = np.random.default_rng(seed)
    est = fn(x, y)[0]
    boots = []
    for _ in range(n_boot):
        i = rng.integers(0, len(x), len(x))
        if np.std(x[i]) > 0 and np.std(y[i]) > 0:
            boots.append(fn(x[i], y[i])[0])
    lo, hi = (np.quantile(boots, [0.025, 0.975]) if boots else (np.nan, np.nan))
    return float(est), float(lo), float(hi)


def _ppi(pred_all, pred_lab, human_lab):
    """Prediction-powered estimate of the human-scale mean with a 95% CI (Angelopoulos et al., 2023)."""
    f, fl, y = (np.asarray(v, float) for v in (pred_all, pred_lab, human_lab))
    rect = y - fl
    est = f.mean() + rect.mean()
    se = np.sqrt(f.var(ddof=1) / len(f) + rect.var(ddof=1) / len(rect))
    return float(est), float(est - 1.96 * se), float(est + 1.96 * se)


def stage_analyze(a):
    from scipy.stats import kendalltau, pearsonr, spearmanr

    out = C.results_dir("exp6", a.validation)
    rows = C.read_jsonl(out / "scores.jsonl")
    tabs = {j: _table(rows, j) for j in JUDGES}
    present = [j for j in JUDGES if tabs[j]]
    if "J1" not in present or len(present) < 2:
        raise SystemExit(f"Need J1 and at least one local judge scored; found {present}.")
    stamp = "VALIDATION - NOT A RESULT" if a.validation else "MEASURED"
    summary = {"label": stamp, "judges_present": present, "n_scores": {j: len(tabs[j]) for j in present},
               "unparseable": {j: sum(1 for r in rows if r["judge"] == j and r["score"] is None) for j in present}}

    # (1) score-level agreement with the cloud reference, per metric
    with (out / "table_agreement.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["judge", "metric", "n", "pearson", "pearson_lo", "pearson_hi", "spearman", "spearman_lo",
                    "spearman_hi", "mean_J1", "mean_local", "mean_bias"])
        for j in present:
            if j == "J1":
                continue
            for m in C.METRICS:
                keys = [k for k in tabs["J1"] if k[3] == m and k in tabs[j]]
                x, y = [tabs["J1"][k] for k in keys], [tabs[j][k] for k in keys]
                if len(keys) < 3 or np.std(x) == 0 or np.std(y) == 0:
                    w.writerow([j, m, len(keys)] + ["nan"] * 6 + [np.mean(x) if x else "nan", np.mean(y) if y else "nan", "nan"])
                    continue
                p, s = _boot_corr(x, y, pearsonr), _boot_corr(x, y, spearmanr)
                w.writerow([j, m, len(keys)] + [round(v, 4) for v in (*p, *s, np.mean(x), np.mean(y), np.mean(y) - np.mean(x))])

    # (2) decision-level agreement: Kendall tau on the ranking of the nine configurations
    with (out / "table_ranking.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["judge_a", "judge_b", "scope", "n_configs", "kendall_tau", "p_value", "same_top_config"])
        for ja, jb in itertools.combinations(present, 2):
            scopes = [("overall", None, None)] + [(m, m, None) for m in C.METRICS]
            for jl in (ja, jb):  # cross-family control: drop the generator that shares the local judge's lineage
                if jl in FAMILY:
                    scopes.append((f"overall_excluding_{FAMILY[jl]}_outputs", None, FAMILY[jl]))
            for name, metric, excl in scopes:
                ma, mb = _config_means(tabs[ja], metric, excl), _config_means(tabs[jb], metric, excl)
                keys = sorted(set(ma) & set(mb))
                if len(keys) < 3:
                    continue
                tau, pv = kendalltau([ma[k] for k in keys], [mb[k] for k in keys])
                w.writerow([ja, jb, name, len(keys), round(float(tau), 4), round(float(pv), 4),
                            max(keys, key=ma.get) == max(keys, key=mb.get)])
    with (out / "table_config_means.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["retriever", "generator"] + [f"{j}_overall" for j in present])
        means = {j: _config_means(tabs[j]) for j in present}
        for k in sorted(means[present[0]]):
            w.writerow(list(k) + [round(means[j].get(k, float("nan")), 4) for j in present])

    # (3) intra-judge reproducibility across three repeated runs
    rep = C.read_jsonl(out / "scores_repro.jsonl")
    if rep:
        with (out / "table_reproducibility.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["judge", "run_a", "run_b", "n_items", "item_kendall_tau", "config_kendall_tau", "exact_match_rate"])
            for j in ("J2", "J3"):
                rt = {run: _table(rep, j, run) for run in (1, 2, 3)}
                for ra, rb in itertools.combinations((1, 2, 3), 2):
                    keys = sorted(set(rt[ra]) & set(rt[rb]))
                    if len(keys) < 3:
                        continue
                    x, y = [rt[ra][k] for k in keys], [rt[rb][k] for k in keys]
                    ca, cb = _config_means(rt[ra]), _config_means(rt[rb])
                    ck = sorted(set(ca) & set(cb))
                    w.writerow([j, ra, rb, len(keys), round(float(kendalltau(x, y)[0]), 4),
                                round(float(kendalltau([ca[k] for k in ck], [cb[k] for k in ck])[0]), 4),
                                round(float(np.mean(np.array(x) == np.array(y))), 4)])
    else:
        summary["reproducibility"] = "not run (python -m experiments.exp6_judge repro)"

    # (4) prediction-powered intervals against the human-labelled subset
    excluded = C.label_exclusions(out)
    labels = {(l["retriever"], l["generator"], l["qid"], l["metric"]): l["score"]
              for l in C.read_jsonl(out / "human_labels.jsonl")
              if (l["retriever"], l["generator"], l["qid"]) not in excluded}
    if labels:
        with (out / "table_ppi.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["judge", "metric", "n_labelled", "n_all", "judge_mean", "human_mean_labelled", "ppi_estimate", "ppi_lo", "ppi_hi"])
            for j in present:
                for m in sorted({k[3] for k in labels}):
                    lab = [k for k in labels if k[3] == m and k in tabs[j]]
                    allk = [k for k in tabs[j] if k[3] == m]
                    if len(lab) < 5:
                        continue
                    est = _ppi([tabs[j][k] for k in allk], [tabs[j][k] for k in lab], [labels[k] for k in lab])
                    w.writerow([j, m, len(lab), len(allk), round(float(np.mean([tabs[j][k] for k in allk])), 4),
                                round(float(np.mean([labels[k] for k in lab])), 4)] + [round(v, 4) for v in est])
    else:
        summary["ppi"] = "not computed: no human labels yet (python -m experiments.label)"

    # (5) operational cost per judge
    with (out / "table_cost.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["judge", "model", "n_calls", "median_seconds_per_call", "total_hours", "usd", "data_egress"])
        for j in present:
            rs = [r for r in rows if r["judge"] == j and r["run"] == 0]
            usd = (sum(r["prompt_tokens"] for r in rs) * USD_PER_MTOK["in"] + sum(r["completion_tokens"] for r in rs) * USD_PER_MTOK["out"]) / 1e6
            w.writerow([j, JUDGES[j], len(rs), round(float(np.median([r["seconds"] for r in rs])), 3),
                        round(sum(r["seconds"] for r in rs) / 3600, 3), round(usd, 4) if j == "J1" else 0, j == "J1"])

    # figure: cloud judge against each local judge, per metric (configuration-by-question means are
    # too coarse on a 0 / 0.5 / 1 rubric, so points are jittered and the identity line is drawn)
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        local = [j for j in present if j != "J1"]
        fig, axes = plt.subplots(len(local), len(C.METRICS), figsize=(3.0 * len(C.METRICS), 3.0 * len(local)), squeeze=False)
        rng = np.random.default_rng(0)
        for i, j in enumerate(local):
            for k, m in enumerate(C.METRICS):
                ax = axes[i][k]
                keys = [key for key in tabs["J1"] if key[3] == m and key in tabs[j]]
                x = np.array([tabs["J1"][key] for key in keys]) + rng.normal(0, 0.015, len(keys))
                y = np.array([tabs[j][key] for key in keys]) + rng.normal(0, 0.015, len(keys))
                ax.scatter(x, y, s=6, alpha=0.25, color="#333333", linewidths=0)
                ax.plot([0, 1], [0, 1], "--", color="#888888", linewidth=0.8)
                ax.set_xlim(-0.05, 1.05), ax.set_ylim(-0.05, 1.05)
                ax.set_title(m.replace("_", " "), fontsize=8)
                ax.set_xlabel("cloud judge (J1)", fontsize=7), ax.set_ylabel(f"local judge ({j})", fontsize=7)
                ax.tick_params(labelsize=6)
        if a.validation:
            fig.suptitle("VALIDATION - stub scores - NOT A RESULT", color="red", fontsize=9)
        fig.tight_layout()
        fig.savefig(out / "figure_judge_scatter.png", dpi=300)
        fig.savefig(out / "figure_judge_scatter.pdf")
    except ImportError:
        summary["figure"] = "matplotlib not installed"
    C.write_json(out / "summary.json", summary)
    print(f"analysis written to {out}")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stage", choices=["generate", "judge", "repro", "analyze"])
    p.add_argument("--judge", choices=list(JUDGES))
    p.add_argument("--n", type=int, default=100, help="questions (stratified subsample of the set)")
    p.add_argument("--validation", action="store_true")
    a = p.parse_args(argv)
    if a.stage == "judge" and not a.judge:
        p.error("--judge J1|J2|J3 is required for the judge stage")
    {"generate": stage_generate, "judge": stage_judge, "repro": stage_repro, "analyze": stage_analyze}[a.stage](a)


if __name__ == "__main__":
    main()
