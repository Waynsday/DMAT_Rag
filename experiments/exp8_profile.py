"""Experiment 8 - resource profile of the target stack, one run per platform (Sections 4.10, 5.5).

    python -m experiments.exp8_profile run        # on the M3, and again on the Windows PC
    python -m experiments.exp8_profile analyze    # on the machine holding both result folders

Serves 50 questions through the framework defaults (hybrid RRF k = 60, top-k = 5,
structured prompt, Qwen2.5-7B Q4_K_M) and records end-to-end latency, time to
first token, retrieval time, generation time, tokens per second, runner and
Ollama resident memory, embedding encode latency per chunk and index size on
disk. Two warm-up queries are served first and discarded. Results go to
results/exp8/<platform>/; copy the Windows folder into the same place on the
Mac before running analyze.

Close other applications before running: this measures the machine, not the stack alone.
"""

from __future__ import annotations

import argparse
import csv
import time

import numpy as np

from . import common as C

N_QUERIES, WARMUP = 50, 2
FIELDS = ["total_s", "ttft_s", "retrieval_s", "gen_s", "tokens_per_s"]


def run(a):
    tag = a.tag or C.platform_tag()
    out = C.results_dir("exp8", a.validation) / tag
    out.mkdir(parents=True, exist_ok=True)
    path = out / "queries.jsonl"
    if C.read_jsonl(path):
        raise SystemExit(f"{path} already has data. Delete the folder to re-run; a profile must come from one uninterrupted session.")
    qs = C.load_questions(a.validation, N_QUERIES)
    chunks = C.load_chunks(a.validation)
    rss0 = C.self_rss_mb()
    t0 = time.perf_counter()
    hr = C.build_index(chunks, a.validation, out / "lancedb")
    index_s = time.perf_counter() - t0
    emb = hr.embedder
    t0 = time.perf_counter()
    emb.encode_documents([c.text for c in chunks])  # second pass: weights already loaded, so this is encode time alone
    encode_ms = 1000 * (time.perf_counter() - t0) / len(chunks)
    index_mb = sum(f.stat().st_size for f in (out / "lancedb").rglob("*") if f.is_file()) / 2**20
    strat = C.STRATEGIES["hybrid_rrf60"]
    for i, q in enumerate(C.progress(qs[:WARMUP] + qs, WARMUP + len(qs), "profile")):
        t0 = time.perf_counter()
        ctx = C.retrieve(hr, q["question"], strat, 5, a.validation)
        ret = time.perf_counter() - t0
        res = C.generate(C.GEN_QWEN, C.build_prompt("structured", q["question"], ctx), ctx, a.validation, stream_timing=True)
        if i < WARMUP:
            continue
        C.append_jsonl(path, {"qid": q["qid"], "total_s": ret + res["seconds"], "ttft_s": ret + (res["ttft"] or 0.0),
                              "retrieval_s": ret, "gen_s": res["seconds"],
                              "tokens_per_s": res["completion_tokens"] / res["seconds"] if res["seconds"] else 0.0,
                              "completion_tokens": res["completion_tokens"], "prompt_tokens": res["prompt_tokens"],
                              "runner_rss_mb": C.self_rss_mb(), "ollama_rss_mb": 0.0 if a.validation else C.ollama_processes_rss_mb(),
                              **({"ollama_model_mb": 0.0, "ollama_vram_mb": 0.0} if a.validation else C.ollama_memory_mb())})
    accel = None
    if not a.validation:
        try:
            import requests

            accel = [{"model": m["name"], "size_gb": round(m.get("size", 0) / 2**30, 2), "vram_gb": round(m.get("size_vram", 0) / 2**30, 2)}
                     for m in requests.get(f"{C.OLLAMA}/api/ps", timeout=5).json().get("models", [])]
        except Exception as e:
            accel = {"error": str(e)}
    C.write_manifest(out, a.validation, {"tag": tag, "n_chunks": len(chunks), "index_build_s": round(index_s, 2),
                                         "encode_ms_per_chunk": round(encode_ms, 2), "index_mb": round(index_mb, 4),
                                         "runner_rss_mb_before_index": rss0, "embedding": emb.model_id, "generator": C.GEN_QWEN,
                                         "ollama_loaded_models": accel, "corpus_fingerprint": C.corpus_fingerprint(chunks)})
    print(f"profile written to {out}")


def analyze(a):
    import json

    base = C.results_dir("exp8", a.validation)
    plats = sorted(d for d in base.iterdir() if d.is_dir() and (d / "queries.jsonl").exists())
    if not plats:
        raise SystemExit("No platform folders with queries.jsonl under results/exp8/.")
    data = {p.name: C.read_jsonl(p / "queries.jsonl") for p in plats}
    man = {p.name: json.loads((p / "manifest.json").read_text(encoding="utf-8")) for p in plats}
    p95 = lambda v: np.quantile(v, 0.95)
    with (base / "table_profile.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["quantity"] + [f"{n} ({s})" for n in data for s in ("value", "ci_lo", "ci_hi")])
        for fld in FIELDS:
            for name, stat in (("median", np.median), ("p95", p95)):
                w.writerow([f"{fld} {name}"] + [round(v, 4) for n in data for v in C.bootstrap_ci([r[fld] for r in data[n]], stat)])
        for fld in ("runner_rss_mb", "ollama_rss_mb", "ollama_model_mb", "ollama_vram_mb"):
            w.writerow([f"{fld} peak"] + [x for n in data for x in (max((r.get(fld) or 0.0) for r in data[n]), "", "")])
        for key in ("encode_ms_per_chunk", "index_mb", "index_build_s", "n_chunks", "ram_total_gb", "platform", "label"):
            w.writerow([key] + [x for n in data for x in (man[n].get(key), "", "")])
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(5.6, 3.4))
        hi = max(r["total_s"] for rs in data.values() for r in rs)
        for (n, rs), ls in zip(data.items(), ["-", "--", ":", "-."]):
            ax.hist([r["total_s"] for r in rs], bins=np.linspace(0, hi, 21), histtype="step", color="#222222", linestyle=ls, label=n)
        ax.set_xlabel("End-to-end latency (s)"), ax.set_ylabel("Queries")
        ax.legend(fontsize=7, frameon=False)
        if a.validation:
            ax.set_title("VALIDATION - NOT A RESULT", color="red", fontsize=9)
        fig.tight_layout()
        fig.savefig(base / "figure_latency_distribution.png", dpi=300)
        fig.savefig(base / "figure_latency_distribution.pdf")
    except ImportError:
        pass
    print(f"wrote {base / 'table_profile.csv'} for platforms: {', '.join(data)}")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=["run", "analyze"])
    p.add_argument("--tag", help="platform label; defaults to e.g. darwin-arm64 or windows-amd64")
    p.add_argument("--validation", action="store_true")
    a = p.parse_args(argv)
    run(a) if a.cmd == "run" else analyze(a)


if __name__ == "__main__":
    main()
