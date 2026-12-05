"""Re-judge Experiments 6 and 7 with the local judges held to JSON output.

    python -m experiments.rejudge [--validation]

Why: in the first run the local judges were free to write prose. Judge J3 wrote its reasoning
before its score and was cut off by the token limit, so 81% of its replies carried no score.
The local judges now use constrained decoding (see common.SCORE_SCHEMA), the same output
contract the cloud judge already had.

What it does, in order:
  1. Sets the first run's local-judge scores and tables aside (nothing is deleted):
       results/exp6/unconstrained/   results/exp7/unconstrained/
     Cloud-judge (J1) scores and all generated answers are kept and reused.
  2. Experiment 6: judge J2, judge J3, reproducibility runs, analysis.
  3. Experiment 7: judge J2, analysis.
Safe to interrupt and run again: finished calls are skipped, and step 1 happens only once.
"""

from __future__ import annotations

import argparse
import shutil
import time

from . import common as C
from .run_all import keep_awake, now, run_step


def set_aside(validation: bool) -> None:
    for exp in ("exp6", "exp7"):
        out = C.results_dir(exp, validation)
        old = out / "unconstrained"
        if (old / "_done.json").exists():
            continue
        old.mkdir(parents=True, exist_ok=True)
        for f in list(out.glob("table_*.csv")) + list(out.glob("figure_*.*")) + [out / "summary.json"]:
            if f.exists():
                shutil.copy2(f, old / f.name)
        scores = out / "scores.jsonl"
        rows = C.read_jsonl(scores) if scores.exists() else []
        keep = [r for r in rows if r["judge"] == "J1"]
        if rows:
            shutil.copy2(scores, old / "scores.jsonl")          # full first-run file, untouched
            tmp = out / "scores.jsonl.tmp"
            tmp.write_text("", encoding="utf-8")
            for r in keep:
                C.append_jsonl(tmp, r)
            tmp.replace(scores)
        rep = out / "scores_repro.jsonl"
        if rep.exists():
            shutil.move(str(rep), str(old / "scores_repro.jsonl"))
        C.write_json(old / "_done.json", {"set_aside": now(), "rows_moved": len(rows) - len(keep), "j1_rows_kept": len(keep),
                                          "note": "first run: local judges without constrained output"})
        print(f"{exp}: first-run local-judge results set aside in {old.name}/ ({len(rows) - len(keep)} rows; {len(keep)} cloud rows kept)")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--validation", action="store_true")
    a = p.parse_args(argv)
    keep_awake()
    v = ["--validation"] if a.validation else []
    if not a.validation:
        r = C.ollama_generate(C.GEN_QWEN, 'Reply with the JSON object {"score": 1}.', max_tokens=40, json_schema=C.SCORE_SCHEMA)
        if C.parse_score(r["text"]) is None:
            raise SystemExit(f"Constrained output check failed; the judge replied: {r['text']!r}. Nothing was changed. Tell Claude.")
        print("constrained output check passed:", r["text"])
    set_aside(a.validation)
    base = C.results_dir("exp6", a.validation).parent
    logs = base / "_logs"
    logs.mkdir(parents=True, exist_ok=True)
    status_path = base / "_rejudge_status.json"
    status = {}
    steps = [("exp6-judge-J2", "exp6_judge", ["judge", "--judge", "J2"]),
             ("exp6-judge-J3", "exp6_judge", ["judge", "--judge", "J3"]),
             ("exp6-repro", "exp6_judge", ["repro"]),
             ("exp6-analyze", "exp6_judge", ["analyze"]),
             ("exp7-judge-J2", "exp7_ablation", ["judge", "--judge", "J2"]),
             ("exp7-analyze-J2", "exp7_ablation", ["analyze", "--judge", "J2"])]
    for name, module, args in steps:
        print(f"\n=== {name} ===", flush=True)
        t0 = time.time()
        status[name] = {"state": "running", "started": now()}
        C.write_json(status_path, status)
        code = run_step(module, args + v, logs / f"rejudge-{name}.log")
        status[name].update(state="ok" if code == 0 else "failed", minutes=round((time.time() - t0) / 60, 1))
        C.write_json(status_path, status)
        if code != 0:
            raise SystemExit(f"{name} failed. The log is results/_logs/rejudge-{name}.log. Tell Claude.")
    print("\nAll re-judging finished.")


if __name__ == "__main__":
    main()
