"""Run the whole OPERA-RAG experiment set in one sequence.

    python -m experiments.run_all                 # everything, in order
    python -m experiments.run_all --only exp6     # one group (exp1 ... exp9), or several: exp1,exp2
    python -m experiments.run_all --skip-cloud    # leave out the cloud judge (J1 in exp6, all of exp5)
    python -m experiments.run_all --force         # re-run steps already recorded as finished

On Windows use run_all.cmd in the dmat_dev folder, which builds the environment first.

What it does, in order:
  preflight  Ollama reachable, models pulled, generator on the GPU, OpenAI key accepted,
             corpus identical to the one the question set was written from, results that
             came from another machine moved to results/_archive/
  exp4       embedding comparison
  exp3       vector database comparison
  exp8       resource profile of this machine
  exp1       simple RAG baseline on one document (development stack)
  exp2       the same pipeline scaled to the full corpus
  exp5       RAGAS-style scores for that pipeline from the cloud judge
  exp9       governance and audit walkthrough
  exp6       generate, judges J2 / J3 / J1, reproducibility runs, analysis
  exp7       ablation: generate, judge, analysis

Safe to stop (Ctrl+C) and start again: finished steps are skipped and the long steps
continue from their own checkpoints. A failed step stops its own group only; the other
groups still run. Everything is written under results/:
  results/_run_status.json   one entry per step: ok / failed / skipped, start, minutes
  results/_logs/<step>.log   full console output of each step
  results/_logs/preflight.json

Not included, because a person has to do it: the human labels (54 answers). After this finishes run
    python -m experiments.label
    python -m experiments.exp6_judge analyze
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path

from . import common as C

MODELS = [C.GEN_QWEN, C.GEN_LLAMA, C.GEN_MISTRAL, "nomic-embed-text", "llama3:8b"]
GROUPS = ["exp4", "exp3", "exp8", "exp1", "exp2", "exp5", "exp9", "exp6", "exp7"]   # short ones first


def steps(a) -> list[tuple[str, str, str, list[str]]]:
    """(group, step id, module, arguments). ``cloud`` in the id marks the egress step."""
    j = a.exp7_judge
    return [
        ("exp4", "exp4-run", "exp4_embeddings", ["run"]),
        ("exp3", "exp3-run", "exp3_vectordb", ["run"]),
        ("exp8", "exp8-run", "exp8_profile", ["run"]),
        ("exp8", "exp8-analyze", "exp8_profile", ["analyze"]),
        ("exp1", "exp1-run", "baselines", ["exp1"]),
        ("exp2", "exp2-run", "baselines", ["exp2"]),
        ("exp5", "exp5-run-cloud", "baselines", ["exp5"]),
        ("exp9", "exp9-run", "exp9_governance", ["run"]),
        ("exp6", "exp6-generate", "exp6_judge", ["generate", "--n", str(a.n6)]),
        ("exp6", "exp6-judge-J2", "exp6_judge", ["judge", "--judge", "J2"]),
        ("exp6", "exp6-judge-J3", "exp6_judge", ["judge", "--judge", "J3"]),
        ("exp6", "exp6-judge-J1-cloud", "exp6_judge", ["judge", "--judge", "J1"]),
        ("exp6", "exp6-repro", "exp6_judge", ["repro"]),
        ("exp6", "exp6-analyze", "exp6_judge", ["analyze"]),
        ("exp7", "exp7-generate", "exp7_ablation", ["generate", "--n", str(a.n7)]),
        ("exp7", f"exp7-judge-{j}", "exp7_ablation", ["judge", "--judge", j]),
        ("exp7", f"exp7-analyze-{j}", "exp7_ablation", ["analyze", "--judge", j]),
    ]


def now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def host() -> dict:
    return {"node": platform.node(), "platform_tag": C.platform_tag()}


def keep_awake() -> None:
    """Ask Windows not to sleep while this process is alive (no effect elsewhere)."""
    if sys.platform == "win32":
        try:
            import ctypes

            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)  # CONTINUOUS | SYSTEM_REQUIRED
        except Exception:
            pass


def archive(path: Path, base: Path) -> None:
    dest = base / "_archive" / f"{path.name}_{time.strftime('%Y%m%d_%H%M%S')}"
    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        shutil.move(str(path), str(dest))
    except OSError as e:
        raise SystemExit(f"Could not move {path} to {dest} ({e}). Pause OneDrive sync, close anything that has "
                         "the folder open, and run again.")
    print(f"  moved {path.name} -> {dest.relative_to(base)}")


def claim_results(base: Path, groups: list[str], status: dict) -> None:
    """Results folders that this machine did not produce are set aside, never mixed into."""
    me = host()
    for g in groups:
        d = base / g
        mark = d / "_host.json"
        if d.exists() and any(d.iterdir()):
            theirs = json.loads(mark.read_text(encoding="utf-8")) if mark.exists() else None
            if theirs != me:
                print(f"{g}: existing results are from {theirs or 'an unrecorded machine'}, not this one")
                archive(d, base)
                for k in [k for k in status if k.split("-")[0] == g]:
                    status.pop(k)
        d.mkdir(parents=True, exist_ok=True)
        C.write_json(mark, me)


def ollama_ready(info: dict, allow_cpu: bool) -> None:
    import requests

    try:
        info["ollama_version"] = requests.get(f"{C.OLLAMA}/api/version", timeout=5).json().get("version")
    except Exception:
        raise SystemExit(f"Ollama is not answering at {C.OLLAMA}. Start it (Start menu > Ollama) and run again.")
    have = {m["name"] for m in requests.get(f"{C.OLLAMA}/api/tags", timeout=10).json().get("models", [])}
    for m in MODELS:
        if m in have or f"{m}:latest" in have:
            continue
        print(f"pulling {m} (one-time download)...", flush=True)
        last = 0.0
        with requests.post(f"{C.OLLAMA}/api/pull", json={"model": m}, stream=True, timeout=None) as r:
            r.raise_for_status()
            for line in r.iter_lines():
                if not line:
                    continue
                d = json.loads(line)
                if d.get("error"):
                    raise SystemExit(f"Could not pull {m}: {d['error']}")
                if d.get("total") and time.time() - last > 15:
                    last = time.time()
                    print(f"  {m}: {100 * d.get('completed', 0) / d['total']:.0f}%", flush=True)
    C.ollama_generate(C.GEN_QWEN, "Say OK.", max_tokens=4)
    ps = [m for m in requests.get(f"{C.OLLAMA}/api/ps", timeout=5).json().get("models", []) if m.get("name") == C.GEN_QWEN]
    size, vram = (ps[0].get("size", 0), ps[0].get("size_vram", 0)) if ps else (0, 0)
    info["generator_gpu_fraction"] = round(vram / size, 3) if size else None
    print(f"Ollama {info['ollama_version']}: generator is {100 * (vram / size if size else 0):.0f}% on the GPU")
    if size and vram < 0.99 * size and not allow_cpu:
        raise SystemExit("The generator is not fully on the GPU, so every timing would be wrong and the run would take "
                         "days. Close other GPU programs, restart Ollama, and run again (or pass --allow-cpu).")


def openai_ready(info: dict) -> None:
    import requests

    C.load_env()
    key = os.environ.get("OPENAI_API_KEY")
    if not key:
        raise SystemExit("OPENAI_API_KEY is missing from dmat_dev/.env (needed for cloud judge J1). "
                         "Add it, or pass --skip-cloud.")
    r = requests.get(f"https://api.openai.com/v1/models/{C.CLOUD_JUDGE}", headers={"Authorization": f"Bearer {key}"}, timeout=30)
    info["openai_key_check"] = r.status_code
    if r.status_code != 200:
        raise SystemExit(f"OpenAI rejected the key in dmat_dev/.env (HTTP {r.status_code}). Put a current key there, "
                         "or pass --skip-cloud to run everything except judge J1.")
    print("OpenAI key accepted")


def run_step(module: str, args: list[str], log: Path) -> int:
    env = dict(os.environ, PYTHONUTF8="1", PYTHONUNBUFFERED="1", HF_HUB_DISABLE_SYMLINKS_WARNING="1")
    cmd = [sys.executable, "-m", f"experiments.{module}"] + args
    with log.open("a", encoding="utf-8") as f:
        f.write(f"\n===== {now()}  {' '.join(cmd[1:])}\n")
        p = subprocess.Popen(cmd, cwd=C.ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                             text=True, encoding="utf-8", errors="replace")
        for line in p.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            f.write(line)
            f.flush()
        return p.wait()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--only", help="comma-separated groups to run: " + ", ".join(GROUPS))
    p.add_argument("--skip-cloud", action="store_true", help="skip judge J1 and the Experiment 6 analysis that needs it")
    p.add_argument("--exp7-judge", choices=["J2", "J3"], default="J3")
    p.add_argument("--n6", type=int, default=100, help="questions in Experiment 6")
    p.add_argument("--n7", type=int, default=40, help="questions in Experiment 7")
    p.add_argument("--force", action="store_true", help="re-run steps already recorded as finished")
    p.add_argument("--allow-cpu", action="store_true")
    p.add_argument("--validation", action="store_true", help="stub components; proves the code path only")
    a = p.parse_args(argv)
    groups = [g.strip() for g in a.only.split(",")] if a.only else GROUPS
    if set(groups) - set(GROUPS):
        p.error(f"unknown group in --only; choose from {', '.join(GROUPS)}")

    keep_awake()
    base = C.ROOT / "results" / ("_validation" if a.validation else "")
    logs = base / "_logs"
    logs.mkdir(parents=True, exist_ok=True)
    spath = base / "_run_status.json"
    status = json.loads(spath.read_text(encoding="utf-8")) if spath.exists() else {}

    print("== preflight ==", flush=True)
    info = {"checked_utc": now(), **host(), "validation": a.validation}
    if not a.validation:
        ollama_ready(info, a.allow_cpu)
        if not a.skip_cloud and {"exp6", "exp5"} & set(groups):
            openai_ready(info)
    if not a.validation:
        info["torch_device"] = C.torch_device()
        print(f"PyTorch (embedding models, reranker) runs on: {info['torch_device']}")
        if sys.platform == "win32" and not info["torch_device"].startswith("cuda"):
            print("  !! PyTorch cannot see the NVIDIA GPU, so those models will use the CPU. The run still works;\n"
                  "     update the NVIDIA driver and run again if you want them on the GPU. Continuing in 20 s.", flush=True)
            time.sleep(20)
    chunks = C.load_chunks(a.validation)  # also refuses a corpus that differs from the question set's
    info.update(n_chunks=len(chunks), corpus_fingerprint=C.corpus_fingerprint(chunks))
    print(f"corpus: {len(chunks)} chunks, fingerprint {info['corpus_fingerprint'][:12]} accepted for the question set")
    claim_results(base, groups, status)
    C.write_json(logs / "preflight.json", info)
    C.write_json(spath, status)

    failed_groups: set[str] = set()
    for group, sid, module, args in steps(a):
        if group not in groups:
            continue
        if group in failed_groups:
            status[sid] = {"state": "not run (an earlier step of this group failed)", "at": now()}
        elif a.skip_cloud and (sid.endswith("-cloud") or sid == "exp6-analyze"):
            status[sid] = {"state": "skipped (--skip-cloud)", "at": now()}
        elif status.get(sid, {}).get("state") == "ok" and not a.force:
            print(f"== {sid}: already finished, skipping ==", flush=True)
            continue
        else:
            if sid == "exp8-run":  # a profile must come from one uninterrupted session
                part = base / "exp8" / C.platform_tag()
                if part.exists():
                    print("exp8: an unfinished or forced profile exists; setting it aside")
                    archive(part, base)
            print(f"\n== {sid} ==", flush=True)
            t0 = time.time()
            started = now()
            rc = run_step(module, args + (["--validation"] if a.validation else []), logs / f"{sid}.log")
            status[sid] = {"state": "ok" if rc == 0 else f"failed (exit {rc})", "started": started,
                           "minutes": round((time.time() - t0) / 60, 1), "args": args}
            if rc != 0:
                failed_groups.add(group)
                print(f"!! {sid} failed; see results/_logs/{sid}.log. Skipping the rest of {group}.", flush=True)
        C.write_json(spath, status)

    print("\n== summary ==")
    for _g, sid, _m, _a in steps(a):
        if sid in status:
            s = status[sid]
            print(f"  {sid:<22} {s['state']:<12} {str(s.get('minutes', '')):>7} min")
    if failed_groups:
        print("\nSome steps failed. Fix the cause and run the same command again; finished steps are skipped.")
        sys.exit(1)
    if "exp6" in groups:
        print("\nLeft for you: the human labels.\n  uv run python -m experiments.label\n"
              "  uv run python -m experiments.exp6_judge analyze")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nStopped. Run the same command again to continue.")
        sys.exit(130)
