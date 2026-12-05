"""Small helpers for the notebooks in notebooks/2_target_stack/.

The notebooks do not re-implement the experiments. They call the same functions the
command-line runners call (through ``run``) and then show the files those runners wrote,
so a notebook and its script can never drift apart.
"""

from __future__ import annotations

import importlib
import json
import os
from pathlib import Path

from . import common as C

# Stub mode: no models, no network, meaningless numbers. For checking that the code runs.
VALIDATION = os.environ.get("OPERA_VALIDATION", "0") == "1"


def results(name: str = "") -> Path:
    """Folder an experiment writes to: results/<name>, or results/_validation/<name> in stub mode."""
    return C.ROOT / "results" / ("_validation" if VALIDATION else "") / name


def banner() -> None:
    mode = "VALIDATION (stub components; numbers are meaningless)" if VALIDATION else "MEASURED (real models)"
    print(f"project root : {C.ROOT}\nmode         : {mode}\nresults in   : {results()}")


def run(module: str, *args) -> None:
    """Run one stage of experiments/<module>.py exactly as the command line would.

    run("exp6_judge", "generate", "--n", 100)  ==  python -m experiments.exp6_judge generate --n 100
    """
    argv = [str(a) for a in args] + (["--validation"] if VALIDATION else [])
    print(f">>> python -m experiments.{module} {' '.join(argv)}", flush=True)
    try:
        importlib.import_module(f"experiments.{module}").main(argv)
    except SystemExit as e:  # the runners stop with a message instead of a traceback
        if e.code not in (None, 0):
            print(f"\nSTOPPED: {e.code}")


def table(path, **kw):
    """Show a CSV written by a runner as a table (None, with a hint, if it does not exist yet)."""
    import pandas as pd

    path = Path(path)
    if not path.exists():
        print(f"{path.name} does not exist yet. Run the stage above first.")
        return None
    return pd.read_csv(path, **kw)


def jsonl(path):
    """Show a JSON-lines checkpoint as a table."""
    import pandas as pd

    rows = C.read_jsonl(Path(path))
    if not rows:
        print(f"{Path(path).name} does not exist yet or is empty. Run the stage above first.")
        return None
    return pd.DataFrame(rows)


def figure(path, width: int = 760):
    """Show a PNG written by a runner."""
    from IPython.display import Image, display

    path = Path(path)
    if not path.exists():
        print(f"{path.name} does not exist yet. Run the analysis stage above first.")
        return
    display(Image(filename=str(path), width=width))


def manifest(path) -> None:
    """Print the machine-and-software record a runner saved beside its results."""
    path = Path(path)
    if not path.exists():
        print(f"{path} does not exist yet.")
        return
    m = json.loads(path.read_text(encoding="utf-8"))
    for k in ("label", "written_utc", "platform", "processor", "ram_total_gb", "python", "torch_device", "packages",
              "corpus_fingerprint", "n_questions", "n_chunks"):
        if k in m:
            print(f"{k:<20} {m[k]}")
    if isinstance(m.get("ollama"), dict):
        print(f"{'ollama':<20} {m['ollama'].get('version', m['ollama'])}")
