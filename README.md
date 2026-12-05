# dmat_dev: code and data for the OPERA-RAG experiments

Offline retrieval-augmented generation for the DMAT project: a reference framework (`opera_rag/`), the experiments
that evaluate it (`experiments/`), and a captioned notebook for each of them (`notebooks/`).

## Layout

```
dmat_dev/
  run_all.cmd          one-command run of the whole experiment set (Windows)
  notebooks/           every experiment as a captioned notebook; README.md inside is the index
    1_development_stack/   the early notebooks E1 to E6 (LangChain, ChromaDB, cloud judge)
    2_target_stack/        all nine experiments as run on this machine, the question set, a framework tour
    _originals/            the early notebooks exactly as first written
  experiments/         the experiment scripts (the notebooks call these) and RUNBOOK.md
  opera_rag/           the framework: config, ingest, embed, retrieve, generate, audit, pipeline, server
    prompts/           the three prompt templates
  docs/E2.2_docs/      the corpus: five laboratory manuals (PDF)
  results/             everything the experiments write
    question_set/      the fixed 300-question set
    exp1 ... exp9/     one folder per experiment, each with a manifest.json
    exp9_m3/           Experiment 9 as first run on the M3 MacBook Air
    legacy/            saved outputs of the early notebooks E3, E4, E6
    _validation/       stub-mode output: proves the code runs, never a result
    _archive/          results set aside because they came from another machine
    _logs/, _run_status.json   written by run_all
  schemas/             JSON schema of the audit event
  scripts/             figure rendering for Experiment 9
  assets/              images used by the notebooks
  pyproject.toml, uv.lock   the Python environment (Python 3.12, managed with uv)
  .env                 API keys (not in git)
```

## Setup (Windows)

1. Install [Ollama](https://ollama.com/download) and uv (`winget install astral-sh.uv`), then open a new terminal.
2. Put a current `OPENAI_API_KEY=...` line in `.env` (needed only for the question set and the one cloud judge).
3. Double-click `run_all.cmd`. It builds the environment in `%LOCALAPPDATA%\dmat-dev-venv` (outside OneDrive), pulls
   the Ollama models, checks the GPU, and runs every experiment in order.

On macOS or Linux: `uv sync --python 3.12`, then `uv run python -m experiments.run_all`.

## Three ways to run the experiments

| You want | Use |
| --- | --- |
| Everything, unattended | `run_all.cmd` |
| One experiment, step by step, with explanations | the notebook in `notebooks/2_target_stack/` |
| One stage from a terminal | `uv run python -m experiments.<script> <stage>` (see `experiments/RUNBOOK.md`) |

All three run the same code and write to the same `results/` folders, so they can be mixed: start in a notebook,
finish with `run_all.cmd`, or the reverse. Finished work is always skipped.

## Opening the notebooks

In a terminal in this folder:

```
set UV_PROJECT_ENVIRONMENT=%LOCALAPPDATA%\dmat-dev-venv
uv run jupyter lab
```

Jupyter opens in the browser already using the project environment. In VS Code instead, open a notebook, choose
*Select Kernel* > *Python Environments*, and pick `%LOCALAPPDATA%\dmat-dev-venv\Scripts\python.exe`.

## Rules the code keeps

- Every script writes only under `results/`, and every results folder has a `manifest.json` recording the machine,
  the software versions and the corpus fingerprint.
- Long steps checkpoint to `.jsonl` files and resume when run again.
- Stub mode (`--validation`, or `nb.VALIDATION = True` in a notebook) writes to `results/_validation/` and stamps
  everything `VALIDATION`. It is for checking that code runs.
- A run stops if the corpus extracted on this machine differs from the one the question set was written from.
- Only three steps send anything off the machine, all to the same cloud model: building the question set, the judge of
  Experiment 5, and cloud judge J1 in Experiment 6.

`README_OPERA_RAG.md` describes the framework package on its own, as shipped in the reference bundle.
