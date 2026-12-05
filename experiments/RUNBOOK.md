# OPERA-RAG experiment runbook

Everything runs from the `dmat_dev` folder. Every script writes only under
`dmat_dev/results/`, resumes where it stopped if interrupted, and records the
machine and software in a `manifest.json` beside its output.

Each script also accepts `--validation`, which uses stub components and writes
to `results/_validation/`. That mode exists to check the code runs; its numbers
are meaningless and are stamped as such.

## Quick path: everything in one sequence (Windows PC)

1. Install [Ollama for Windows](https://ollama.com/download) and uv (`winget install astral-sh.uv`),
   then open a new terminal so both are on the PATH. Make sure Ollama is running.
2. Check `dmat_dev\.env` holds a current `OPENAI_API_KEY=...` line.
3. Pause OneDrive sync and close other GPU-heavy programs.
4. Double-click `dmat_dev\run_all.cmd` (or run it from a terminal in `dmat_dev`).

`run_all.cmd` builds the Python environment outside OneDrive (`%LOCALAPPDATA%\dmat-dev-venv`), then
runs `python -m experiments.run_all`, which: pulls any missing Ollama model; checks the generator is on
the GPU and the OpenAI key works; checks the corpus matches the question set; moves results produced on
another machine to `results\_archive\`; then runs Experiments 4, 3, 8, 1, 2, 5, 9, 6 and 7 in that order (short ones first). It keeps the
PC awake while it runs. Stop it with Ctrl+C at any time and start it again the same way; finished steps
are skipped and long steps continue from their checkpoints.

Where to look: `results\_run_status.json` (one line per step), `results\_logs\<step>.log` (full output).
Claude reads `results\` directly from this folder; nothing needs copying.

Useful variants: `run_all.cmd --skip-cloud` (everything except the cloud judge: J1 in Experiment 6 and all of Experiment 5), `run_all.cmd --only exp6`,
`run_all.cmd --exp7-judge J2`, `run_all.cmd --force`.

Afterwards, the one manual part (section 5): `uv run python -m experiments.label`, then
`uv run python -m experiments.exp6_judge analyze`. In a new terminal, first run
`set UV_PROJECT_ENVIRONMENT=%LOCALAPPDATA%\dmat-dev-venv` (cmd) so uv uses the same environment.

The numbered sections below are the same steps run by hand.

## 0. One-time setup (Windows PC, primary machine)

All experiments run on the Windows PC. Commands are for PowerShell.

1. Copy the `dmat_dev` folder from the Mac to the PC. Leave `.venv` behind. The copy must
   include `docs\E2.2_docs\`, `opera_rag\` and `experiments\`.
2. Install [Ollama for Windows](https://ollama.com/download) and uv
   (`winget install astral-sh.uv`), then open PowerShell in `dmat_dev`.
3. Add the packages the runners need and build the environment:
   ```powershell
   uv add scipy psutil faiss-cpu qdrant-client chromadb
   uv sync --python 3.12
   ```
4. Pull the models:
   ```powershell
   ollama pull qwen2.5:7b-instruct-q4_K_M
   ollama pull llama3.1:8b-instruct-q4_K_M
   ollama pull mistral:7b-instruct-q4_K_M
   ollama pull nomic-embed-text
   ```
5. Create `dmat_dev\.env` containing one line, `OPENAI_API_KEY=...`, with a current key.
6. Stop the PC sleeping during long runs: Settings > System > Power > Screen and sleep >
   "When plugged in, put my device to sleep after" > Never. Set it back afterwards.
7. Check the code path with stubs (about a minute, no models, no network):
   ```powershell
   uv run python -m experiments.questions build --n 30 --validation
   uv run python -m experiments.exp6_judge generate --n 10 --validation
   ```
   Both should finish without an error. Their output goes to `results\_validation\` and is
   meaningless by design; do not review it.
8. Confirm Ollama is using the GPU: run `ollama run qwen2.5:7b-instruct-q4_K_M "hello"`, then
   `ollama ps`. The PROCESSOR column should read `100% GPU`.

## 1. Question set (cloud step, run once)

```bash
uv run python -m experiments.questions build --n 300
```

This is one of the two places anything leaves the machine: corpus passages are
sent to `gpt-4o-mini` to write questions. Output:
`results/question_set/questions.jsonl` and `spot_check.csv`.

Open `spot_check.csv`, read the 30 sampled questions, and mark each `y` or `n`.
If more than a few are bad, tell Claude before going further; the set is fixed
once any experiment has used it. The script refuses to overwrite an existing set.

## 2. Experiment 4 - embeddings (no language model)

```bash
uv run python -m experiments.exp4_embeddings run
```

First run downloads six embedding models from Hugging Face. They run on the CPU unless a CUDA build of PyTorch is installed; the manifest records which. Output: `results/exp4/`.

## 3. Experiment 3 - vector databases

```bash
uv run python -m experiments.exp3_vectordb run
```

Output: `results/exp3/`. The corpus is small, so expect the engines to differ by
fractions of a millisecond.

## 4. Experiment 6 - offline judge calibration (the long one)

Run these in order. Each can be stopped with Ctrl+C and re-run; it continues.

```bash
uv run python -m experiments.exp6_judge generate --n 100
uv run python -m experiments.exp6_judge judge --judge J2
uv run python -m experiments.exp6_judge judge --judge J3
uv run python -m experiments.exp6_judge judge --judge J1
uv run python -m experiments.exp6_judge repro
```

Scale, at `--n 100`: 900 generations (9 configurations), then 4,500 judge calls
per judge, then 5,400 more for the reproducibility runs. `judge --judge J1` is
the second and last cloud step: questions, retrieved passages and answers go to
`gpt-4o-mini`. Each line prints an elapsed time and an estimate as it goes.
Always pass the same `--n` to `generate` if you re-run it.

Then label (see section 5) and analyse:

```bash
uv run python -m experiments.exp6_judge analyze
```

`analyze` can be run before labelling; it skips the prediction-powered intervals
and says so in `summary.json`.

## 5. Human labels

```bash
uv run python -m experiments.label
```

A page opens in your browser. For each of 60 answers you give three scores
(faithfulness, relevancy, correctness), each 0, 0.5 or 1. Keys `1` `2` `3` set the
score and move to the next row; `Enter` submits. Every item is saved as you go, so
you can stop (Ctrl+C in Terminal) and continue later with the same command.
Labels go to `results/exp6/human_labels.jsonl`. Re-run `analyze` afterwards.

## 6. Experiment 8 - resource profile

On the PC, with other applications closed:

```powershell
uv run python -m experiments.exp8_profile run
uv run python -m experiments.exp8_profile analyze
```

Output: `results\exp8\windows-amd64\` and `results\exp8\table_profile.csv`.

Optional second platform (about ten minutes on the M3, and the only way the paper can
keep a cross-platform comparison): copy `results\question_set\questions.jsonl` to the same
path on the Mac, run `uv run python -m experiments.exp8_profile run` there, copy the
resulting `results/exp8/darwin-arm64` folder next to the Windows one, and run `analyze`
again. Check that `corpus_fingerprint` matches in the two `manifest.json` files.

## 7. Experiment 7 - ablation (after Experiment 6 is analysed)

Wait for Claude to read the Experiment 6 tables and confirm which local judge to use.

```bash
uv run python -m experiments.exp7_ablation generate --n 40
uv run python -m experiments.exp7_ablation judge --judge J3
uv run python -m experiments.exp7_ablation analyze
```

Scale at `--n 40`: 2,160 generations and 10,800 judge calls. The reranking cells
download `BAAI/bge-reranker-base` on first use.

## Getting results back

When the experiments run in this folder on the PC, Claude reads `dmat_dev\results\` directly. Only if a
run happens on another machine does its `results` folder need copying here (merge, do not delete).
