@echo off
rem Human labelling for Experiment 6 (54 items, saved as you go; run again to resume).
rem The first quick pass is kept as human_labels_quickpass.jsonl and a fresh pass starts.
setlocal
cd /d "%~dp0"
set "UV_PROJECT_ENVIRONMENT=%LOCALAPPDATA%\dmat-dev-venv"
set "PYTHONUTF8=1"
if exist "results\exp6\human_labels.jsonl" if not exist "results\exp6\human_labels_quickpass.jsonl" ren "results\exp6\human_labels.jsonl" human_labels_quickpass.jsonl
uv run python -m experiments.label
echo.
pause
