@echo off
rem Redo the Experiment 6 analysis (run this after the labels are finished).
setlocal
cd /d "%~dp0"
set "UV_PROJECT_ENVIRONMENT=%LOCALAPPDATA%\dmat-dev-venv"
set "PYTHONUTF8=1"
uv run python -m experiments.exp6_judge analyze
echo.
pause
