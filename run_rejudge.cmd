@echo off
rem Re-judge Experiments 6 and 7 with the local judges held to JSON output. Double-click to run.
rem First-run results are set aside in results\exp6\unconstrained and results\exp7\unconstrained.
setlocal
cd /d "%~dp0"
set "UV_PROJECT_ENVIRONMENT=%LOCALAPPDATA%\dmat-dev-venv"
set "PYTHONUTF8=1"
uv run python -m experiments.rejudge %*
echo.
pause
