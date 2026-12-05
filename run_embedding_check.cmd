@echo off
rem Experiment 4 end-to-end sensitivity check: all seven embedding models through the full pipeline.
rem Results go to results\exp4b. Safe to interrupt; double-click again to resume.
setlocal
cd /d "%~dp0"
set "UV_PROJECT_ENVIRONMENT=%LOCALAPPDATA%\dmat-dev-venv"
set "PYTHONUTF8=1"
uv run python -m experiments.exp4b_sensitivity %*
echo.
pause
