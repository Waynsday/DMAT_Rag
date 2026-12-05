@echo off
rem One-command run of the OPERA-RAG experiments on Windows. Double-click, or run from a terminal.
rem Extra arguments are passed on, e.g.  run_all.cmd --only exp6   or   run_all.cmd --skip-cloud
setlocal
cd /d "%~dp0"
rem Keep the environment outside OneDrive: it is several GB and sync locks break installs.
set "UV_PROJECT_ENVIRONMENT=%LOCALAPPDATA%\dmat-dev-venv"
set "PYTHONUTF8=1"
where uv >nul 2>nul
if errorlevel 1 (
  echo uv is not installed. Run:  winget install astral-sh.uv   then open a NEW terminal and run this again.
  goto :end
)
echo Building the Python environment ^(first time: several minutes^)...
uv sync --python 3.12
if errorlevel 1 (
  echo uv sync failed. Copy the text above to Claude.
  goto :end
)
uv run python -m experiments.run_all %*
:end
echo.
pause
