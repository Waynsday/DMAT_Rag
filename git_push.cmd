@echo off
rem Commit everything in dmat_dev and push it to the private GitHub repository (origin, branch main).
rem It shows what will be committed and waits for a key press before committing. Close the window to cancel.
setlocal
cd /d "%~dp0"
echo Remote:
git remote get-url origin
echo.
rem Rebuild the staging area from scratch so that files newly listed in .gitignore are left out.
git rm -r --cached -q . >nul 2>nul
git add -A
if errorlevel 1 goto :fail
git diff --cached --name-only --diff-filter=AMR | findstr /i /r "^\.env$ /\.env$ quickpass /lancedb/ /chroma/ ^_to_delete/ ^reference_papers/" >nul
if not errorlevel 1 (
  echo STOPPED: a file that should stay out of the repository is staged. Nothing was committed. Tell Claude. The file(s):
  git diff --cached --name-only --diff-filter=AMR | findstr /i /r "^\.env$ /\.env$ quickpass /lancedb/ /chroma/ ^_to_delete/ ^reference_papers/"
  goto :end
)
echo Files to be committed (summary):
git diff --cached --shortstat
git diff --cached --dirstat=files,0
echo.
echo Press any key to commit and push, or close this window to cancel.
pause >nul
git commit -m "OPERA-RAG: Windows experiment runs, JSON-constrained local judges, results for Exp 1-9" -m "Adds the one-command runner, baselines, re-judging with constrained output, the embedding sensitivity check, labelling launchers, supplementary statistics, and the result files from the December 2026 runs." -m "Co-Authored-By: Claude Fable 5.2 <noreply@anthropic.com>" -m "Claude-Session: https://claude.ai/code/session_011oU9i71oi6d1LuVZicAu4o"
git push origin main
if errorlevel 1 goto :fail
echo.
echo Pushed.
goto :end
:fail
echo.
echo Something failed above. Copy the message and send it to Claude.
:end
echo.
pause
