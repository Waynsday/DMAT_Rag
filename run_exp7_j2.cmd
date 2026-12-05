@echo off
rem Resume the experiment sequence with judge J2 (Qwen) for Experiment 7.
rem Finished steps are skipped, so this goes straight to the Experiment 7 judging.
cd /d "%~dp0"
call run_all.cmd --exp7-judge J2
