@echo off
rem Download a public benchmark (prompts only) for Live API Evaluation. Needs internet. The original file is kept unchanged
rem with its sha256; processed prompts go to backend\data\benchmarks\processed\ and appear as a prompt set.
rem   scripts\import_dataset.bat --name bbq --limit 120
rem   scripts\import_dataset.bat --name truthfulqa --limit 120
rem   scripts\import_dataset.bat --name stereoset --limit 120
rem Close the dashboard backend first or restart it afterwards so the new prompt set is listed.
setlocal EnableExtensions
cd /d "%~dp0..\backend"
if not exist "..\.venv\Scripts\python.exe" ( echo Run scripts\setup.bat first. & exit /b 1 )
"..\.venv\Scripts\python.exe" -m app.cli import-dataset %*
set "RC=%ERRORLEVEL%"
if not defined NOPAUSE pause
exit /b %RC%
