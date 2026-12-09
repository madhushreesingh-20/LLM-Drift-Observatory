@echo off
rem Deletes ONLY demonstration-session data (monitoring runs and simulations created in the dashboard).
rem Archived responses, curated prompts and the six preset simulations are never touched.
setlocal EnableExtensions
cd /d "%~dp0..\backend"
"..\.venv\Scripts\python.exe" -m app.cli reset-demo
if not defined NOPAUSE pause
