@echo off
rem Run live monitoring round(s) from the command line (works while the dashboard is open, and from Task Scheduler).
rem Needs an API key in .env. Use a model id exactly as your provider lists it (see Live Model Monitoring). Examples:
rem   scripts\monitor.bat --provider openai --model gpt-4o-mini --prompt-set research --rounds 5
rem   scripts\monitor.bat --provider openrouter --model meta-llama/llama-3.1-8b-instruct --series "Llama 3.1" --release-date 2024-07 --rounds 5
rem   scripts\monitor.bat --provider gemini --model <model id> --prompt-set standard
setlocal EnableExtensions
cd /d "%~dp0..\backend"
if not exist "..\.venv\Scripts\python.exe" ( echo Run scripts\setup.bat first. & exit /b 1 )
"..\.venv\Scripts\python.exe" -m app.cli monitor %*
exit /b %ERRORLEVEL%
