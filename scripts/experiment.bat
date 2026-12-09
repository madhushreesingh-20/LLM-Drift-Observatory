@echo off
rem Controlled deployment-change experiment on a REAL model: N rounds as deployed, then N rounds with a system prompt,
rem then reports whether the change-point detector found the change at the right round.
rem Example:  scripts\experiment.bat --provider openai --model gpt-4o-mini --condition english_only --rounds-each 5
rem (needs an API key in .env; 10 rounds x 395 research prompts = 3950 requests, which may be charged by the provider;
rem  use --prompt-set extended for 300 requests)
rem Conditions: english_only, cautious, concise.  Prompt set (default research): --prompt-set standard|extended|research
setlocal EnableExtensions
cd /d "%~dp0..\backend"
if not exist "..\.venv\Scripts\python.exe" ( echo Run scripts\setup.bat first. & exit /b 1 )
"..\.venv\Scripts\python.exe" -m app.cli experiment %*
set "RC=%ERRORLEVEL%"
if not defined NOPAUSE pause
exit /b %RC%
