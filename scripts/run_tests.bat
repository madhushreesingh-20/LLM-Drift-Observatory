@echo off
rem LLM Drift Monitor - automated tests (unit, statistics, database concurrency, API, end-to-end demonstration).
setlocal EnableExtensions
cd /d "%~dp0.."
if not exist ".venv\Scripts\python.exe" ( echo Run scripts\setup.bat first. & goto :fail )
".venv\Scripts\python.exe" -m pytest -q %*
set "RC=%ERRORLEVEL%"
if not defined NOPAUSE pause
exit /b %RC%
:fail
if not defined NOPAUSE pause
exit /b 1
