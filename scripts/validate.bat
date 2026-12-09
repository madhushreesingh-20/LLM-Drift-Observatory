@echo off
rem Multi-seed validation of the drift detector on HELD-OUT synthetic seeds (about 1-3 minutes).
rem Writes backend\data\validation\detector_validation.json and .csv; the Simulation page shows the result.
rem   scripts\validate.bat            30 held-out seeds per scenario
rem   scripts\validate.bat --quick    6 seeds (fast check)
setlocal EnableExtensions
cd /d "%~dp0..\backend"
if not exist "..\.venv\Scripts\python.exe" ( echo Run scripts\setup.bat first. & exit /b 1 )
"..\.venv\Scripts\python.exe" -m app.cli validate %*
set "RC=%ERRORLEVEL%"
if not defined NOPAUSE pause
exit /b %RC%
