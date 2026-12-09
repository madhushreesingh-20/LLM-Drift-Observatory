@echo off
rem LLM Drift Monitor - start the backend (one worker) and open the dashboard at http://127.0.0.1:8000
setlocal EnableExtensions
cd /d "%~dp0.."
set "URL=http://127.0.0.1:8000"

if not exist ".venv\Scripts\python.exe" (
  echo First start: running setup.
  set "NOPAUSE=1"
  call "%~dp0setup.bat" || goto :fail
)

rem ---- Already running? Then do not start a second backend: just open the dashboard.
call :ready 2
if not errorlevel 1 (
  echo The dashboard is already running.
  start "" "%URL%/#overview"
  exit /b 0
)

echo Starting the backend in its own window (close that window to stop the dashboard)...
start "LLM Drift Monitor backend" /D "%CD%\backend" /min cmd /k ""%CD%\.venv\Scripts\python.exe" -m app.cli serve"

rem ---- Wait for real readiness (health endpoint reports ready), up to 120 seconds.
set /a N=0
:wait
call :ready 2
if not errorlevel 1 goto :up
set /a N+=1
if %N% GEQ 120 (
  echo [ERROR] The backend did not become ready within 2 minutes. Look at the "LLM Drift Monitor backend" window.
  goto :fail
)
timeout /t 1 /nobreak >nul
goto :wait

:up
echo Backend ready. Preflight verification:
powershell -NoProfile -Command "try { $p = Invoke-RestMethod '%URL%/api/preflight' -TimeoutSec 60; foreach ($c in $p.checks) { $s = 'FAIL'; if ($c.ok) { $s = ' OK ' }; Write-Host ('  [' + $s + '] ' + $c.check + ': ' + $c.detail) } } catch { Write-Host '  (preflight could not be read)' }"
start "" "%URL%/#overview"
echo Dashboard opened at %URL%
exit /b 0

:ready
rem errorlevel 0 when /api/health answers with ready=true
powershell -NoProfile -Command "try { $r = Invoke-RestMethod '%URL%/api/health' -TimeoutSec %1; if ($r.ready) { exit 0 } else { exit 1 } } catch { exit 1 }" >nul 2>&1
exit /b %ERRORLEVEL%

:fail
if not defined NOPAUSE pause
exit /b 1
