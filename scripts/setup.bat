@echo off
rem LLM Drift Monitor - one-time setup. Safe to run again (idempotent).
setlocal EnableExtensions
cd /d "%~dp0.."
echo.
echo === LLM Drift Monitor: setup ===

rem ---- 1. Find Python 3.13 or 3.12
set "PY="
where py >nul 2>&1 && py -3.13 -c "import sys" >nul 2>&1 && set "PY=py -3.13"
if not defined PY where py >nul 2>&1 && py -3.12 -c "import sys" >nul 2>&1 && set "PY=py -3.12"
if not defined PY where python >nul 2>&1 && python -c "import sys; sys.exit(0 if sys.version_info[:2] in ((3,12),(3,13)) else 1)" >nul 2>&1 && set "PY=python"
if not defined PY (
  echo [ERROR] Python 3.12 or 3.13 was not found. Install Python 3.13 from https://www.python.org/downloads/
  echo         and tick "Add python.exe to PATH", then run this script again.
  goto :fail
)
echo [1/5] Python: %PY%

rem ---- 2. Virtual environment
if not exist ".venv\Scripts\python.exe" (
  echo [2/5] Creating virtual environment .venv
  %PY% -m venv .venv || goto :fail
) else (
  echo [2/5] Virtual environment .venv already exists
)

rem ---- 3. Dependencies (pinned, tested versions)
echo [3/5] Installing dependencies
".venv\Scripts\python.exe" -m pip install --disable-pip-version-check -q -r requirements-dev.txt || (
  echo [ERROR] Package installation failed. Check the internet connection and run setup again.
  goto :fail
)

rem ---- 4. Local configuration and dashboard build
if not exist ".env" copy /y ".env.example" ".env" >nul && echo [4/5] Created .env from .env.example (add API keys there only if you want Live API Evaluation)
if not exist ".env" goto :fail
set "NEEDBUILD="
if not exist "frontend\dist\index.html" set "NEEDBUILD=1"
if /i "%~1"=="--build-frontend" set "NEEDBUILD=1"
if defined NEEDBUILD (
  where npm >nul 2>&1 || ( echo [ERROR] The dashboard build is missing and Node.js is not installed. & goto :fail )
  echo [4/5] Building the dashboard with Node.js
  pushd frontend
  call npm install --no-audit --no-fund || ( popd & goto :fail )
  call npm run build || ( popd & goto :fail )
  popd
) else (
  echo [4/5] Dashboard: using the included build in frontend\dist
)

rem ---- 5. Database: initialise, load demonstration data, precompute, verify
echo [5/5] Preparing the SQLite database and verifying every component
pushd backend
"..\.venv\Scripts\python.exe" -m app.cli setup
set "RC=%ERRORLEVEL%"
popd
if not "%RC%"=="0" goto :fail

echo.
echo Setup complete. Start the dashboard with scripts\start_all.bat
if not defined NOPAUSE pause
exit /b 0

:fail
echo.
echo Setup did not finish. Read the message above.
if not defined NOPAUSE pause
exit /b 1
