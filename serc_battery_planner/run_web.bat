@echo off
rem One-command launcher for Windows:  run_web.bat [port]
rem Creates a private virtual environment in .venv, installs the 3 packages the website needs, runs the tests,
rem and starts the server at http://localhost:PORT (default 8000).
cd /d "%~dp0"
set PORT=%1
if "%PORT%"=="" set PORT=8000
where python >nul 2>nul
if errorlevel 1 goto nopython
if not exist .venv python -m venv .venv
call .venv\Scripts\activate.bat
python -m pip install --quiet --upgrade pip
python -m pip install --quiet -r requirements-web.txt
echo Running quick self-test ...
python tests\test_core.py
echo Starting website on http://localhost:%PORT%  - press Ctrl+C to stop
python web\server.py --port %PORT%
goto :eof
:nopython
echo python not found - install Python 3.9 or newer from python.org and tick "Add python.exe to PATH"
exit /b 1
