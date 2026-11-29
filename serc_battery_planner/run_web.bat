@echo off
rem One-command launcher for Windows: double-click this file, or run  run_web.bat [port]
rem Creates a private Python environment in .venv, installs numpy / pandas / scipy, runs the tests,
rem and starts the website at http://localhost:PORT (default 8000). The window stays open so you can read any error.
cd /d "%~dp0"
set PORT=%1
if "%PORT%"=="" set PORT=8000
where python >nul 2>nul
if errorlevel 1 goto nopython
if exist .venv\Scripts\python.exe goto haveenv
echo [1/4] Creating a private Python environment in .venv ...
python -m venv .venv
if errorlevel 1 goto failed
:haveenv
echo [2/4] Installing numpy, pandas and scipy. The first time this takes a few minutes; progress is shown below.
.venv\Scripts\python.exe -m pip install --disable-pip-version-check -r requirements-web.txt
if errorlevel 1 goto failed
echo [3/4] Running the self-test, about 30 seconds ...
.venv\Scripts\python.exe tests\test_core.py
if errorlevel 1 goto failed
echo.
echo [4/4] Starting the website. Open  http://localhost:%PORT%  in your browser.
echo       Keep this window open while you use it. Press Ctrl+C here to stop.
echo.
.venv\Scripts\python.exe web\server.py --port %PORT%
goto end
:nopython
echo Python was not found. Install Python 3.9 or newer from python.org and tick "Add python.exe to PATH",
echo or open "Anaconda Prompt" from the Start menu and run this file from there.
goto end
:failed
echo.
echo Something went wrong in the step above. Copy the text in this window and send it over.
:end
echo.
pause
