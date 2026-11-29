#!/usr/bin/env bash
# One-command launcher (Mac/Linux):  bash run_web.sh [port]
# Creates a private virtual environment in .venv (your system Python is not modified), installs the 3 packages the
# website needs, runs the tests, and starts the server at http://localhost:<port> (default 8000).
set -e
cd "$(dirname "$0")"
PORT="${1:-8000}"
if ! command -v python3 >/dev/null 2>&1; then echo "python3 not found - install Python 3.9+ from python.org"; exit 1; fi
if [ ! -d .venv ]; then
  echo "Creating virtual environment (.venv) ..."
  python3 -m venv .venv
fi
source .venv/bin/activate
python -m pip install --quiet --upgrade pip
python -m pip install --quiet -r requirements-web.txt
echo "Running quick self-test ..."
python tests/test_core.py | tail -3
echo "Starting website on http://localhost:${PORT}  (Ctrl+C to stop)"
python web/server.py --port "${PORT}"
