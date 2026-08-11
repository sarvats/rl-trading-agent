#!/usr/bin/env bash
# Launch the trading-agent dashboard. Creates the venv and installs deps on first
# run, then opens the app in your browser.
#
#   ./run.sh              -> http://localhost:8501
#   ./run.sh --port 8600  -> any extra args are passed through to streamlit
set -euo pipefail
cd "$(dirname "$0")"

PY=venv/bin/python

if [ ! -x "$PY" ]; then
    echo "Creating virtualenv…"
    python3 -m venv venv
fi

# Only reinstall when requirements.txt is newer than the last successful install.
STAMP=venv/.deps-installed
if [ ! -f "$STAMP" ] || [ requirements.txt -nt "$STAMP" ]; then
    echo "Installing dependencies…"
    "$PY" -m pip install --quiet --upgrade pip
    "$PY" -m pip install --quiet -r requirements.txt
    touch "$STAMP"
fi

if [ $# -eq 0 ]; then
    echo "Starting dashboard on http://localhost:8501 (Ctrl+C to stop)"
else
    echo "Starting dashboard (Ctrl+C to stop)"
fi
exec venv/bin/streamlit run app.py "$@"
