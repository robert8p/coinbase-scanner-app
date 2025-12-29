#!/usr/bin/env bash
set -euo pipefail

# Render sets PORT. Streamlit must bind to 0.0.0.0 to be reachable.
PORT_TO_USE="${PORT:-8501}"

exec streamlit run app.py --server.address 0.0.0.0 --server.port "${PORT_TO_USE}"
