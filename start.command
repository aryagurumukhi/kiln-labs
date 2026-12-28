#!/bin/zsh
# Double-click to open Kiln Labs in your browser. Close the window to stop it.
cd "$(dirname "$0")" || exit 1
if [ ! -x .venv/bin/streamlit ]; then
  echo "Setup is missing. Follow Quick start in README.md first."
  read -k 1 "?Press any key to close."
  exit 1
fi
if curl -s -o /dev/null http://localhost:8501/_stcore/health; then
  echo "Kiln Labs is already running."
  open http://localhost:8501
  exit 0
fi
echo "Starting Kiln Labs. Your browser will open in a moment."
exec caffeinate -i .venv/bin/streamlit run app.py --server.port 8501 --server.address localhost --browser.gatherUsageStats false
