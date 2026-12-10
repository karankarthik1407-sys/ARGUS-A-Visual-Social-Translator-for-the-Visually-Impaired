#!/usr/bin/env sh
# Serves ARGUS locally on http://localhost:8765 (macOS / Linux).
cd "$(dirname "$0")" || exit 1
PORT=8765
URL="http://localhost:$PORT/index.html"

if command -v python3 >/dev/null 2>&1; then PY=python3
elif command -v python >/dev/null 2>&1; then PY=python
else echo "Python was not found. Serve this folder with any static web server."; exit 1
fi

( sleep 1
  if command -v open >/dev/null 2>&1; then open "$URL"
  elif command -v xdg-open >/dev/null 2>&1; then xdg-open "$URL"
  else echo "Open $URL in your browser."
  fi ) &

exec "$PY" -m http.server "$PORT"
