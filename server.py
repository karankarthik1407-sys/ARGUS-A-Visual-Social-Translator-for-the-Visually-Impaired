"""
ARGUS local launcher (Python).

Serves the ARGUS folder over HTTP on localhost and opens it in the default
browser. This does the same job as RUN_ARGUS.bat, but works on Windows,
macOS and Linux.

Python is used ONLY as a local web server. All gesture recognition runs in
the browser (MediaPipe + js/argus.js). Browsers allow camera access on
http://localhost, which is why the files are served instead of opened directly.

Usage:
    python server.py            # serves on port 8765
    python server.py 9000       # serves on a different port
"""

import http.server
import os
import socketserver
import sys
import threading
import webbrowser

DEFAULT_PORT = 8765


class QuietHandler(http.server.SimpleHTTPRequestHandler):
    """Serves files from the ARGUS folder with correct types for JS modules."""

    extensions_map = {
        **http.server.SimpleHTTPRequestHandler.extensions_map,
        ".js": "text/javascript",
        ".mjs": "text/javascript",
        ".css": "text/css",
        ".html": "text/html",
    }

    def log_message(self, fmt, *args):
        # Keep the console readable: only show errors.
        if args and str(args[1]).startswith(("4", "5")):
            super().log_message(fmt, *args)


def main():
    port = int(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_PORT
    folder = os.path.dirname(os.path.abspath(__file__))
    os.chdir(folder)

    url = f"http://localhost:{port}/index.html"
    print("=" * 42)
    print("               ARGUS")
    print("      VISUAL SOCIAL TRANSLATOR")
    print("=" * 42)
    print(f"Serving {folder}")
    print(f"Open {url}  (Ctrl+C to stop)\n")

    socketserver.TCPServer.allow_reuse_address = True
    with socketserver.TCPServer(("127.0.0.1", port), QuietHandler) as httpd:
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            print("\nARGUS server stopped.")


if __name__ == "__main__":
    main()
