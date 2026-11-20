"""Run the demo locally, with the same files Vercel serves:

    python demo/dev_server.py                       # http://localhost:8300
    GEMINI_API_KEY=... python demo/dev_server.py    # also enables the Gemini model

Serves index.html and routes /api/classify to the same handler the deployed function uses.
"""
from __future__ import annotations

import os
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "core"))

from classify import handler as Api  # noqa: E402


class Dev(BaseHTTPRequestHandler):
    _send = Api._send
    do_POST = Api.do_POST  # noqa: N815

    def do_GET(self):  # noqa: N802
        if self.path.startswith("/api/classify"):
            return Api.do_GET(self)
        page = (HERE / "index.html").read_bytes()
        self.send_response(200)
        self.send_header("content-type", "text/html; charset=utf-8")
        self.send_header("content-length", str(len(page)))
        self.end_headers()
        self.wfile.write(page)


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "8300"))
    print(f"demo on http://localhost:{port}  (Gemini {'on' if os.environ.get('GEMINI_API_KEY') else 'off: set GEMINI_API_KEY'})")
    ThreadingHTTPServer(("127.0.0.1", port), Dev).serve_forever()
