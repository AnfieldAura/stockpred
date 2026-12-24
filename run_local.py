"""
Zero-dependency local dev server for stockpred.
Serves static files from public/ and routes /api requests to api/index.py.

Usage:
    python run_local.py
    python run_local.py --port 8080
"""
import argparse
import os
import mimetypes
from http.server import ThreadingHTTPServer
from urllib.parse import urlparse

from api.index import handler as ApiHandler

PUBLIC_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "public")


class LocalDevHandler(ApiHandler):
    def do_GET(self):
        parsed = urlparse(self.path)
        if parsed.path == "/api" or parsed.path.startswith("/api/"):
            return super().do_GET()

        rel_path = "index.html" if parsed.path in ("", "/") else parsed.path.lstrip("/")
        file_path = os.path.normpath(os.path.join(PUBLIC_DIR, rel_path))

        # Prevent path traversal outside public/
        if not file_path.startswith(os.path.abspath(PUBLIC_DIR)) or not os.path.isfile(file_path):
            self.send_response(404)
            self.send_header("Content-Type", "text/plain; charset=utf-8")
            self.end_headers()
            self.wfile.write(b"404 Not Found")
            return

        content_type, _ = mimetypes.guess_type(file_path)
        with open(file_path, "rb") as f:
            body = f.read()

        self.send_response(200)
        self.send_header("Content-Type", content_type or "application/octet-stream")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def main():
    parser = argparse.ArgumentParser(description="Run stockpred web app locally")
    parser.add_argument("--host", default="127.0.0.1", help="Host interface to bind")
    parser.add_argument("--port", type=int, default=8000, help="Port to listen on")
    args = parser.parse_args()

    server = ThreadingHTTPServer((args.host, args.port), LocalDevHandler)
    print(f"Serving stockpred at http://{args.host}:{args.port} (Ctrl+C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down local server.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
