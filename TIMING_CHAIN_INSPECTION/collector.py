"""Small HTTPS record collector for a connected prototype (run off the factory edge)."""

from __future__ import annotations

import argparse
import json
import os
import sqlite3
import ssl
from contextlib import closing
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path


def make_handler(database: Path, token: str):
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            if self.path != "/events":
                self.send_error(404)
                return
            if self.headers.get("Authorization") != f"Bearer {token}":
                self.send_error(401)
                return
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if not 0 < size <= 1_000_000:
                    raise ValueError("Invalid payload length")
                payload = json.loads(self.rfile.read(size))
                event_id = self.headers.get("Idempotency-Key")
                if (not isinstance(event_id, str) or not event_id.strip()
                        or len(event_id) > 128 or not isinstance(payload, dict)
                        or payload.get("event_id") != event_id):
                    raise ValueError("Event ID mismatch")
                if payload.get("decision") not in ("GOOD", "NOT_GOOD"):
                    raise ValueError("Invalid decision")
            except (ValueError, UnicodeDecodeError, json.JSONDecodeError):
                self.send_error(400)
                return
            with closing(sqlite3.connect(database)) as connection:
                with connection:
                    connection.execute("INSERT OR IGNORE INTO events VALUES (?, ?)",
                                       (event_id, json.dumps(payload)))
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"ok")

    return Handler


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8443)
    parser.add_argument("--database", type=Path, required=True)
    parser.add_argument("--certificate", type=Path, required=True)
    parser.add_argument("--private-key", type=Path, required=True)
    args = parser.parse_args()
    token = os.environ.get("TIMING_CHAIN_API_TOKEN")
    if not token:
        parser.error("Set TIMING_CHAIN_API_TOKEN")
    args.database.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(args.database)) as connection:
        with connection:
            connection.execute("CREATE TABLE IF NOT EXISTS events (event_id TEXT PRIMARY KEY, payload TEXT NOT NULL)")
    server = ThreadingHTTPServer((args.host, args.port), make_handler(args.database, token))
    tls = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    tls.load_cert_chain(args.certificate, args.private_key)
    server.socket = tls.wrap_socket(server.socket, server_side=True)
    print(f"Listening on https://{args.host}:{args.port}/events")
    server.serve_forever()


if __name__ == "__main__":
    main()
