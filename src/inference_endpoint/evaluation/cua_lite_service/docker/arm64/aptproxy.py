#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Build-time apt front for snapshot.ubuntu.com, which is slow and returns 503s under a full image build.

Serves ``GET http://<bind>:<port>/ubuntu/<snapshot>/<path>``:

* ``dists/...`` from ``https://snapshot.ubuntu.com/ubuntu/<snapshot>/<path>`` (retried);
* ``pool/...`` from ``http://ports.ubuntu.com/ubuntu-ports/<path>`` when it is there
  (a pool path names one .deb's bytes), otherwise from the snapshot (retried).

Everything is cached on disk. apt still verifies the snapshot's signed InRelease
and every index's and .deb's SHA256, so the packages are exactly the snapshot's;
only where the bytes come from changes.

usage: aptproxy.py BIND PORT CACHE_DIR
"""

import os
import sys
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

SNAPSHOT = "https://snapshot.ubuntu.com"
PORTS = "http://ports.ubuntu.com/ubuntu-ports/"
stats = {"ports": 0, "snapshot": 0, "cache": 0, "miss": 0, "retry": 0}


def fetch(url: str, tries: int) -> tuple[int, bytes]:
    last: Exception | None = None
    for i in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "apt-build-proxy"})
            with urllib.request.urlopen(req, timeout=120) as r:
                return r.status, r.read()
        except urllib.error.HTTPError as e:
            if e.code in (404, 410):
                return e.code, b""
            last = e
        except Exception as e:  # timeouts and resets: retry
            last = e
        stats["retry"] += 1
        time.sleep(min(30, 2 + 3 * i))
    raise RuntimeError(f"{url}: {last}")


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    cache_dir = ""

    def log_message(self, format, *args):  # noqa: A002 (the base class's name)
        message = format % args  # noqa: UP031 (the base class's printf-style format)
        sys.stderr.write(f"{time.strftime('%H:%M:%S')} {message}\n")

    def _send(self, code: int, body: bytes) -> None:
        self.send_response(code)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        if self.command == "GET":
            self.wfile.write(body)

    def do_HEAD(self):
        self.do_GET()

    def do_GET(self):
        path = self.path
        if path.startswith("http://"):
            path = "/" + path.split("/", 3)[3]
        parts = path.lstrip("/").split("/", 2)  # ubuntu, <snapshot>, <path>
        if len(parts) < 3 or parts[0] != "ubuntu" or ".." in path:
            return self._send(404, b"")
        snap, rest = parts[1], parts[2]
        cached = os.path.join(self.cache_dir, snap, rest)
        if os.path.isfile(cached):
            stats["cache"] += 1
            with open(cached, "rb") as f:
                return self._send(200, f.read())
        try:
            body = None
            if rest.startswith("pool/"):
                code, data = fetch(PORTS + rest, 3)
                if code == 200:
                    body = data
                    stats["ports"] += 1
            if body is None:
                code, data = fetch(f"{SNAPSHOT}/ubuntu/{snap}/{rest}", 12)
                if code != 200:
                    stats["miss"] += 1
                    return self._send(code, b"")
                body = data
                stats["snapshot"] += 1
        except (
            Exception
        ) as e:  # upstream gave up after retries: apt sees a 502 and fails the step
            self.log_message("FAIL %s", e)
            return self._send(502, b"")
        os.makedirs(os.path.dirname(cached), exist_ok=True)
        tmp = f"{cached}.{threading.get_ident()}.tmp"
        with open(tmp, "wb") as f:
            f.write(body)
        os.replace(tmp, cached)
        self._send(200, body)


def report() -> None:
    while True:
        time.sleep(60)
        sys.stderr.write(f"STATS {stats}\n")
        sys.stderr.flush()


if __name__ == "__main__":
    bind, port, Handler.cache_dir = sys.argv[1], int(sys.argv[2]), sys.argv[3]
    os.makedirs(Handler.cache_dir, exist_ok=True)
    threading.Thread(target=report, daemon=True).start()
    ThreadingHTTPServer((bind, port), Handler).serve_forever()
