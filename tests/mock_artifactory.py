"""A small stand-in for Artifactory's PyPI remote repository, for tests and demos.

Run it directly to try artiwarm without touching a real instance:

    python tests/mock_artifactory.py --port 8081 [--no-sync] [--head-caches] [--html]

It proxies the index from pypi.org and pretends to cache files (bodies are zeros).
"""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import unquote, urlsplit

REPO = "pypi-remote"


class Mock:
    def __init__(self, upstream=None, *, sync=True, head_caches=False, json_index=True,
                 serve_metadata=True, live=False, blocked=(), sync_full=False, sync_cut=False):
        self.upstream = upstream or {}  # project -> list of PEP 691 file dicts, plus "requires"
        self.sync, self.head_caches, self.json_index = sync, head_caches, json_index
        self.serve_metadata, self.live, self.blocked = serve_metadata, live, set(blocked)
        self.sync_full = sync_full  # the sync API ignores content= and returns the file
        self.sync_cut = sync_cut  # a proxy in front answers 504 although Artifactory finishes the download
        self.cached: dict[str, dict] = {}
        self.requests: list[tuple[str, str]] = []
        self.sent = 0
        self._lock = threading.Lock()
        self._files: dict[str, dict] = {}
        mock = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *a):
                pass

            def do_GET(self):
                mock.handle(self, "GET")

            def do_HEAD(self):
                mock.handle(self, "HEAD")

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}/artifactory"

    def start(self, port=None):
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        return self

    def stop(self):
        self.server.shutdown()
        self.server.server_close()

    # -- helpers --------------------------------------------------------------
    def _project(self, name):
        if name not in self.upstream and self.live:
            import requests

            r = requests.get(f"https://pypi.org/simple/{name}/",
                             headers={"Accept": "application/vnd.pypi.simple.v1+json"}, timeout=60)
            if r.status_code == 200:
                self.upstream[name] = r.json()["files"]
        files = self.upstream.get(name)
        for f in files or ():
            f.setdefault("key", f["url"].split("/packages/", 1)[1])
            self._files[f["key"]] = f
        return files

    def _reply(self, h, status, body=b"", ctype="application/json", length=None, send_body=True):
        h.send_response(status)
        h.send_header("Content-Type", ctype)
        h.send_header("Content-Length", str(len(body) if length is None else length))
        h.end_headers()
        if send_body:
            if length is None:
                h.wfile.write(body)
            else:
                chunk = bytes(65536)
                left = length
                while left > 0:
                    h.wfile.write(chunk[:left])
                    left -= len(chunk)
            with self._lock:
                self.sent += len(body) if length is None else length

    def _cache(self, key):
        f = self._files[key]
        with self._lock:
            self.cached[key] = f

    def handle(self, h, method):
        parts = urlsplit(h.path)
        path = unquote(parts.path)
        with self._lock:
            self.requests.append((method, h.path))
        pre = "/artifactory/"
        if path.startswith(f"{pre}api/pypi/{REPO}/simple/"):
            name = path.rstrip("/").rsplit("/", 1)[-1]
            files = self._project(name)
            if files is None:
                return self._reply(h, 404)
            if self.json_index and "json" in h.headers.get("Accept", ""):
                out = [{**f, "url": f"../../packages/packages/{f['key']}",
                        "core-metadata": self.serve_metadata and bool(f.get("core-metadata", "requires" in f))}
                       for f in files]
                for f in out:
                    f.pop("requires", None), f.pop("key")
                body = json.dumps({"meta": {"api-version": "1.1"}, "name": name, "files": out}).encode()
                return self._reply(h, 200, body, "application/vnd.pypi.simple.v1+json")
            rows = "".join(
                f'<a href="../../packages/packages/{f["key"]}#sha256={f["hashes"]["sha256"]}"'
                + (f' data-requires-python="{f["requires-python"].replace(">", "&gt;")}"' if f.get("requires-python") else "")
                + (" data-yanked" if f.get("yanked") else "") + f'>{f["filename"]}</a>\n' for f in files)
            return self._reply(h, 200, f"<html><body>{rows}</body></html>".encode(), "text/html")
        if path.startswith(f"{pre}api/pypi/{REPO}/packages/packages/"):
            key = path.split("/packages/packages/", 1)[1]
            if key.endswith(".metadata") and key[:-9] in self._files:
                f = self._files[key[:-9]]
                if not self.serve_metadata or "requires" not in f:
                    return self._reply(h, 404)
                body = "Metadata-Version: 2.1\n" + "".join(f"Requires-Dist: {r}\n" for r in f["requires"])
                return self._reply(h, 200, body.encode(), "text/plain")
            if key not in self._files:
                return self._reply(h, 404)
            if self._files[key]["filename"] in self.blocked:
                return self._reply(h, 403)
            if method == "GET" or self.head_caches:
                self._cache(key)
            return self._reply(h, 200, ctype="application/octet-stream",
                               length=self._files[key].get("size", 1000), send_body=method == "GET")
        if path.startswith(f"{pre}api/download/{REPO}/"):
            rest = path.split(f"/api/download/{REPO}/", 1)[1]
            key = rest.removeprefix("packages/")
            if not self.sync or not rest.startswith("packages/") or key not in self._files:
                return self._reply(h, 404)
            if self._files[key]["filename"] in self.blocked:
                return self._reply(h, 403)
            self._cache(key)
            if self.sync_cut:
                return self._reply(h, 504)
            if self.sync_full:
                return self._reply(h, 200, length=self._files[key].get("size", 1000))
            if "content=none" in parts.query:
                return self._reply(h, 200)
            if "content=progress" in parts.query:
                size = self._files[key].get("size", 1000)
                mark = int(dict(q.split("=") for q in parts.query.split("&")).get("mark", 1024))
                return self._reply(h, 200, b"." * (size // mark) + f"\nCompleted: {size}/{size} bytes\n".encode(), "text/plain")
            return self._reply(h, 200, length=self._files[key].get("size", 1000))
        if path.startswith(f"{pre}api/storage/{REPO}-cache/"):
            rest = path.split(f"/api/storage/{REPO}-cache/", 1)[1]
            key = rest.removeprefix("packages/")
            if rest.startswith("packages/") and key in self.cached:
                f = self.cached[key]
                body = json.dumps({"size": str(f.get("size", 1000)), "checksums": {"sha256": f["hashes"]["sha256"]}})
                return self._reply(h, 200, body.encode())
            return self._reply(h, 404)
        return self._reply(h, 404)


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8081)
    ap.add_argument("--no-sync", action="store_true")
    ap.add_argument("--head-caches", action="store_true")
    ap.add_argument("--html", action="store_true")
    a = ap.parse_args()
    m = Mock(sync=not a.no_sync, head_caches=a.head_caches, json_index=not a.html, live=True, serve_metadata=False)
    m.server.server_close()
    m.server = ThreadingHTTPServer(("127.0.0.1", a.port), m.server.RequestHandlerClass)
    print(f"mock Artifactory at http://127.0.0.1:{a.port}/artifactory (repo {REPO})")
    m.server.serve_forever()
