"""Local web server for blind listening tests. Standard library only."""

from __future__ import annotations

import json
import re
import secrets
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.resources import files
from pathlib import Path

from pydantic import ValidationError

from .session import Rating, Study, now, order_for, prepare

MAX_BODY = 64 * 1024


class App:
    def __init__(self, study: Study, root: Path, out: Path, work: Path) -> None:
        self.study, self.out = study, out
        self.clips = prepare(study, root, work)
        self.by_name = {p.name: p for p in self.clips.values()}
        self.sessions: dict[str, list] = {}
        self.lock = threading.Lock()
        out.parent.mkdir(parents=True, exist_ok=True)

    def start(self) -> dict:
        rater = secrets.token_hex(8)
        self.sessions[rater] = order_for(self.study, rater)
        trials = []
        for p, a_first in self.sessions[rater]:
            sides = "ab" if a_first else "ba"
            # No pair ids here: they can describe the material.
            trials.append({"clips": [f"/clip/{self.clips[f'{p.id}/{s}'].name}" for s in sides]})
        return {
            "rater": rater,
            "name": self.study.name,
            "scales": self.study.scales,
            "trials": trials,
        }

    def rate(self, body: dict) -> None:
        trial = int(body["trial"])
        if trial < 0:
            raise ValueError("invalid trial")
        pair, a_first = self.sessions[body["rater"]][trial]
        choice = body["preference"]
        if choice not in ("1", "2", "tie"):
            raise ValueError("invalid preference")
        scores, problems = body.get("scores", [{}, {}]), body.get("problems", [[], []])
        for s in scores:
            if any(k not in self.study.scales or v not in (1, 2, 3, 4, 5) for k, v in s.items()):
                raise ValueError("invalid scores")
        problems = [[round(float(t), 2) for t in side] for side in problems]
        if any(not 0 <= t < 1e6 for side in problems for t in side):
            raise ValueError("invalid problem time")
        a, b = (0, 1) if a_first else (1, 0)
        row = Rating(
            study=self.study.name,
            rater=body["rater"],
            pair=pair.id,
            a_shown_first=a_first,
            preference="tie" if choice == "tie" else "a" if (choice == "1") == a_first else "b",
            scores_a=scores[a],
            scores_b=scores[b],
            problems_a=problems[a],
            problems_b=problems[b],
            created=now(),
        )
        with self.lock, self.out.open("a", encoding="utf-8") as f:
            f.write(row.model_dump_json() + "\n")


LOOPBACK = ("127.0.0.1", "localhost", "[::1]", "::1")


def handler(app: App, local: bool = True):
    page = (files("autotaste") / "templates" / "listen.html").read_bytes()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def _send(self, code, body=b"", kind="application/json", extra=()):
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            for k, v in extra:
                self.send_header(k, v)
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(body)

        def _foreign(self) -> bool:
            """A web page can point its own domain at this machine; its Host header shows it."""
            name = re.sub(r":\d+$", "", self.headers.get("Host", "").lower())
            return local and name not in LOOPBACK

        def do_GET(self):
            if self._foreign():
                return self._send(403)
            if self.path == "/":
                return self._send(200, page, "text/html; charset=utf-8")
            if self.path.startswith("/clip/"):
                path = app.by_name.get(self.path[6:])
                if path:
                    return self._clip(path)
            self._send(404)

        def _clip(self, path):
            data = path.read_bytes()
            m = re.fullmatch(r"bytes=(\d+)-(\d*)", self.headers.get("Range", ""))
            if not m:
                return self._send(200, data, "audio/wav", [("Accept-Ranges", "bytes")])
            a, b = int(m[1]), min(int(m[2] or len(data) - 1), len(data) - 1)
            if a > b:
                return self._send(416, extra=[("Content-Range", f"bytes */{len(data)}")])
            self._send(
                206,
                data[a : b + 1],
                "audio/wav",
                [("Accept-Ranges", "bytes"), ("Content-Range", f"bytes {a}-{b}/{len(data)}")],
            )

        def do_POST(self):
            # A JSON content type cannot be sent cross-origin without a preflight.
            if self._foreign():
                return self._send(403)
            length = self.headers.get("Content-Length") or "0"
            length = int(length) if re.fullmatch(r"[0-9]{1,12}", length) else MAX_BODY + 1
            if self.headers.get("Content-Type") != "application/json" or length > MAX_BODY:
                return self._send(400)
            try:
                body = json.loads(self.rfile.read(length) or b"{}")
                if self.path == "/api/start":
                    return self._send(200, json.dumps(app.start()).encode())
                if self.path == "/api/rate":
                    app.rate(body)
                    return self._send(200, b"{}")
            except (KeyError, IndexError, TypeError, ValueError, AttributeError, ValidationError):
                return self._send(400)
            self._send(404)

    return Handler


def serve(
    study: Study, root: Path, out: Path, host: str = "127.0.0.1", port: int = 8000, ready=None
) -> None:
    with tempfile.TemporaryDirectory() as work:
        app = App(study, root, out, Path(work))
        with ThreadingHTTPServer((host, port), handler(app, host in LOOPBACK)) as server:
            if ready:
                ready(server)
            try:
                server.serve_forever()
            except KeyboardInterrupt:
                pass
