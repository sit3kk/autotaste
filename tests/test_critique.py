import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from autotaste import Engine
from autotaste.evaluators.critique import parse
from conftest import fixture


def test_parse():
    text = "Intro.\n- [00:05] kick is late\n1. 0:09 - harsh vocal\n[03:00] nothing there"
    assert parse(text, 14) == ([(5.0, "kick is late"), (9.0, "harsh vocal")], 1)


@pytest.fixture
def server():
    seen = []

    class H(BaseHTTPRequestHandler):
        def do_POST(self):
            seen.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            body = json.dumps(
                {"model": "m", "choices": [{"message": {"content": "[00:03] bass too loud"}}]}
            ).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *a):
            pass

    s = HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=s.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{s.server_address[1]}/v1", seen
    s.shutdown()


def test_claims_become_experimental_findings(server):
    url, seen = server
    r = Engine(["critique"], params={"critique": {"url": url}}).analyze(fixture("rock").audio)
    (f,) = r.findings
    assert (f.start, f.kind.value, f.message) == (3, "experimental", "unverified: bass too loud")
    assert seen[0]["messages"][0]["content"][0]["type"] == "input_audio"


def test_audio_is_not_sent_to_remote_hosts():
    e = Engine(["critique"], params={"critique": {"url": "http://example.com/v1"}})
    assert "not local" in e.analyze(fixture("rock").audio).results[0].message
