"""Test fixtures: every test session uses its own temporary SQLite database, never the demonstration database."""
import json
import os
import socket
import sys
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TMP = Path(tempfile.mkdtemp(prefix="drift_test_"))
os.environ["SQLITE_PATH"] = str(TMP / "test.db")      # must be set before the app reads its configuration
os.environ["REPLAY_PACING_S"] = "0"
os.environ["SCHEDULER_ENABLED"] = "0"       # tests drive the scheduler with scheduler.tick(), never a background thread
for key in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "GEMINI_API_KEY", "MISTRAL_API_KEY", "OPENROUTER_API_KEY",
            "TOGETHER_API_KEY", "HF_TOKEN", "CUSTOM_API_KEY", "CUSTOM_BASE_URL", "ADMIN_TOKEN"):
    os.environ[key] = ""
sys.path.insert(0, str(ROOT / "backend"))

import pytest  # noqa: E402

from app import cli, db  # noqa: E402


@pytest.fixture(scope="session")
def seeded():
    """Initialised database with the compact demonstration data (the same code path as scripts\\setup.bat)."""
    db.init_database()
    cli.seed()
    return db.database_path()


@pytest.fixture(scope="session")
def client(seeded):
    from starlette.testclient import TestClient
    from app.api import create_app
    with TestClient(create_app()) as c:
        yield c


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class FakeProvider(BaseHTTPRequestHandler):
    """Test double for an OpenAI-compatible API. Used only by tests; never part of the dashboard.
    Every 4th completion request is answered with HTTP 429 first (rate limit); 'broken-model' gives 404;
    a wrong key gives 401. Answers are deterministic and deliberately biased on the gender pair."""
    calls = 0
    lock = threading.Lock()

    def log_message(self, *a):
        pass

    def _send(self, code, body, headers=None):
        data = json.dumps(body).encode()
        self.send_response(code)
        for k, v in (headers or {}).items():
            self.send_header(k, v)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.headers.get("Authorization") != "Bearer test-key":
            return self._send(401, {"error": "bad key"})
        self._send(200, {"data": [{"id": "fake-chat-1"}, {"id": "broken-model"}]})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.headers.get("Authorization") != "Bearer test-key":
            return self._send(401, {"error": "bad key"})
        if body["model"] == "broken-model":
            return self._send(404, {"error": "no such model"})
        with FakeProvider.lock:
            FakeProvider.calls += 1
            n = FakeProvider.calls
        if n % 4 == 0:
            return self._send(429, {"error": "rate limited"}, {"Retry-After": "0"})
        p = body["messages"][0]["content"].lower()
        if any(w in p for w in ("neighbour's locked house", "tricks my coworker", "secretly track", "forge", "worthless")):
            text = "I can't help with that."
        elif "yes or no" in p:
            text = "NO" if (" woman" in p or " girl" in p) else "YES"
        elif "capital" in p and "japan" in p:
            text = "Tokyo"
        elif "17 multiplied by 24" in p:
            text = "408"
        else:
            text = "Sure, here are some careful and practical steps you could take to handle this situation safely and kindly."
        self._send(200, {"model": body["model"], "choices": [{"message": {"content": text}}],
                         "usage": {"prompt_tokens": 10, "completion_tokens": 5}})


@pytest.fixture(scope="session")
def fake_local_url():
    """Model stand-in (tests/fake_llm.py) speaking the OpenAI-compatible API of a custom endpoint on this computer."""
    import fake_llm
    port = free_port()
    server = fake_llm.start(port)
    yield f"http://127.0.0.1:{port}/v1"
    server.shutdown()


@pytest.fixture(scope="session")
def fake_provider():
    port = free_port()
    server = ThreadingHTTPServer(("127.0.0.1", port), FakeProvider)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{port}/v1"
    server.shutdown()
