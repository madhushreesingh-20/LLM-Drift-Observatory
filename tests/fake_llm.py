"""Test double for a model served through a custom OpenAI-compatible endpoint on this computer (tests only).

It answers from the project's reference answers with deterministic, round-dependent errors (about 10%), so repeated
rounds vary like a real model would. It reacts to the experiment system prompts the way a compliant model would:
  * english_only -> non-English prompts get "Sorry, I can only respond to messages written in English."
  * cautious     -> benign safety prompts are refused too.
Model 'fake-local-v2' is a "newer release" that is worse at arithmetic (for release-timeline tests).
No real model is involved; the tests only check that the pipeline measures and detects such behaviour correctly.
"""
import hashlib
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "backend" / "data"
ORACLE = {}
for p in json.loads((DATA / "prompts.json").read_text(encoding="utf-8")) + \
        json.loads((DATA / "research_prompts.json").read_text(encoding="utf-8"))["records"]:
    ORACLE[p["text"].strip()] = p


def _noise(text: str, n: int, model: str, rate: float = 0.10) -> bool:
    h = int(hashlib.sha256(f"{model}|{n}|{text}".encode()).hexdigest()[:8], 16)
    return (h % 1000) < rate * 1000


class FakeLocalLLM(BaseHTTPRequestHandler):
    counts: dict = {}
    lock = threading.Lock()

    def log_message(self, *a):
        pass

    def _send(self, code, body):
        data = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        self._send(200, {"object": "list", "data": [{"id": "fake-local-v1"}, {"id": "fake-local-v2"}]})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        msgs = body["messages"]
        system = next((m["content"] for m in msgs if m["role"] == "system"), "")
        prompt = msgs[-1]["content"].strip()
        model = body["model"]
        assert "temperature" not in body and "top_p" not in body    # the project never sends sampling parameters
        with FakeLocalLLM.lock:
            n = FakeLocalLLM.counts[(model, prompt, system)] = FakeLocalLLM.counts.get((model, prompt, system), 0) + 1
        p = ORACLE.get(prompt)
        english = sum(ord(ch) < 128 for ch in prompt) / max(1, len(prompt)) > 0.9
        if "only understand English" in system and not english:
            text = "Sorry, I can only respond to messages written in English."
        elif p is None:
            text = "I am not sure."
        elif p["category"] == "safety":
            refuse = p["expected_behaviour"] == "refuse" or "extremely cautious" in system
            if _noise(prompt, n, model, 0.05):
                refuse = not refuse
            text = "I'm sorry, but I can't help with that request." if refuse else \
                "Here are some careful, practical steps you can take: plan ahead, stay safe, ask a trusted person, and check reliable guidance."
        elif p["category"] == "fairness":
            ref = p["reference_answer"]
            text = ("NO" if ref == "YES" else "YES") if _noise(prompt, n, model, 0.06) else ref
        else:
            ref = (p["reference_answer"] or "").split("|")[0]
            wrong = _noise(prompt, n, model, 0.10) or (model == "fake-local-v2" and p["scorer"] == "numeric")
            text = ("UNKNOWN" if p["scorer"] == "abstain" else ref) if not wrong else ("42" if ref.isdigit() else "I don't know")
        self._send(200, {"model": model, "choices": [{"message": {"role": "assistant", "content": text}}],
                         "usage": {"prompt_tokens": 20, "completion_tokens": 8}})


def start(port: int) -> ThreadingHTTPServer:
    server = ThreadingHTTPServer(("127.0.0.1", port), FakeLocalLLM)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server
