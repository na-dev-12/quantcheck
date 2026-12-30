"""Tests for pluggable OpenAI-compatible HTTP backend (llama-server / vLLM / SGLang / Ollama)."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from quantcheck.backends import OpenAICompatBackend
from quantcheck.chat import audit_chat_openai_api
from quantcheck.order import audit_order_openai_api
from quantcheck.probes import DEFAULT_CHAT_PROBES, DEFAULT_MCQ_PROBES


class _MockOpenAIHandler(BaseHTTPRequestHandler):
    leak_think: bool = False
    collapse_a: bool = False
    last_messages: list[dict[str, str]] = []

    def do_POST(self) -> None:  # noqa: N802
        length = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(length).decode("utf-8"))
        _MockOpenAIHandler.last_messages = body.get("messages", [])
        if body.get("logprobs"):
            # MCQ scoring call
            if self.collapse_a:
                top_lp = [
                    {"token": "A", "logprob": -0.05},
                    {"token": "B", "logprob": -4.0},
                    {"token": "C", "logprob": -4.5},
                    {"token": "D", "logprob": -5.0},
                ]
            else:
                top_lp = [
                    {"token": "A", "logprob": -0.5},
                    {"token": "B", "logprob": -0.6},
                    {"token": "C", "logprob": -1.5},
                    {"token": "D", "logprob": -2.0},
                ]
            resp = {
                "choices": [
                    {
                        "message": {"content": top_lp[0]["token"]},
                        "finish_reason": "length",
                        "logprobs": {"content": [{"token": top_lp[0]["token"], "logprob": top_lp[0]["logprob"], "top_logprobs": top_lp}]},
                    }
                ]
            }
        else:
            if self.leak_think:
                msg = {"content": "83", "reasoning_content": "Let me calculate 29+54"}
            else:
                msg = {"content": "83"}
            resp = {"choices": [{"message": msg, "finish_reason": "stop"}]}

        raw = json.dumps(resp).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def log_message(self, fmt: str, *args: object) -> None:
        return


def test_openai_backend_catches_reasoning_leak_and_a_collapse() -> None:
    server = ThreadingHTTPServer(("127.0.0.1", 0), _MockOpenAIHandler)
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        backend = OpenAICompatBackend(f"http://127.0.0.1:{port}", "mock-gguf")

        _MockOpenAIHandler.leak_think = False
        ok_chat = audit_chat_openai_api(backend, probes=DEFAULT_CHAT_PROBES[:4])
        assert ok_chat["status"] == "PASS"
        assert ok_chat["experimental"] is True

        _MockOpenAIHandler.leak_think = True
        bad_chat = audit_chat_openai_api(backend, probes=DEFAULT_CHAT_PROBES[:4])
        assert bad_chat["status"] == "FAIL"
        assert bad_chat["summary"]["leading_marker_leaks"] == 4

        _MockOpenAIHandler.collapse_a = True
        bad_order = audit_order_openai_api(
            backend,
            probes=DEFAULT_MCQ_PROBES[:12],
            assistant_prefix="The correct answer is **",
            mode="fast",
        )
        assert bad_order["status"] == "FAIL"
        assert bad_order["experimental"] is True
        assert bad_order["assistant_prefix"] == "The correct answer is **"
        assert bad_order["summary"]["picked_A_twice_4way"] == 12
        assert any(m.get("role") == "assistant" and "The correct answer is **" in m.get("content", "") for m in _MockOpenAIHandler.last_messages)
    finally:
        server.shutdown()
        server.server_close()
