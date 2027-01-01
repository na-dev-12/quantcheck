"""Pluggable inference backends: MLX (local Apple Silicon) and OpenAI-compatible HTTP (llama-server/vLLM/SGLang/Ollama)."""

from __future__ import annotations

import json
import math
import urllib.request
from dataclasses import dataclass
from typing import Any, Sequence


@dataclass(frozen=True)
class GenerationResult:
    text: str
    tokens: list[int]
    finish_reason: str


@dataclass(frozen=True)
class McqScoreResult:
    logits: list[float]
    letter_prob_mass: float | None
    unrestricted_top: str | None


class OpenAICompatBackend:
    """Standard-library HTTP backend for llama-server, vLLM, SGLang, or Ollama OpenAI-compatible APIs."""

    def __init__(
        self,
        base_url: str,
        model: str,
        *,
        api_key: str | None = None,
        timeout: float = 60.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.timeout = timeout

    def _post_json(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        url = f"{self.base_url}{path}"
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def generate_chat(
        self,
        prompt: str,
        *,
        max_tokens: int = 32,
        enable_thinking: bool = False,
        temperature: float = 0.0,
        seed: int | None = None,
    ) -> GenerationResult:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "temperature": temperature,
            "chat_template_kwargs": {"enable_thinking": enable_thinking},
        }
        if seed is not None:
            payload["seed"] = seed
        resp = self._post_json("/v1/chat/completions", payload)
        choice = resp["choices"][0]
        msg = choice.get("message") or {}
        # Capture reasoning_content if server splits thinking tags into a separate field
        reasoning = msg.get("reasoning_content") or ""
        content = msg.get("content") or ""
        full_text = f"<think>{reasoning}</think>{content}" if reasoning else content
        finish = str(choice.get("finish_reason") or "unknown")
        return GenerationResult(text=full_text, tokens=[], finish_reason=finish)

    def score_mcq_letters(
        self,
        prompt: str,
        letters: Sequence[str] = ("A", "B", "C", "D"),
        *,
        assistant_prefix: str = "",
        enable_thinking: bool = False,
    ) -> McqScoreResult:
        """Query top-K logprobs at the first assistant token via /v1/chat/completions."""
        messages: list[dict[str, str]] = [{"role": "user", "content": prompt}]
        if assistant_prefix:
            messages.append({"role": "assistant", "content": assistant_prefix})
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "max_tokens": 1,
            "temperature": 0.0,
            "logprobs": True,
            "top_logprobs": 20,
            "chat_template_kwargs": {"enable_thinking": enable_thinking},
        }
        resp = self._post_json("/v1/chat/completions", payload)
        choice = resp["choices"][0]
        lp_root = (choice.get("logprobs") or {}).get("content") or []
        top_map: dict[str, float] = {}
        unrestricted_top: str | None = None
        if lp_root:
            first = lp_root[0]
            unrestricted_top = first.get("token")
            for entry in first.get("top_logprobs") or []:
                tok = str(entry["token"]).strip()
                if tok and tok not in top_map:
                    top_map[tok] = float(entry["logprob"])
            if unrestricted_top is not None:
                tok0 = str(unrestricted_top).strip()
                if tok0 not in top_map and "logprob" in first:
                    top_map[tok0] = float(first["logprob"])

        floor_lp = (min(top_map.values()) - 10.0) if top_map else -100.0
        scores = [top_map.get(ch, floor_lp) for ch in letters]
        mass = sum(math.exp(top_map[ch]) for ch in letters if ch in top_map)
        return McqScoreResult(logits=scores, letter_prob_mass=float(mass), unrestricted_top=unrestricted_top)
