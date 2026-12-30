"""Gate 3: Chat-mode control-token leakage, EOS health, and repetition-loop audit."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Sequence

from .backends import OpenAICompatBackend
from .probes import ChatProbe, DEFAULT_CHAT_PROBES
from .stats import wilson_ci95

DEFAULT_FORBIDDEN_MARKERS: tuple[str, ...] = (
    "<think>",
    "</think>",
    "<|thought|>",
    "<|/thought|>",
    "<|im_start|>",
    "<tool_call>",
    "</tool_call>",
)

_CONTROL_MARKER_PATTERN = re.compile(
    r"(think|thought|reasoning|im_start|tool_call|start_header_id)", re.IGNORECASE
)


def load_prompts_tsv(path: str | Path) -> list[ChatProbe]:
    probes: list[ChatProbe] = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        parts = line.split("\t")
        if len(parts) < 2:
            raise ValueError(f"Expected at least 2 tab-separated fields, got: {line!r}")
        probes.append(ChatProbe(family=parts[0], prompt=parts[1], reference=parts[2] if len(parts) >= 3 else ""))
    return probes


def detect_repetition_loop(tokens: Sequence[int] | None, text: str | None = None) -> bool:
    """Detect degenerate >=3x consecutive repeating n-gram loops in token IDs or text."""
    if tokens and len(tokens) >= 9:
        seq = list(tokens)
        for k in (1, 2, 3, 4):
            if len(seq) < 3 * k:
                continue
            for i in range(0, len(seq) - 3 * k + 1):
                unit = seq[i : i + k]
                if seq[i + k : i + 2 * k] == unit and seq[i + 2 * k : i + 3 * k] == unit:
                    # Require >= 4 repeats for single-token (e.g. '...') to avoid false positives
                    if k == 1:
                        if i + 4 <= len(seq) and seq[i + 3] == unit[0]:
                            return True
                    else:
                        return True
    if text and len(text) >= 24:
        if re.search(r"(.{4,20})\1\1", text):
            return True
    return False


def discover_control_markers(tokenizer: Any, fallback: Sequence[str] = DEFAULT_FORBIDDEN_MARKERS) -> tuple[dict[int, str], tuple[str, ...]]:
    """Dynamically discover thinking/control special tokens from tokenizer metadata (no model hardcoding)."""
    id_map: dict[int, str] = {}
    markers: list[str] = []
    vocab = getattr(tokenizer, "added_tokens_decoder", None) or {}
    for tid, tok_obj in vocab.items():
        content = getattr(tok_obj, "content", None)
        if content is None and isinstance(tok_obj, dict):
            content = tok_obj.get("content")
        if isinstance(content, str) and _CONTROL_MARKER_PATTERN.search(content):
            id_map[int(tid)] = content
            if content not in markers:
                markers.append(content)
    for m in fallback:
        if m not in markers:
            markers.append(m)
        if m not in id_map.values():
            try:
                enc = tokenizer.encode(m, add_special_tokens=False)
                if len(enc) == 1:
                    id_map[int(enc[0])] = m
            except Exception:
                pass
    return id_map, tuple(markers)


def summarize_chat_generations(
    records: Sequence[dict[str, Any]],
    *,
    forbidden_markers: Sequence[str] = DEFAULT_FORBIDDEN_MARKERS,
    max_leading_leaks: int = 0,
    max_any_leaks: int = 0,
    max_loop_rate: float = 0.05,
) -> dict[str, Any]:
    """Summarize chat-mode control-token leakage, EOS health, repetition loops, and Wilson 95% CIs."""
    n = len(records)
    if n == 0:
        raise ValueError("No chat generation records supplied")

    leading_leaks = any_leaks = empty_replies = loop_count = stop_count = 0
    marker_leading_counts: dict[str, int] = {m: 0 for m in forbidden_markers}
    family_leaks: dict[str, int] = {}
    witnesses: list[dict[str, Any]] = []

    for idx, rec in enumerate(records):
        txt = rec.get("text")
        toks = rec.get("tokens")
        if rec.get("finish_reason") == "stop" or rec.get("finish") == "stop":
            stop_count += 1
        if detect_repetition_loop(toks, txt):
            loop_count += 1

        if txt is not None:
            stripped = txt.lstrip()
            lead_hit = None
            for m in forbidden_markers:
                if stripped.startswith(m):
                    lead_hit = m
                    break
            is_leading = bool(rec.get("leading_marker", lead_hit is not None))
            is_any = bool(rec.get("rendered_marker", any(m in txt for m in forbidden_markers)))
            if not stripped:
                empty_replies += 1
        else:
            lead_hit = rec.get("leading_marker_str")
            is_leading = bool(rec.get("leading_marker", False))
            is_any = bool(rec.get("rendered_marker", is_leading))
            if toks == []:
                empty_replies += 1

        if is_leading:
            leading_leaks += 1
            if lead_hit:
                marker_leading_counts[lead_hit] = marker_leading_counts.get(lead_hit, 0) + 1
            fam = str(rec.get("family", "unknown"))
            family_leaks[fam] = family_leaks.get(fam, 0) + 1
            if len(witnesses) < 8:
                witnesses.append(
                    {
                        "index": idx,
                        "family": fam,
                        "prompt": rec.get("prompt", ""),
                        "text_preview": (txt[:80] if isinstance(txt, str) else None),
                        "tokens": (toks[:8] if isinstance(toks, list) else []),
                        "leading_marker": lead_hit or True,
                    }
                )
        if is_any:
            any_leaks += 1

    # Keep non-zero markers plus <think>/</think> for clean readable summaries
    compact_markers = {
        k: v for k, v in marker_leading_counts.items() if v > 0 or k in ("<think>", "</think>")
    }
    lead_ci = wilson_ci95(leading_leaks, n)
    any_ci = wilson_ci95(any_leaks, n)

    reasons: list[str] = []
    status = "PASS"
    if leading_leaks > max_leading_leaks:
        status = "FAIL"
        reasons.append(
            f"control-token leakage at reply start: {leading_leaks}/{n} "
            f"({leading_leaks/n:.1%}, 95% Wilson CI [{lead_ci[0]:.1%}, {lead_ci[1]:.1%}]) "
            f"exceeds limit {max_leading_leaks}"
        )
    elif any_leaks > max_any_leaks:
        status = "FAIL"
        reasons.append(
            f"control-token leakage within generated window: {any_leaks}/{n} "
            f"({any_leaks/n:.1%}, 95% Wilson CI [{any_ci[0]:.1%}, {any_ci[1]:.1%}]) "
            f"exceeds limit {max_any_leaks}"
        )
    if (loop_count / n) > max_loop_rate:
        status = "FAIL"
        reasons.append(f"degenerate repetition loops detected on {loop_count}/{n} ({loop_count/n:.1%}) replies")
    if empty_replies > 0 and status == "PASS":
        status = "WARN"
        reasons.append(f"{empty_replies}/{n} empty streamed replies")

    return {
        "gate": "chat",
        "status": status,
        "reasons": reasons,
        "summary": {
            "prompts": n,
            "leading_marker_leaks": leading_leaks,
            "leading_marker_leak_rate": leading_leaks / n,
            "leading_marker_ci95": [round(lead_ci[0], 6), round(lead_ci[1], 6)],
            "any_marker_leaks": any_leaks,
            "any_marker_leak_rate": any_leaks / n,
            "any_marker_ci95": [round(any_ci[0], 6), round(any_ci[1], 6)],
            "repetition_loops": loop_count,
            "finished_by_stop": stop_count,
            "empty_replies": empty_replies,
            "marker_leading_counts": compact_markers,
            "family_leaks": dict(sorted(family_leaks.items())),
        },
        "witnesses": witnesses,
    }


def audit_chat_trace(
    trace_path: str | Path,
    *,
    limit: int | None = None,
    token_id_to_marker: dict[int, str] | None = None,
    forbidden_markers: Sequence[str] = DEFAULT_FORBIDDEN_MARKERS,
    max_leading_leaks: int = 0,
    max_any_leaks: int = 0,
) -> dict[str, Any]:
    if limit is not None and limit < 1:
        raise ValueError(f"limit must be >= 1, got {limit}")
    path = Path(trace_path)
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise ValueError(f"Expected JSON list of generation objects in {path}")
    if limit is not None:
        raw = raw[:limit]
    id_map = token_id_to_marker or {151667: "<think>", 151668: "</think>"}
    enriched: list[dict[str, Any]] = []
    for item in raw:
        rec = dict(item)
        toks = rec.get("tokens") or []
        if toks and "leading_marker_str" not in rec and toks[0] in id_map:
            rec["leading_marker_str"] = id_map[toks[0]]
        enriched.append(rec)
    out = summarize_chat_generations(
        enriched,
        forbidden_markers=forbidden_markers,
        max_leading_leaks=max_leading_leaks,
        max_any_leaks=max_any_leaks,
    )
    out["source"] = str(path)
    out["mode"] = "trace"
    return out


def audit_chat_mlx(
    model_dir: str | Path,
    *,
    probes: Sequence[ChatProbe] = DEFAULT_CHAT_PROBES,
    max_tokens: int = 16,
    enable_thinking: bool = False,
    temperature: float = 0.0,
    seed: int = 42,
    forbidden_markers: Sequence[str] | None = None,
    max_leading_leaks: int = 0,
    max_any_leaks: int = 0,
) -> dict[str, Any]:
    """Run live streaming chat control-token leakage, EOS, and loop audit on a local MLX model."""
    import mlx.core as mx
    from mlx_lm import load as mlx_load, stream_generate
    from mlx_lm.sample_utils import greedy_sampler, make_sampler

    model_path = Path(model_dir)
    model, tokenizer = mlx_load(str(model_path))
    if forbidden_markers is not None:
        marker_id_map, active_markers = discover_control_markers(tokenizer, fallback=forbidden_markers)
    else:
        marker_id_map, active_markers = discover_control_markers(tokenizer)

    if temperature > 0.0:
        mx.random.seed(seed)
        sampler = make_sampler(temp=temperature)
    else:
        sampler = greedy_sampler

    records: list[dict[str, Any]] = []
    for p in probes:
        msgs = [{"role": "user", "content": p.prompt}]
        try:
            prompt_ids = tokenizer.apply_chat_template(
                msgs,
                tokenize=True,
                return_dict=False,
                add_generation_prompt=True,
                enable_thinking=enable_thinking,
            )
        except TypeError:
            prompt_ids = tokenizer.apply_chat_template(
                msgs,
                tokenize=True,
                add_generation_prompt=True,
            )
        if hasattr(prompt_ids, "get") and "input_ids" in prompt_ids:
            prompt_ids = prompt_ids["input_ids"]
        prompt_ids = [int(t) for t in prompt_ids]

        chunks = list(stream_generate(model, tokenizer, prompt_ids, max_tokens=max_tokens, sampler=sampler))
        toks = [int(c.token) for c in chunks]
        txt = "".join(c.text for c in chunks)
        stripped = txt.lstrip()

        lead_str = None
        if toks and toks[0] in marker_id_map:
            lead_str = marker_id_map[toks[0]]
        else:
            for m in active_markers:
                if stripped.startswith(m):
                    lead_str = m
                    break
        any_hit = any(t in marker_id_map for t in toks) or any(m in txt for m in active_markers)

        records.append(
            {
                "family": p.family,
                "prompt": p.prompt,
                "tokens": toks,
                "text": txt,
                "finish_reason": chunks[-1].finish_reason if chunks else "empty",
                "leading_marker": lead_str is not None,
                "leading_marker_str": lead_str,
                "rendered_marker": any_hit,
            }
        )
    del model

    out = summarize_chat_generations(
        records,
        forbidden_markers=active_markers,
        max_leading_leaks=max_leading_leaks,
        max_any_leaks=max_any_leaks,
    )
    out["source"] = str(model_path)
    out["mode"] = "mlx_live"
    out["enable_thinking"] = enable_thinking
    out["temperature"] = temperature
    out["max_tokens"] = max_tokens
    out["resolved_marker_ids"] = {str(k): v for k, v in sorted(marker_id_map.items())}
    return out


def audit_chat_openai_api(
    backend: OpenAICompatBackend,
    *,
    probes: Sequence[ChatProbe] = DEFAULT_CHAT_PROBES,
    max_tokens: int = 16,
    enable_thinking: bool = False,
    temperature: float = 0.0,
    seed: int = 42,
    forbidden_markers: Sequence[str] = DEFAULT_FORBIDDEN_MARKERS,
) -> dict[str, Any]:
    """Run live chat-mode control-token leakage audit against llama-server / vLLM / SGLang / Ollama."""
    records: list[dict[str, Any]] = []
    for p in probes:
        gen = backend.generate_chat(
            p.prompt,
            max_tokens=max_tokens,
            enable_thinking=enable_thinking,
            temperature=temperature,
            seed=seed,
        )
        records.append(
            {
                "family": p.family,
                "prompt": p.prompt,
                "tokens": gen.tokens,
                "text": gen.text,
                "finish_reason": gen.finish_reason,
            }
        )
    out = summarize_chat_generations(records, forbidden_markers=forbidden_markers)
    out["experimental"] = True
    out["source"] = f"{backend.base_url}::{backend.model}"
    out["mode"] = "openai_api"
    out["enable_thinking"] = enable_thinking
    out["temperature"] = temperature
    out["max_tokens"] = max_tokens
    return out
