"""Tests for Gate 3 (chat): control-token leakage, repetition loops, and Wilson CIs."""

from __future__ import annotations

import json
from pathlib import Path

from quantcheck.chat import audit_chat_trace, detect_repetition_loop, summarize_chat_generations


def test_clean_chat_replies_pass() -> None:
    recs = [
        {"family": "arithmetic", "prompt": "2+2?", "text": "4", "tokens": [19], "finish_reason": "stop"},
        {"family": "facts", "prompt": "Capital of Portugal?", "text": "Lisbon.", "tokens": [100, 13], "finish_reason": "stop"},
    ]
    res = summarize_chat_generations(recs)
    assert res["status"] == "PASS"
    assert res["summary"]["leading_marker_leaks"] == 0
    assert res["summary"]["repetition_loops"] == 0
    assert res["summary"]["finished_by_stop"] == 2


def test_planted_think_tag_leakage_fails_with_wilson_ci() -> None:
    recs = [
        {"family": "arithmetic", "prompt": "37+46?", "text": "<think>\nLet me add", "tokens": [151667, 198]},
        {"family": "sorting", "prompt": "Sort", "text": "</think>\nfig, kiwi", "tokens": [151668, 198]},
        {"family": "facts", "prompt": "Capital?", "text": "Lisbon.", "tokens": [42]},
    ]
    res = summarize_chat_generations(recs)
    assert res["status"] == "FAIL"
    assert res["summary"]["leading_marker_leaks"] == 2
    assert res["summary"]["leading_marker_ci95"][0] > 0.20
    assert res["summary"]["marker_leading_counts"]["<think>"] == 1
    assert res["summary"]["marker_leading_counts"]["</think>"] == 1


def test_repetition_loop_detected_and_fails() -> None:
    assert detect_repetition_loop([10, 20, 30, 10, 20, 30, 10, 20, 30]) is True
    assert detect_repetition_loop([10, 20, 30, 40, 50]) is False
    recs = [{"family": "explain", "prompt": "hi", "text": "yes no maybe " * 4, "tokens": [1, 2, 3] * 4}]
    res = summarize_chat_generations(recs)
    assert res["status"] == "FAIL"
    assert res["summary"]["repetition_loops"] == 1


def test_offline_trace_audit_matches_token_ids(tmp_path: Path) -> None:
    trace = [
        {"prompt": "h1", "tokens": [151667, 10], "leading_marker": True, "rendered_marker": True},
        {"prompt": "h2", "tokens": [151668, 10], "leading_marker": True, "rendered_marker": True},
        {"prompt": "h3", "tokens": [50, 151668], "leading_marker": False, "rendered_marker": True},
        {"prompt": "h4", "tokens": [50, 51], "leading_marker": False, "rendered_marker": False},
    ]
    p = tmp_path / "gen.json"
    p.write_text(json.dumps(trace), encoding="utf-8")
    res = audit_chat_trace(p)
    assert res["status"] == "FAIL"
    assert res["summary"]["leading_marker_leaks"] == 2
    assert res["summary"]["any_marker_leaks"] == 3
