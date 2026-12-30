"""Tests for exact full-vocabulary forward KL divergence gate."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from quantcheck.kl import forward_kl_from_logits, scale_aware_kl_thresholds, summarize_kl_vectors


def test_scale_aware_kl_thresholds_tighten_with_model_size(tmp_path: Path) -> None:
    small = tmp_path / "small"
    small.mkdir()
    (small / "config.json").write_text(json.dumps({"hidden_size": 1024, "num_hidden_layers": 28}), encoding="utf-8")
    large = tmp_path / "large"
    large.mkdir()
    (large / "config.json").write_text(json.dumps({"hidden_size": 8192, "num_hidden_layers": 80}), encoding="utf-8")
    empty = tmp_path / "empty"
    empty.mkdir()
    (empty / "config.json").write_text(json.dumps({}), encoding="utf-8")
    moe = tmp_path / "moe35b"
    moe.mkdir()
    (moe / "config.json").write_text(
        json.dumps({"text_config": {"hidden_size": 2048, "intermediate_size": 1408, "num_hidden_layers": 48, "num_experts": 128}}),
        encoding="utf-8",
    )

    w_s, f_s, t_s = scale_aware_kl_thresholds(small)
    w_l, f_l, t_l = scale_aware_kl_thresholds(large)
    _, _, t_empty = scale_aware_kl_thresholds(empty)
    _, _, t_moe = scale_aware_kl_thresholds(moe)
    assert t_s == "sub_2b"
    assert t_l == "large_14b_plus_heuristic"
    assert t_empty == "unknown_scale_heuristic"
    assert t_moe == "large_14b_plus_heuristic"
    assert w_l < w_s and f_l < f_s


def test_identical_logits_zero_kl() -> None:
    v = np.array([2.0, 1.0, -0.5, 0.3], dtype=np.float32)
    assert forward_kl_from_logits(v, v) == 0.0
    res = summarize_kl_vectors([v, v], [v, v])
    assert res["status"] == "PASS"
    assert res["summary"]["mean_forward_kl_nats"] == 0.0
    assert res["summary"]["top1_agreement_rate"] == 1.0


def test_known_kl_and_failure_thresholds() -> None:
    # P = [0.5, 0.5], Q = [0.9, 0.1] -> D_KL(P||Q) = 0.5*ln(0.5/0.9) + 0.5*ln(0.5/0.1)
    p_logits = np.array([0.0, 0.0], dtype=np.float64)
    q_logits = np.array([math.log(0.9), math.log(0.1)], dtype=np.float64)
    expected = 0.5 * math.log(0.5 / 0.9) + 0.5 * math.log(0.5 / 0.1)
    assert abs(forward_kl_from_logits(p_logits, q_logits) - expected) < 1e-12

    res = summarize_kl_vectors([p_logits] * 4, [q_logits] * 4, max_mean_kl=0.25)
    assert res["status"] == "FAIL"
    assert abs(res["summary"]["mean_forward_kl_nats"] - expected) < 1e-12


def test_nonfinite_candidate_logits_fail_with_valid_strict_json() -> None:
    r = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    c = np.array([1.0, float("nan"), 3.0], dtype=np.float32)
    res = summarize_kl_vectors([r], [c])
    assert res["status"] == "FAIL"
    assert res["summary"]["nonfinite_positions"] == 1
    assert res["summary"]["nonfinite_cand_positions"] == 1
    assert res["summary"]["nonfinite_ref_positions"] == 0
    assert res["summary"]["mean_forward_kl_nats"] is None
    assert res["summary"]["mean_kl_ci95"] is None
    assert "min_top1_agreement" in res["thresholds"]
    # Must serialize under strict RFC 8259 JSON (allow_nan=False)
    encoded = json.dumps(res, allow_nan=False)
    assert "Infinity" not in encoded and "NaN" not in encoded


def test_prompt_clustered_bootstrap_and_tokenizer_compatibility() -> None:
    import pytest
    from quantcheck.kl import verify_tokenizer_compatibility

    p0 = np.array([0.0, 0.0], dtype=np.float64)
    q_low = np.array([math.log(0.55), math.log(0.45)], dtype=np.float64)
    q_high = np.array([math.log(0.95), math.log(0.05)], dtype=np.float64)
    # Two prompt clusters of lengths 3 and 2
    res = summarize_kl_vectors([p0] * 5, [q_low] * 3 + [q_high] * 2, prompt_lengths=[3, 2])
    assert res["bootstrap"]["sampling_unit"] == "prompt_cluster"
    assert res["bootstrap"]["clusters"] == 2
    assert res["summary"]["mean_kl_ci95"][0] <= res["summary"]["mean_forward_kl_nats"] <= res["summary"]["mean_kl_ci95"][1]

    # Single prompt cluster must NOT produce a misleading zero-width [val, val] CI
    res_one = summarize_kl_vectors([p0, p0], [q_low, q_high], prompt_lengths=[2])
    assert res_one["summary"]["mean_kl_ci95"] is None
    assert res_one["bootstrap"]["skipped_reason"] == "insufficient_clusters"
    assert res_one["bootstrap"]["replicates"] == 0

    class _Tok:
        def __init__(
            self,
            vocab: dict[str, int] | None = None,
            shift: int = 0,
            tpl: str = "t1",
            chat_shift: int = 0,
            eos_id: int = 2,
        ) -> None:
            self._vocab = vocab if vocab is not None else {"A": 65, "B": 66, "other_x": 100, "other_y": 101}
            self._shift = shift
            self._chat_shift = chat_shift
            self.chat_template = tpl
            self.added_tokens_decoder = {151667: "<think>"}
            self.bos_token_id = 1
            self.eos_token_id = eos_id
            self.pad_token_id = 0
            self.unk_token_id = None

        def get_vocab(self) -> dict[str, int]:
            return dict(self._vocab)

        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            return [ord(ch) + self._shift for ch in text]

        def apply_chat_template(self, msgs: list[dict[str, str]], **kwargs: object) -> list[int]:
            think_offset = 100 if (kwargs.get("enable_thinking") and self._chat_shift == 2) else 0
            return [1 + self._chat_shift + think_offset, 2, 3]

    ok = verify_tokenizer_compatibility(_Tok(tpl="a"), _Tok(tpl="b"), chat_prompts=["p1", "p2"], enable_thinking=False)
    assert ok["compatible"] is True
    assert ok["chat_template_exact_match"] is False
    assert ok["rendered_prompt_ids_match"] is True
    assert ok["rendered_prompts_checked"] == 2
    assert ok["enable_thinking"] is False

    # Thinking-dependent divergence: agrees under enable_thinking=False, diverges under enable_thinking=True
    class _ThinkOnlyDivergentTok(_Tok):
        def apply_chat_template(self, msgs: list[dict[str, str]], **kwargs: object) -> list[int]:
            return [99, 2, 3] if kwargs.get("enable_thinking") else [1, 2, 3]

    assert verify_tokenizer_compatibility(_Tok(), _ThinkOnlyDivergentTok(), chat_prompts=["p1"], enable_thinking=False)["compatible"] is True
    with pytest.raises(ValueError, match="enable_thinking=True"):
        verify_tokenizer_compatibility(_Tok(), _ThinkOnlyDivergentTok(), chat_prompts=["p1"], enable_thinking=True)

    # Missing apply_chat_template must fail closed instead of returning compatible=True with null rendering
    class _NoTemplateTok(_Tok):
        apply_chat_template = None  # type: ignore[assignment]

    with pytest.raises(ValueError, match="apply_chat_template"):
        verify_tokenizer_compatibility(_Tok(), _NoTemplateTok(), chat_prompts=["p1"])

    # Swapping two ordinary vocab IDs OUTSIDE the sample strings must be caught by full-vocab check!
    swapped = {"A": 65, "B": 66, "other_x": 101, "other_y": 100}
    with pytest.raises(ValueError, match="vocabulary ID mappings"):
        verify_tokenizer_compatibility(_Tok(), _Tok(vocab=swapped))
    with pytest.raises(ValueError, match="special-token role eos_token_id"):
        verify_tokenizer_compatibility(_Tok(eos_id=2), _Tok(eos_id=3))
    with pytest.raises(ValueError, match="Incompatible tokenizers"):
        verify_tokenizer_compatibility(_Tok(shift=0), _Tok(shift=1))
    with pytest.raises(ValueError, match="rendered chat-template token IDs"):
        verify_tokenizer_compatibility(_Tok(chat_shift=0), _Tok(chat_shift=1))
