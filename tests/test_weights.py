"""Tests for Gate 1 (weights): nonfinite, zero-scale vs all-zero group split, and nonzero dead groups."""

from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np

from quantcheck.weights import audit_weights


def _write_safetensors(path: Path, tensors: dict[str, tuple[str, list[int], bytes]], metadata: dict[str, str] | None = None) -> None:
    header: dict[str, object] = {}
    if metadata is not None:
        header["__metadata__"] = metadata
    payload = bytearray()
    for name, (dtype, shape, raw) in tensors.items():
        lo = len(payload)
        payload.extend(raw)
        hi = len(payload)
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [lo, hi]}
    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    with path.open("wb") as f:
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        f.write(payload)


def _f32_to_bf16_u16(vals: np.ndarray) -> np.ndarray:
    u32 = np.asarray(vals, dtype=np.float32).view(np.uint32)
    return (u32 >> np.uint32(16)).astype("<u2")


def test_clean_checkpoint_passes(tmp_path: Path) -> None:
    w = np.array([[0x01234567, 0x89ABCDEF] * 4, [0x76543210, 0xFEDCBA98] * 4], dtype="<u4")
    scales = _f32_to_bf16_u16(np.array([[0.25], [0.5]], dtype=np.float32))
    biases = _f32_to_bf16_u16(np.array([[-1.0], [-2.0]], dtype=np.float32))
    norm = _f32_to_bf16_u16(np.ones(64, dtype=np.float32))

    (tmp_path / "config.json").write_text(
        json.dumps({"tie_word_embeddings": True, "quantization": {"bits": 4, "group_size": 64}}),
        encoding="utf-8",
    )
    _write_safetensors(
        tmp_path / "model.safetensors",
        {
            "model.layers.0.self_attn.o_proj.weight": ("U32", [2, 8], w.tobytes()),
            "model.layers.0.self_attn.o_proj.scales": ("BF16", [2, 1], scales.tobytes()),
            "model.layers.0.self_attn.o_proj.biases": ("BF16", [2, 1], biases.tobytes()),
            "model.norm.weight": ("BF16", [64], norm.tobytes()),
        },
        metadata={"format": "mlx"},
    )

    res = audit_weights(tmp_path, per_tensor_hashes=True)
    assert res["status"] == "PASS"
    assert res["summary"]["tensor_count"] == 4
    assert res["summary"]["nonfinite_total"] == 0
    assert res["summary"]["nonzero_constant_groups"] == 0
    assert res["summary"]["all_zero_groups"] == 0
    assert len(res["tensor_sha256"]) == 4


def test_planted_gptq_nonfinite_nan_scales_and_inf_biases_fail(tmp_path: Path) -> None:
    w = np.full((4, 8), 0x12345678, dtype="<u4")
    scales = np.array([[0x7FC0], [0x7FC0], [0x3F80], [0x7FC0]], dtype="<u2")
    biases = np.array([[0x7F80], [0xFF80], [0x3F80], [0x7F80]], dtype="<u2")
    _write_safetensors(
        tmp_path / "model.safetensors",
        {
            "model.layers.12.self_attn.o_proj.weight": ("U32", [4, 8], w.tobytes()),
            "model.layers.12.self_attn.o_proj.scales": ("BF16", [4, 1], scales.tobytes()),
            "model.layers.12.self_attn.o_proj.biases": ("BF16", [4, 1], biases.tobytes()),
        },
    )

    res = audit_weights(tmp_path)
    assert res["status"] == "FAIL"
    assert res["summary"]["nonfinite_tensors"] == 2
    assert res["summary"]["nonfinite_total"] == 6
    assert res["summary"]["nan_total"] == 3
    assert res["summary"]["pos_inf_total"] == 2
    assert res["summary"]["neg_inf_total"] == 1


def test_splits_all_zero_group_from_nonzero_dead_group(tmp_path: Path) -> None:
    # Row 0: scale=0 (legitimate all-zero pruned/unused row)
    # Row 1: scale=1.0, bias=1.0, all nibbles=7 -> nonzero constant dead group!
    # Row 2: normal varied nibbles
    w = np.array([[0x00000000] * 8, [0x77777777] * 8, [0x01234567] * 8], dtype="<u4")
    scales = np.array([[0x0000], [0x3F80], [0x3F80]], dtype="<u2")
    biases = np.array([[0x0000], [0x3F80], [0x3F80]], dtype="<u2")
    _write_safetensors(
        tmp_path / "model.safetensors",
        {
            "layer.weight": ("U32", [3, 8], w.tobytes()),
            "layer.scales": ("BF16", [3, 1], scales.tobytes()),
            "layer.biases": ("BF16", [3, 1], biases.tobytes()),
        },
    )

    res = audit_weights(tmp_path)
    assert res["status"] == "FAIL"  # 1/3 nonzero dead groups > 1%
    assert res["summary"]["all_zero_groups"] == 1
    assert res["summary"]["nonzero_constant_groups"] == 1


def test_tied_embeddings_with_extra_lm_head_warns(tmp_path: Path) -> None:
    (tmp_path / "config.json").write_text(json.dumps({"tie_word_embeddings": True}), encoding="utf-8")
    arr = _f32_to_bf16_u16(np.ones(8, dtype=np.float32))
    _write_safetensors(
        tmp_path / "model.safetensors",
        {
            "model.embed_tokens.weight": ("BF16", [8], arr.tobytes()),
            "lm_head.weight": ("BF16", [8], arr.tobytes()),
        },
    )
    res = audit_weights(tmp_path)
    assert res["status"] == "WARN"
    assert res["summary"]["has_lm_head_tensor"] is True


def test_f16_scales_split_all_zero_from_nonzero_dead_groups(tmp_path: Path) -> None:
    w = np.array([[0x00000000] * 8, [0x77777777] * 8, [0x01234567] * 8], dtype="<u4")
    scales = np.array([[0.0], [1.0], [0.5]], dtype="<f2")
    biases = np.array([[0.0], [1.0], [-0.5]], dtype="<f2")
    _write_safetensors(
        tmp_path / "model.safetensors",
        {
            "layer.weight": ("U32", [3, 8], w.tobytes()),
            "layer.scales": ("F16", [3, 1], scales.tobytes()),
            "layer.biases": ("F16", [3, 1], biases.tobytes()),
        },
    )
    res = audit_weights(tmp_path)
    assert res["status"] == "FAIL"
    assert res["summary"]["all_zero_groups"] == 1
    assert res["summary"]["nonzero_constant_groups"] == 1


def test_safetensors_separates_zero_and_subnormal_scale_tensor_counts(tmp_path: Path) -> None:
    s_zero = np.array([[0x0000], [0x3F80]], dtype="<u2")
    s_sub = np.array([[0x0001], [0x3F80]], dtype="<u2")
    _write_safetensors(
        tmp_path / "model.safetensors",
        {
            "a.scales": ("BF16", [2, 1], s_zero.tobytes()),
            "b.scales": ("BF16", [2, 1], s_sub.tobytes()),
        },
    )
    res = audit_weights(tmp_path)
    assert res["status"] == "WARN"
    assert res["summary"]["zero_scales"] == 1
    assert res["summary"]["zero_scale_tensors"] == 1
    assert res["summary"]["subnormal_scales"] == 1
    assert res["summary"]["subnormal_scale_tensors"] == 1
    assert list(res["zero_scale_detail"]) == ["a.scales"]
    assert list(res["subnormal_scale_detail"]) == ["b.scales"]
    assert any("1 exact-zero scale(s) across 1 tensor(s)" in r for r in res["reasons"])
    assert any("1 subnormal scale(s) across 1 tensor(s)" in r for r in res["reasons"])

