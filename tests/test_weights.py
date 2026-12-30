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


def test_safetensors_fp8_e4m3_e5m2_e8m0_exhaustive_bit_patterns(tmp_path: Path) -> None:
    from quantcheck.weights import _scan_float_bytes

    all_bytes = np.arange(256, dtype=np.uint8)

    # OCP FP8 E4M3FN: 2 NaNs (0x7F, 0xFF), 0 Infs, 2 zeros (0x00, 0x80), 14 subnormals (0x01..0x07, 0x81..0x87)
    st_e4m3 = _scan_float_bytes(all_bytes, "F8_E4M3", is_scale=True)
    assert st_e4m3 == {"nan": 2, "pos_inf": 0, "neg_inf": 0, "nonfinite": 2, "zero": 2, "subnormal": 14}

    # OCP/IEEE FP8 E5M2: 6 NaNs (0x7D..0x7F, 0xFD..0xFF), 1 +Inf (0x7C), 1 -Inf (0xFC), 2 zeros, 6 subnormals
    st_e5m2 = _scan_float_bytes(all_bytes, "F8_E5M2", is_scale=True)
    assert st_e5m2 == {"nan": 6, "pos_inf": 1, "neg_inf": 1, "nonfinite": 8, "zero": 2, "subnormal": 6}

    # OCP MX E8M0: 1 NaN (0xFF), 0 Infs, 0 zeros, 1 subnormal (0x00 = 2^-127)
    st_e8m0 = _scan_float_bytes(all_bytes, "F8_E8M0", is_scale=True)
    assert st_e8m0 == {"nan": 1, "pos_inf": 0, "neg_inf": 0, "nonfinite": 1, "zero": 0, "subnormal": 1}

    # Clean FP8 checkpoint including max finite E4M3FN (+448 = 0x7E, -448 = 0xFE) must PASS
    clean_dir = tmp_path / "clean_fp8"
    clean_dir.mkdir()
    _write_safetensors(
        clean_dir / "model.safetensors",
        {
            "layer.weight": ("F8_E4M3", [4], bytes([0x38, 0x7E, 0xFE, 0x00])),
            "layer.act": ("F8_E5M2", [4], bytes([0x3C, 0x7B, 0xFB, 0x00])),
            "layer.weight_scale": ("F8_E8M0", [4], bytes([0x7F, 0x80, 0xFE, 0x01])),
        },
    )
    clean_res = audit_weights(clean_dir)
    assert clean_res["status"] == "PASS"
    assert clean_res["summary"]["nonfinite_total"] == 0
    assert clean_res["summary"]["scale_elements"] == 4

    # Planted FP8 NaNs & Infs must FAIL (previously silently passed!)
    bad_dir = tmp_path / "bad_fp8"
    bad_dir.mkdir()
    _write_safetensors(
        bad_dir / "model.safetensors",
        {
            "w_e4m3.weight": ("F8_E4M3", [4], bytes([0x38, 0x7F, 0xFF, 0x7E])),
            "w_e5m2.weight": ("F8_E5M2", [4], bytes([0x7C, 0xFC, 0x7D, 0xFF])),
            "w_e8m0.weight_scale": ("F8_E8M0", [2], bytes([0x7F, 0xFF])),
            "w_nvfp4.weight_scale_2": ("F32", [1], struct.pack("<f", 0.0)),
        },
    )
    bad_res = audit_weights(bad_dir)
    assert bad_res["status"] == "FAIL"
    assert bad_res["summary"]["nonfinite_tensors"] == 3
    assert bad_res["summary"]["nonfinite_total"] == 7
    assert bad_res["summary"]["nan_total"] == 5
    assert bad_res["summary"]["pos_inf_total"] == 1
    assert bad_res["summary"]["neg_inf_total"] == 1
    assert bad_res["summary"]["zero_scales"] == 1
    assert "w_nvfp4.weight_scale_2" in bad_res["zero_scale_detail"]


def test_safetensors_fp8_chunk_boundary_empty_and_multishard_duplicate_keys(tmp_path: Path, monkeypatch) -> None:
    from quantcheck import weights

    # Small chunk boundary: NaN/Inf split across chunk edges + empty 0-element FP8 tensor
    orig_scan = weights._scan_float_bytes
    monkeypatch.setattr(
        weights,
        "_scan_float_bytes",
        lambda buf, dtype, is_scale, chunk_elems=2: orig_scan(buf, dtype, is_scale, chunk_elems=2),
    )

    d = tmp_path / "sharded_fp8"
    d.mkdir()
    _write_safetensors(
        d / "shard-00001.safetensors",
        {
            "dup.weight": ("F8_E4M3", [5], bytes([0x38, 0x38, 0x7F, 0x38, 0xFF])),
            "empty.weight": ("F8_E5M2", [0], b""),
        },
    )
    _write_safetensors(
        d / "shard-00002.safetensors",
        {
            "dup.weight": ("F8_E4M3", [3], bytes([0x38, 0x38, 0x7F])),
        },
    )
    res = audit_weights(d, per_tensor_hashes=True)
    assert res["status"] == "FAIL"
    assert res["summary"]["nonfinite_total"] == 3
    assert res["summary"]["nonfinite_tensors"] == 2
    assert set(res["nonfinite_detail"]) == {"dup.weight", "shard-00002.safetensors:dup.weight"}
    assert set(res["tensor_sha256"]) == {"dup.weight", "empty.weight", "shard-00002.safetensors:dup.weight"}

