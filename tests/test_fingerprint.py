"""Tests for Gate 5 (fingerprint): CPU/Metal affine tie-break probe and decoded-weight diff."""

from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np
import pytest

from quantcheck.fingerprint import diff_quantized_safetensors, run_affine_tiebreak_probe_mlx


def _write_st(path: Path, tensors: dict[str, tuple[str, list[int], bytes]]) -> None:
    header: dict[str, object] = {"__metadata__": {"format": "mlx"}}
    payload = bytearray()
    for name, (dtype, shape, raw) in tensors.items():
        lo = len(payload)
        payload.extend(raw)
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [lo, len(payload)]}
    hb = json.dumps(header, separators=(",", ":")).encode("utf-8")
    with path.open("wb") as f:
        f.write(struct.pack("<Q", len(hb)))
        f.write(hb)
        f.write(payload)


def _bf16(val: float) -> np.ndarray:
    u32 = np.array([[val]], dtype=np.float32).view(np.uint32)
    return (u32 >> np.uint32(16)).astype("<u2")


def _pack_64_nibbles(codes: list[int]) -> np.ndarray:
    assert len(codes) == 64
    words = np.zeros((1, 8), dtype="<u4")
    for w_i in range(8):
        val = 0
        for j in range(8):
            val |= (codes[w_i * 8 + j] & 0xF) << (4 * j)
        words[0, w_i] = val
    return words


def test_diff_separates_same_code_changed_value_and_changed_code_same_zero(tmp_path: Path) -> None:
    # Exact reproduction of the 64-value tie-break row:
    # CPU:   scale=-9.5625, bias=76.5 -> col 2 code=4 -> 38.25; cols 3..63 code=8 -> 0.0
    # Metal: scale=-8.5,    bias=76.5 -> col 2 code=4 -> 42.5;  cols 3..63 code=9 -> 0.0
    # Cols 0,1 set to code 14 (CPU) / 15 (Metal) and code 0 (both -> 76.5)
    codes_cpu = [14, 0, 4] + [8] * 61
    codes_gpu = [15, 0, 4] + [9] * 61

    pa = tmp_path / "cpu.safetensors"
    pb = tmp_path / "gpu.safetensors"
    _write_st(
        pa,
        {
            "m.weight": ("U32", [1, 8], _pack_64_nibbles(codes_cpu).tobytes()),
            "m.scales": ("BF16", [1, 1], _bf16(-9.5625).tobytes()),
            "m.biases": ("BF16", [1, 1], _bf16(76.5).tobytes()),
        },
    )
    _write_st(
        pb,
        {
            "m.weight": ("U32", [1, 8], _pack_64_nibbles(codes_gpu).tobytes()),
            "m.scales": ("BF16", [1, 1], _bf16(-8.5).tobytes()),
            "m.biases": ("BF16", [1, 1], _bf16(76.5).tobytes()),
        },
    )

    res = diff_quantized_safetensors(pa, pb)
    s = res["summary"]
    assert s["changed_scales"] == 1
    assert s["changed_biases"] == 0
    # col 2 has SAME code (4) but DIFFERENT decoded value (38.25 vs 42.5)
    assert s["changed_value_same_code"] == 1
    # cols 3..63 (61 entries) have DIFFERENT code (8 vs 9) but SAME decoded value (0.0!)
    assert s["changed_code_same_value"] == 61
    assert s["changed_code_both_zero"] == 61
    # col 0 changed both code (14 vs 15) and value; col 1 unchanged (code 0 -> 76.5)
    assert s["changed_codes"] == 62
    assert s["changed_decoded_f32"] == 2


def test_diff_supports_f16_scales_and_biases(tmp_path: Path) -> None:
    codes = [0, 1, 2, 3] * 16
    pa = tmp_path / "a.safetensors"
    pb = tmp_path / "b.safetensors"
    _write_st(
        pa,
        {
            "m.weight": ("U32", [1, 8], _pack_64_nibbles(codes).tobytes()),
            "m.scales": ("F16", [1, 1], np.array([[0.5]], dtype="<f2").tobytes()),
            "m.biases": ("F16", [1, 1], np.array([[0.0]], dtype="<f2").tobytes()),
        },
    )
    _write_st(
        pb,
        {
            "m.weight": ("U32", [1, 8], _pack_64_nibbles(codes).tobytes()),
            "m.scales": ("F16", [1, 1], np.array([[1.0]], dtype="<f2").tobytes()),
            "m.biases": ("F16", [1, 1], np.array([[0.0]], dtype="<f2").tobytes()),
        },
    )
    res = diff_quantized_safetensors(pa, pb)
    s = res["summary"]
    assert s["changed_scales"] == 1
    assert s["changed_codes"] == 0
    # 16 zeros (code 0 * scale + 0 = 0) stay equal; 48 nonzero positions change value with same code
    assert s["changed_value_same_code"] == 48
    assert s["changed_decoded_f32"] == 48


def test_mlx_affine_tiebreak_probe_reproduces_cpu_vs_metal() -> None:
    mx = pytest.importorskip("mlx.core")
    out = run_affine_tiebreak_probe_mlx()
    assert out["streams"]["cpu"]["scale"] == -9.5625
    assert out["streams"]["cpu"]["code_col2"] == 4
    assert out["streams"]["cpu"]["code_col3"] == 8
    assert out["streams"]["cpu"]["output_col2"] == 38.25
    assert out["streams"]["cpu"]["output_col3"] == 0.0
    if mx.metal.is_available():
        assert out["cpu_vs_gpu_diverges"] is True
        assert out["streams"]["gpu"]["scale"] == -8.5
        assert out["streams"]["gpu"]["code_col2"] == 4
        assert out["streams"]["gpu"]["code_col3"] == 9
        assert out["streams"]["gpu"]["output_col2"] == 42.5
        assert out["streams"]["gpu"]["output_col3"] == 0.0
