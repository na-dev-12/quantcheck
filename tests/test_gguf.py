"""Tests for native GGUF v2/v3 zero-copy binary super-block scanner."""

from __future__ import annotations

import struct
from pathlib import Path

import numpy as np

from quantcheck.gguf import audit_gguf_weights
from quantcheck.weights import audit_weights


def _pack_gguf_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def _write_synthetic_gguf(path: Path, tensors: list[tuple[str, list[int], int, bytes]], arch: str = "qwen3") -> None:
    """Write a valid GGUF v3 binary file with metadata and aligned tensor payloads."""
    buf = bytearray()
    buf.extend(b"GGUF")
    # version=3, n_tensors, n_kv=2
    buf.extend(struct.pack("<IQQ", 3, len(tensors), 2))
    # KV 1: general.architecture (type 8 = STRING)
    buf.extend(_pack_gguf_str("general.architecture"))
    buf.extend(struct.pack("<I", 8))
    buf.extend(_pack_gguf_str(arch))
    # KV 2: general.alignment (type 4 = UINT32)
    buf.extend(_pack_gguf_str("general.alignment"))
    buf.extend(struct.pack("<II", 4, 32))

    # Compute relative tensor offsets (aligned to 32 bytes)
    payload = bytearray()
    offsets: list[int] = []
    for _name, _dims, _gtype, data in tensors:
        rem = len(payload) % 32
        if rem:
            payload.extend(b"\x00" * (32 - rem))
        offsets.append(len(payload))
        payload.extend(data)

    for (name, dims, gtype, _data), off in zip(tensors, offsets):
        buf.extend(_pack_gguf_str(name))
        buf.extend(struct.pack("<I", len(dims)))
        for d in dims:
            buf.extend(struct.pack("<Q", d))
        buf.extend(struct.pack("<IQ", gtype, off))

    rem = len(buf) % 32
    if rem:
        buf.extend(b"\x00" * (32 - rem))
    buf.extend(payload)
    path.write_bytes(bytes(buf))


def _make_q4_k_blocks(n_blocks: int, d_u16: int = 0x3C00, dmin_u16: int = 0x3800) -> bytearray:
    # Q4_K: 144 bytes per 256-elem block; FP16 d at [0:2], FP16 dmin at [2:4]
    blk = bytearray(144)
    struct.pack_into("<HH", blk, 0, d_u16, dmin_u16)
    blk[4:] = bytes([0x5A] * 140)
    return bytearray(bytes(blk) * n_blocks)


def _make_q8_0_blocks(n_blocks: int, d_u16: int = 0x3C00) -> bytearray:
    # Q8_0: 34 bytes per 32-elem block; FP16 d at [0:2]
    blk = bytearray(34)
    struct.pack_into("<H", blk, 0, d_u16)
    blk[2:] = bytes([0x11] * 32)
    return bytearray(bytes(blk) * n_blocks)


def test_clean_gguf_v3_passes_via_weights_dispatch(tmp_path: Path) -> None:
    p = tmp_path / "clean-Q4_K_M.gguf"
    q4k = bytes(_make_q4_k_blocks(4))
    q80 = bytes(_make_q8_0_blocks(8))
    f16_norm = np.array([1.0] * 32, dtype="<f2").tobytes()
    _write_synthetic_gguf(
        p,
        [
            ("blk.0.attn_output.weight", [256, 4], 12, q4k),  # Q4_K
            ("token_embd.weight", [32, 8], 8, q80),           # Q8_0
            ("output_norm.weight", [32], 1, f16_norm),        # F16
        ],
    )
    res = audit_weights(p)
    assert res["format"] == "gguf"
    assert res["status"] == "PASS"
    assert res["summary"]["tensor_count"] == 3
    assert res["summary"]["nonfinite_total"] == 0
    assert res["summary"]["checked_quant_blocks"] == 12
    assert res["shards"][0]["architecture"] == "qwen3"


def test_planted_gguf_nan_d_and_inf_dmin_fails(tmp_path: Path) -> None:
    p = tmp_path / "corrupt-Q4_K_M.gguf"
    q4k = _make_q4_k_blocks(4)
    # Corrupt block 1 d -> FP16 NaN (0x7E00), block 2 dmin -> FP16 +Inf (0x7C00), block 3 d -> FP16 -Inf (0xFC00)
    struct.pack_into("<H", q4k, 1 * 144 + 0, 0x7E00)
    struct.pack_into("<H", q4k, 2 * 144 + 2, 0x7C00)
    struct.pack_into("<H", q4k, 3 * 144 + 0, 0xFC00)

    # Also test Q6_K where FP16 d sits at byte offset 208 (210-byte block!)
    q6k = bytearray(210 * 2)
    struct.pack_into("<H", q6k, 208, 0x3C00)           # block 0 finite d=1.0
    struct.pack_into("<H", q6k, 210 + 208, 0x7E00)     # block 1 NaN d at offset 208!

    _write_synthetic_gguf(
        p,
        [
            ("blk.12.attn_output.weight", [256, 4], 12, bytes(q4k)),
            ("output.weight", [256, 2], 14, bytes(q6k)),
        ],
    )
    res = audit_gguf_weights(p)
    assert res["status"] == "FAIL"
    assert res["experimental"] is True
    assert res["summary"]["nonfinite_total"] == 4
    assert res["summary"]["nan_total"] == 2
    assert res["summary"]["pos_inf_total"] == 1
    assert res["summary"]["neg_inf_total"] == 1
    assert res["nonfinite_detail"]["blk.12.attn_output.weight"]["ggml_type"] == "Q4_K"
    assert res["nonfinite_detail"]["output.weight"]["ggml_type"] == "Q6_K"


def test_gguf_q8_k_f32_scale_and_unknown_type_warning(tmp_path: Path) -> None:
    # Q8_K (type 15): 292 bytes/block, F32 d at offset 0
    q8k = bytearray(292 * 2)
    struct.pack_into("<f", q8k, 0, 1.5)
    struct.pack_into("<f", q8k, 292, float("nan"))
    p_bad = tmp_path / "q8k-bad.gguf"
    _write_synthetic_gguf(p_bad, [("blk.0.ffn_down.weight", [256, 2], 15, bytes(q8k))])
    res_bad = audit_gguf_weights(p_bad)
    assert res_bad["status"] == "FAIL"
    assert res_bad["summary"]["nan_total"] == 1
    assert res_bad["nonfinite_detail"]["blk.0.ffn_down.weight"]["ggml_type"] == "Q8_K"

    # Unknown ggml_type ID (999) must warn instead of silently claiming full PASS coverage
    p_unk = tmp_path / "unknown-type.gguf"
    _write_synthetic_gguf(
        p_unk,
        [
            ("blk.0.attn_output.weight", [256, 2], 12, bytes(_make_q4_k_blocks(2))),
            ("blk.0.custom.weight", [32], 999, b"\x00" * 32),
        ],
    )
    res_unk = audit_gguf_weights(p_unk)
    assert res_unk["status"] == "WARN"
    assert res_unk["summary"]["unknown_tensor_count"] == 1
