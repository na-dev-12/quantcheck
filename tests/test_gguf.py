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


def _write_synthetic_gguf(
    path: Path,
    tensors: list[tuple[str, list[int], int, bytes]],
    arch: str = "qwen3",
    version: int = 3,
) -> None:
    """Write a valid GGUF v2/v3 binary file with metadata and aligned tensor payloads."""
    buf = bytearray()
    buf.extend(b"GGUF")
    # version (2 or 3), n_tensors, n_kv=2
    buf.extend(struct.pack("<IQQ", version, len(tensors), 2))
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


def _iq1_m_block(bits: int) -> bytes:
    # Nonzero low bits are local scale data. They must not leak into d.
    words = [0x0ABC | (((bits >> shift) & 15) << 12) for shift in (0, 4, 8, 12)]
    return bytes(range(1, 49)) + struct.pack("<4H", *words)


def test_iq1_m_split_scale(tmp_path: Path) -> None:
    path = tmp_path / "iq1_m.gguf"
    name = "blk.8.attn_k.weight"

    def scan(*values: int, strict_zero: bool = False) -> dict:
        payload = b"".join(_iq1_m_block(bits) for bits in values)
        _write_synthetic_gguf(path, [(name, [256, len(values)], 29, payload)])
        return audit_gguf_weights(path, fail_on_zero_scales=strict_zero)

    clean = scan(0x1F17, 0xBC00)
    assert clean["status"] == "PASS"
    assert clean["summary"]["checked_quant_blocks"] == clean["summary"]["scale_elements"] == 2
    assert clean["summary"]["zero_scale_tensors"] == 0
    assert clean["summary"]["subnormal_scale_tensors"] == 0
    assert scan(0x8000)["status"] == "WARN"
    assert scan(0x0000, strict_zero=True)["status"] == "FAIL"

    bad = scan(0x1F17, 0x7F17, 0x7C10, 0x7C00, 0xFC00, 0x0010, 0x8000)
    assert bad["status"] == "FAIL"
    assert bad["nonfinite_detail"][name] == {
        "nonfinite": 4,
        "nan": 2,
        "pos_inf": 1,
        "neg_inf": 1,
        "size": 7,
        "ggml_type": "IQ1_M",
    }
    assert bad["zero_scale_detail"][name] == {"zero": 1, "size": 7, "ggml_type": "IQ1_M"}
    assert bad["subnormal_scale_detail"][name] == {"subnormal": 1, "size": 7, "ggml_type": "IQ1_M"}
    assert bad["summary"]["zero_scales"] == 1
    assert bad["summary"]["zero_scale_tensors"] == 1
    assert bad["summary"]["subnormal_scales"] == 1
    assert bad["summary"]["subnormal_scale_tensors"] == 1
    assert bad["summary"]["scale_elements"] == bad["summary"]["checked_quant_blocks"] == 7


def test_iq1_m_recovers_every_fp16_pattern() -> None:
    from quantcheck.gguf import _iq1_m_scales

    bits = np.arange(65536, dtype="<u2")
    blocks = np.random.default_rng(493).integers(0, 256, (len(bits), 56), dtype=np.uint8)
    words = blocks.view("<u2")[:, 24:]
    for i in range(4):
        words[:, i] = (words[:, i] & 0x0FFF) | (((bits >> (4 * i)) & 15) << 12)
    recovered = _iq1_m_scales(blocks)
    assert recovered.dtype.str == "<u2"
    np.testing.assert_array_equal(recovered, bits)


def test_iq1_m_across_chunk_boundary(tmp_path: Path, monkeypatch) -> None:
    from quantcheck import gguf

    monkeypatch.setattr(gguf, "_BLOCK_CHUNK", 2)
    # Three 56-byte blocks (168-byte payload): second and third straddle the chunk boundary.
    payload = b"".join(_iq1_m_block(bits) for bits in (0x3C00, 0x7C00, 0xFC00))
    assert len(payload) == 168
    for version in (2, 3):
        path = tmp_path / f"two_chunks_v{version}.gguf"
        _write_synthetic_gguf(path, [("x", [256, 3], 29, payload)], version=version)
        report = audit_gguf_weights(path)
        assert report["status"] == "FAIL"
        assert report["shards"][0]["gguf_version"] == version
        counts = report["summary"]
        assert counts["checked_quant_blocks"] == counts["scale_elements"] == 3
        assert counts["pos_inf_total"] == counts["neg_inf_total"] == 1


def test_known_layout_without_a_value_check_warns(tmp_path: Path, monkeypatch) -> None:
    from quantcheck.gguf import GGML_TYPES

    monkeypatch.setitem(GGML_TYPES, 999, ("TEST_ONLY", 32, 18, ()))
    path = tmp_path / "unscanned.gguf"
    _write_synthetic_gguf(
        path,
        [
            ("bf16", [1], 30, struct.pack("<H", 0x3F80)),
            ("f64", [1], 28, struct.pack("<d", 1.0)),
            ("x", [32], 999, bytes(18)),
        ],
    )
    report = audit_gguf_weights(path)
    assert report["status"] == "WARN"
    assert report["summary"]["unknown_tensor_count"] == 1
    assert report["unknown_tensors"][0]["ggml_type"] == 999


def test_gguf_bf16_and_f64_clean_and_nonfinite(tmp_path: Path) -> None:
    from quantcheck.cli import main

    clean_path = tmp_path / "scalars_clean.gguf"
    _write_synthetic_gguf(
        clean_path,
        [
            ("bf16", [2], 30, struct.pack("<2H", 0x3F80, 0xBF80)),
            ("f64", [2], 28, struct.pack("<2d", 1.0, -2.5)),
        ],
    )
    res_clean = audit_gguf_weights(clean_path)
    assert res_clean["status"] == "PASS"
    assert res_clean["summary"]["unknown_tensor_count"] == 0
    assert main(["weights", str(clean_path), "--strict"]) == 0

    bf16_nan = tmp_path / "bf16_nan.gguf"
    _write_synthetic_gguf(
        bf16_nan,
        [
            ("bf16", [2], 30, struct.pack("<2H", 0x3F80, 0x7FC0)),
            ("f64", [1], 28, struct.pack("<d", 1.0)),
        ],
    )
    res_bf16 = audit_gguf_weights(bf16_nan)
    assert res_bf16["status"] == "FAIL"
    assert res_bf16["summary"]["unknown_tensor_count"] == 0
    assert res_bf16["summary"]["nan_total"] == 1
    assert main(["weights", str(bf16_nan), "--strict"]) == 2

    f64_ninf = tmp_path / "f64_ninf.gguf"
    _write_synthetic_gguf(
        f64_ninf,
        [
            ("bf16", [1], 30, struct.pack("<H", 0x3F80)),
            ("f64", [2], 28, struct.pack("<2d", 1.0, float("-inf"))),
        ],
    )
    res_f64 = audit_gguf_weights(f64_ninf)
    assert res_f64["status"] == "FAIL"
    assert res_f64["summary"]["unknown_tensor_count"] == 0
    assert res_f64["summary"]["neg_inf_total"] == 1
    assert main(["weights", str(f64_ninf), "--strict"]) == 2


def test_gguf_subnormal_separated_from_zero_scale_warning(tmp_path: Path) -> None:
    from quantcheck.cli import main

    # Eight tensors containing ONLY finite FP16 subnormal scales (0x0001) — valid in GGUF.
    sub_block_iq2 = bytearray(66)
    struct.pack_into("<H", sub_block_iq2, 0, 0x0001)
    sub_tensors = [(f"blk.{i}.attn_q.weight", [256], 16, bytes(sub_block_iq2)) for i in range(8)]

    clean_path = tmp_path / "subnormals_only.gguf"
    _write_synthetic_gguf(clean_path, sub_tensors)
    clean = audit_gguf_weights(clean_path)
    assert clean["status"] == "PASS"
    assert clean["reasons"] == []
    assert clean["summary"]["zero_scales"] == 0
    assert clean["summary"]["zero_scale_tensors"] == 0
    assert clean["zero_scale_detail"] == {}
    assert clean["summary"]["subnormal_scales"] == 8
    assert clean["summary"]["subnormal_scale_tensors"] == 8
    assert len(clean["subnormal_scale_detail"]) == 8
    assert any("8 tensor(s)" in note for note in clean["info_notes"])
    assert main(["weights", str(clean_path), "--strict"]) == 0

    # Add one IQ1_M tensor with a single exact-zero scale (0x0000): warning must count ONLY 1 tensor, not 9.
    zero_path = tmp_path / "one_zero_eight_subnormals.gguf"
    _write_synthetic_gguf(
        zero_path,
        sub_tensors + [("blk.8.attn_k.weight", [256], 29, _iq1_m_block(0x0000))],
    )
    warn = audit_gguf_weights(zero_path)
    assert warn["status"] == "WARN"
    assert warn["summary"]["zero_scales"] == 1
    assert warn["summary"]["zero_scale_tensors"] == 1
    assert list(warn["zero_scale_detail"]) == ["blk.8.attn_k.weight"]
    assert warn["zero_scale_detail"]["blk.8.attn_k.weight"] == {"zero": 1, "size": 1, "ggml_type": "IQ1_M"}
    assert warn["summary"]["subnormal_scales"] == 8
    assert warn["summary"]["subnormal_scale_tensors"] == 8
    assert "blk.8.attn_k.weight" not in warn["subnormal_scale_detail"]
    assert any("1 exact-zero super-block scale(s) across 1 tensor(s)" in r for r in warn["reasons"])
    # Ordinary weights command exits 0 on WARN; --strict and --fail-on-zero-scales exit 2.
    assert main(["weights", str(zero_path)]) == 0
    assert main(["weights", str(zero_path), "--strict"]) == 2
    assert main(["weights", str(zero_path), "--fail-on-zero-scales"]) == 2


def test_gguf_q8_k_subnormal_separated_from_zero(tmp_path: Path) -> None:
    sub_pos = bytearray(292)
    struct.pack_into("<f", sub_pos, 0, 1e-40)   # positive finite F32 subnormal
    sub_neg = bytearray(292)
    struct.pack_into("<f", sub_neg, 0, -1e-40)  # negative finite F32 subnormal
    zero_pos = bytearray(292)
    struct.pack_into("<f", zero_pos, 0, 0.0)
    zero_neg = bytearray(292)
    struct.pack_into("<f", zero_neg, 0, -0.0)

    path = tmp_path / "q8k_sub_zero.gguf"
    _write_synthetic_gguf(
        path,
        [
            ("blk.0.ffn_down.weight", [256, 2], 15, bytes(sub_pos) + bytes(sub_neg)),
            ("blk.1.ffn_down.weight", [256, 2], 15, bytes(zero_pos) + bytes(zero_neg)),
        ],
    )
    res = audit_gguf_weights(path)
    assert res["status"] == "WARN"
    assert res["summary"]["zero_scales"] == 2
    assert res["summary"]["zero_scale_tensors"] == 1
    assert res["summary"]["subnormal_scales"] == 2
    assert res["summary"]["subnormal_scale_tensors"] == 1
    assert list(res["zero_scale_detail"]) == ["blk.1.ffn_down.weight"]
    assert list(res["subnormal_scale_detail"]) == ["blk.0.ffn_down.weight"]
    assert any("2 exact-zero super-block scale(s) across 1 tensor(s)" in r for r in res["reasons"])


def test_gguf_q4_k_two_field_and_invalid_alignment_and_empty_iq1_m(tmp_path: Path) -> None:
    import pytest

    # Q4_K (d and dmin): tensor 0 has subnormal dmin only, tensor 1 has exact-zero dmin only.
    sub_q4k = bytes(_make_q4_k_blocks(1, d_u16=0x3C00, dmin_u16=0x0001))
    zero_q4k = bytes(_make_q4_k_blocks(1, d_u16=0x3C00, dmin_u16=0x0000))
    p_q4k = tmp_path / "q4k_split.gguf"
    _write_synthetic_gguf(
        p_q4k,
        [
            ("blk.0.ffn_up.weight", [256], 12, sub_q4k),
            ("blk.1.ffn_up.weight", [256], 12, zero_q4k),
            ("blk.empty.weight", [256, 0], 29, b""),
        ],
    )
    res = audit_gguf_weights(p_q4k)
    assert res["status"] == "WARN"
    assert res["summary"]["zero_scales"] == 1
    assert res["summary"]["zero_scale_tensors"] == 1
    assert res["summary"]["subnormal_scales"] == 1
    assert res["summary"]["subnormal_scale_tensors"] == 1
    assert list(res["zero_scale_detail"]) == ["blk.1.ffn_up.weight"]
    assert list(res["subnormal_scale_detail"]) == ["blk.0.ffn_up.weight"]

    # Invalid general.alignment = 0 must fail cleanly with ValueError (not ZeroDivisionError).
    bad_align = tmp_path / "bad_align.gguf"
    buf = bytearray(b"GGUF")
    buf.extend(struct.pack("<IQQ", 3, 0, 1))
    buf.extend(_pack_gguf_str("general.alignment"))
    buf.extend(struct.pack("<II", 4, 0))
    bad_align.write_bytes(bytes(buf))
    with pytest.raises(ValueError, match="invalid GGUF alignment"):
        audit_gguf_weights(bad_align)


def test_gguf_modern_formats_tq_q1_q2_mxfp4_nvfp4_f8_and_integers(tmp_path: Path) -> None:
    from quantcheck.gate import render_markdown_scorecard, run_release_gate
    from quantcheck.gguf import _scan_f8_e4m3_u8, _scan_mxfp4_e8m0_u8, _scan_nvfp4_ue4m3_u8

    # Exhaustive 256-byte bit-pattern checks for F8_E4M3, MXFP4 E8M0, and NVFP4 UE4M3
    all_u8 = np.arange(256, dtype=np.uint8)
    assert _scan_f8_e4m3_u8(all_u8) == {"nan": 2, "pos_inf": 0, "neg_inf": 0, "nonfinite": 2, "zero": 2, "subnormal": 14}
    assert _scan_mxfp4_e8m0_u8(all_u8) == {"nan": 1, "pos_inf": 0, "neg_inf": 0, "nonfinite": 1, "zero": 0, "subnormal": 2}
    assert _scan_nvfp4_ue4m3_u8(all_u8) == {
        "nan": 2,
        "pos_inf": 0,
        "neg_inf": 0,
        "nonfinite": 2,
        "invalid_sign": 127,
        "zero": 1,
        "subnormal": 7,
    }

    def make_tail_fp16_block(blk_bytes: int, d_off: int, d_u16: int) -> bytes:
        b = bytearray(blk_bytes)
        struct.pack_into("<H", b, d_off, d_u16)
        return bytes(b)

    def make_mxfp4_block(e: int) -> bytes:
        return bytes([e]) + bytes([0x21] * 16)

    def make_nvfp4_block(scales: tuple[int, int, int, int]) -> bytes:
        return bytes(scales) + bytes([0x34] * 32)

    # Clean file combining TQ1_0, TQ2_0, PTQ1_0, Q1_0, Q2_0, MXFP4, NVFP4, F8_E4M3, and I8/I16/I32/I64
    clean_path = tmp_path / "modern_clean.gguf"
    _write_synthetic_gguf(
        clean_path,
        [
            ("tq1.weight", [256], 34, make_tail_fp16_block(54, 52, 0x3C00)),
            ("tq2.weight", [256], 35, make_tail_fp16_block(66, 64, 0x3C00)),
            ("ptq1.weight", [128], 143, make_tail_fp16_block(28, 26, 0x3C00)),
            ("q1.weight", [128], 41, make_tail_fp16_block(18, 0, 0x3C00)),
            ("q2.weight", [64], 42, make_tail_fp16_block(18, 0, 0x3C00)),
            ("mxfp4.weight", [32, 2], 39, make_mxfp4_block(0x7F) + make_mxfp4_block(0x01)),  # 0x01 subnormal = info only
            ("nvfp4.weight", [64], 40, make_nvfp4_block((0x38, 0x7E, 0x08, 0x01))),          # 0x01 subnormal = info only
            ("fp8.weight", [4], 43, bytes([0x38, 0x7E, 0xFE, 0x00])),
            ("i8.meta", [4], 24, bytes([1, 2, 3, 4])),
            ("i16.meta", [2], 25, struct.pack("<2h", -1, 2)),
            ("i32.meta", [2], 26, struct.pack("<2i", -10, 20)),
            ("i64.meta", [1], 27, struct.pack("<q", 42)),
        ],
    )
    res_clean = audit_gguf_weights(clean_path)
    assert res_clean["status"] == "PASS"
    assert res_clean["summary"]["unknown_tensor_count"] == 0
    assert res_clean["summary"]["nonfinite_total"] == 0
    assert res_clean["summary"]["invalid_scales"] == 0
    assert res_clean["summary"]["checked_quant_blocks"] == 8
    assert res_clean["summary"]["scale_elements"] == 11  # 5 FP16 + 2 MXFP4 + 4 NVFP4
    assert res_clean["summary"]["subnormal_scales"] == 2

    # Planted corruptions: NaN in TQ1_0, TQ2_0, PTQ1_0, Q1_0, Q2_0, MXFP4 (0xFF), F8_E4M3 (0x7F),
    # and NVFP4 (0x7F NaN + 0x80 invalid sign bit + 0x81 invalid sign bit + 0x00 zero scale).
    bad_path = tmp_path / "modern_corrupt.gguf"
    _write_synthetic_gguf(
        bad_path,
        [
            ("tq1.weight", [256], 34, make_tail_fp16_block(54, 52, 0x7E00)),
            ("tq2.weight", [256], 35, make_tail_fp16_block(66, 64, 0x7C00)),
            ("ptq1.weight", [128], 143, make_tail_fp16_block(28, 26, 0xFC00)),
            ("q1.weight", [128], 41, make_tail_fp16_block(18, 0, 0x7E00)),
            ("q2.weight", [64], 42, make_tail_fp16_block(18, 0, 0x7E00)),
            ("mxfp4.weight", [32], 39, make_mxfp4_block(0xFF)),
            ("nvfp4.weight", [64], 40, make_nvfp4_block((0x7F, 0x80, 0x81, 0x00))),
            ("fp8.weight", [2], 43, bytes([0x7F, 0x38])),
        ],
    )
    res_bad = audit_gguf_weights(bad_path)
    assert res_bad["status"] == "FAIL"
    assert res_bad["summary"]["nonfinite_total"] == 8
    assert res_bad["summary"]["nan_total"] == 6
    assert res_bad["summary"]["pos_inf_total"] == 1
    assert res_bad["summary"]["neg_inf_total"] == 1
    assert res_bad["summary"]["invalid_scales"] == 2
    assert res_bad["summary"]["invalid_scale_tensors"] == 1
    assert res_bad["invalid_scale_detail"]["nvfp4.weight"] == {
        "invalid_sign_scales": 2,
        "size": 4,
        "ggml_type": "NVFP4",
    }
    assert res_bad["summary"]["zero_scales"] == 1

    # NVFP4 sign-bit corruption ALONE (0 NaNs) must still FAIL and appear in gate Markdown scorecard
    sign_only = tmp_path / "nvfp4_sign_only.gguf"
    _write_synthetic_gguf(sign_only, [("nvfp4.weight", [64], 40, make_nvfp4_block((0x38, 0x90, 0x38, 0x38)))])
    rep = run_release_gate(sign_only, live_mlx=False)
    assert rep["overall_status"] == "FAIL"
    md = render_markdown_scorecard(rep)
    assert "1 invalid scales" in md


def test_gguf_multi_shard_duplicate_tensor_name_does_not_overwrite_detail(tmp_path: Path) -> None:
    d = tmp_path / "two_gguf"
    d.mkdir()
    _write_synthetic_gguf(d / "a.gguf", [("dup.weight", [32], 39, bytes([0xFF]) + bytes(16))])
    _write_synthetic_gguf(d / "b.gguf", [("dup.weight", [32], 39, bytes([0xFF]) + bytes(16))])
    res = audit_gguf_weights(d)
    assert res["status"] == "FAIL"
    assert res["summary"]["nonfinite_total"] == 2
    assert res["summary"]["nonfinite_tensors"] == 2
    assert set(res["nonfinite_detail"]) == {"dup.weight", "b.gguf:dup.weight"}


def test_gguf_modern_chunk_boundary_empty_and_three_duplicates(tmp_path: Path, monkeypatch) -> None:
    from quantcheck import gguf

    monkeypatch.setattr(gguf, "_BLOCK_CHUNK", 1)
    # 3 blocks crossing _BLOCK_CHUNK=1, empty tensors for MXFP4/NVFP4/F8_E4M3/TQ1_0,
    # plus 3 duplicate tensor names within a single malformed shard (consistent keys across detail dicts).
    mxfp4_3 = (bytes([0x7F]) + bytes(16)) + (bytes([0xFF]) + bytes(16)) + (bytes([0x00]) + bytes(16))
    nvfp4_2 = (bytes([0x38, 0x38, 0x38, 0x38]) + bytes(32)) + (bytes([0x7F, 0x80, 0x00, 0x01]) + bytes(32))
    fp8_5 = bytes([0x38, 0x38, 0x38, 0x38, 0xFF])  # 5 > elem_chunk=4
    p = tmp_path / "chunk_dup.gguf"
    _write_synthetic_gguf(
        p,
        [
            ("dup.w", [32, 3], 39, mxfp4_3),
            ("dup.w", [64, 2], 40, nvfp4_2),
            ("dup.w", [5], 43, fp8_5),
            ("empty.mxfp4", [32, 0], 39, b""),
            ("empty.nvfp4", [64, 0], 40, b""),
            ("empty.fp8", [0], 43, b""),
            ("empty.tq1", [256, 0], 34, b""),
        ],
    )
    res = audit_gguf_weights(p)
    assert res["status"] == "FAIL"
    assert res["summary"]["nonfinite_total"] == 3
    assert res["summary"]["nonfinite_tensors"] == 3
    assert set(res["nonfinite_detail"]) == {"dup.w", "chunk_dup.gguf:dup.w", "chunk_dup.gguf:dup.w#2"}
    # The 2nd duplicate ("chunk_dup.gguf:dup.w") must use the exact same key in invalid/zero/subnormal detail dicts!
    assert list(res["invalid_scale_detail"]) == ["chunk_dup.gguf:dup.w"]
    assert list(res["zero_scale_detail"]) == ["chunk_dup.gguf:dup.w"]
    assert set(res["subnormal_scale_detail"]) == {"dup.w", "chunk_dup.gguf:dup.w"}


def test_gguf_f32_nan_and_inf_fail(tmp_path: Path) -> None:
    clean = np.array([1.0, 0.5, -0.25, 2.0], dtype="<f4")
    p = tmp_path / "clean_f32.gguf"
    _write_synthetic_gguf(p, [("norm.weight", [4], 0, clean.tobytes())])
    assert audit_gguf_weights(p)["status"] == "PASS"

    for bad, key in ((np.nan, "nan_total"), (np.inf, "pos_inf_total"), (-np.inf, "neg_inf_total")):
        vals = clean.copy()
        vals[2] = bad
        p = tmp_path / f"{key}.gguf"
        _write_synthetic_gguf(p, [("norm.weight", [4], 0, vals.tobytes())])
        res = audit_gguf_weights(p)
        assert res["status"] == "FAIL", key
        assert res["summary"]["nonfinite_total"] == 1, key
        assert res["summary"][key] == 1, key


def test_gguf_with_nothing_to_check_does_not_pass(tmp_path: Path) -> None:
    ints = tmp_path / "ints.gguf"
    _write_synthetic_gguf(ints, [("tok.ids", [4], 26, struct.pack("<4i", 1, 2, 3, 4))])
    res = audit_gguf_weights(ints)
    assert res["status"] == "WARN"
    assert res["summary"]["scanned_tensors"] == 0
    assert any("no values were checked" in r for r in res["reasons"])

    empty = tmp_path / "empty.gguf"
    _write_synthetic_gguf(empty, [])
    res = audit_gguf_weights(empty)
    assert res["status"] == "WARN"
    assert res["summary"]["tensor_count"] == 0
    assert any("no values were checked" in r for r in res["reasons"])

    floats = tmp_path / "floats.gguf"
    _write_synthetic_gguf(floats, [("norm.weight", [2], 0, struct.pack("<2f", 0.5, 0.25))])
    res = audit_gguf_weights(floats)
    assert res["status"] == "PASS"
    assert res["summary"]["scanned_tensors"] == 1


def test_gguf_absurd_length_field_is_a_clear_error(tmp_path: Path) -> None:
    import pytest

    from quantcheck.cli import main

    # One tensor whose name claims to be 2**60 bytes long.
    bad = tmp_path / "hugestr.gguf"
    bad.write_bytes(b"GGUF" + struct.pack("<IQQ", 3, 1, 0) + struct.pack("<Q", 1 << 60) + b"abc")
    with pytest.raises(ValueError, match="Unexpected EOF reading GGUF header"):
        audit_gguf_weights(bad)

    out = tmp_path / "out.json"
    assert main(["weights", str(bad), "--json-out", str(out)]) == 2
    import json

    assert json.loads(out.read_text(encoding="utf-8"))["status"] == "ERROR"
