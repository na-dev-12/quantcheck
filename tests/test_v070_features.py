"""Tests for v0.7.0 capabilities: remote HTTP 206 GGUF scanner, zero-scale MoE pattern analysis, and config.json contract verifier."""

from __future__ import annotations

import json
import struct
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from quantcheck.html_report import render_html_report
from quantcheck.remote import audit_remote_gguf, audit_remote_safetensors
from quantcheck.sweep import render_sweep_markdown, run_sweep
from quantcheck.weights import audit_weights


def _pack_gguf_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def _build_gguf_bytes(
    tensors: list[tuple[str, list[int], int, bytes]],
    *,
    arch: str = "qwen3",
    version: int = 3,
    alignment: int = 32,
    extra_kv: list[tuple[str, int, bytes]] | None = None,
    raw_offsets: list[int] | None = None,
) -> bytes:
    kv_entries: list[tuple[str, int, bytes]] = [
        ("general.architecture", 8, _pack_gguf_str(arch)),
        ("general.alignment", 4, struct.pack("<I", alignment)),
    ]
    if extra_kv:
        kv_entries.extend(extra_kv)

    buf = bytearray()
    buf.extend(b"GGUF")
    buf.extend(struct.pack("<IQQ", version, len(tensors), len(kv_entries)))
    for k, vtype, vbytes in kv_entries:
        buf.extend(_pack_gguf_str(k))
        buf.extend(struct.pack("<I", vtype))
        buf.extend(vbytes)

    payload = bytearray()
    offsets: list[int] = []
    for idx, (_name, _dims, _gtype, data) in enumerate(tensors):
        rem = len(payload) % alignment
        if rem:
            payload.extend(b"\x00" * (alignment - rem))
        offsets.append(raw_offsets[idx] if raw_offsets is not None else len(payload))
        payload.extend(data)

    for (name, dims, gtype, _data), off in zip(tensors, offsets):
        buf.extend(_pack_gguf_str(name))
        buf.extend(struct.pack("<I", len(dims)))
        for d in dims:
            buf.extend(struct.pack("<Q", d))
        buf.extend(struct.pack("<IQ", gtype, off))

    rem = len(buf) % alignment
    if rem:
        buf.extend(b"\x00" * (alignment - rem))
    buf.extend(payload)
    return bytes(buf)


def _write_st(path: Path, tensors: dict[str, tuple[str, list[int], bytes]], metadata: dict[str, str] | None = None) -> None:
    header: dict[str, object] = {}
    if metadata is not None:
        header["__metadata__"] = metadata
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


def _make_raw_st(tensors: dict[str, tuple[str, list[int], bytes]]) -> bytes:
    header: dict[str, object] = {}
    payload = bytearray()
    for name, (dtype, shape, raw) in tensors.items():
        lo = len(payload)
        payload.extend(raw)
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [lo, len(payload)]}
    hb = json.dumps(header, separators=(",", ":")).encode("utf-8")
    return struct.pack("<Q", len(hb)) + hb + bytes(payload)


def _make_q4_k(n_blocks: int, d_u16: int = 0x3C00, dmin_u16: int = 0x3800) -> bytearray:
    blk = bytearray(144)
    struct.pack_into("<HH", blk, 0, d_u16, dmin_u16)
    return bytearray(bytes(blk) * n_blocks)


def _iq1_m_block(bits: int) -> bytes:
    words = [0x0ABC | (((bits >> shift) & 15) << 12) for shift in (0, 4, 8, 12)]
    return bytes(range(1, 49)) + struct.pack("<4H", *words)


class _StrictRangeServer(BaseHTTPRequestHandler):
    files: dict[str, bytes] = {}
    etags: dict[str, str] = {}
    seen_if_match: list[str | None] = []
    fail_if_match_on_req: int = -1
    req_count: int = 0

    def do_GET(self) -> None:  # noqa: N802
        self.__class__.req_count += 1
        self.__class__.seen_if_match.append(self.headers.get("If-Match"))
        data = self.files.get(self.path)
        if data is None:
            self.send_response(404)
            self.end_headers()
            return
        cur_etag = self.etags.get(self.path, f'"etag-{len(data)}"')
        if self.fail_if_match_on_req > 0 and self.__class__.req_count >= self.fail_if_match_on_req:
            if self.headers.get("If-Match"):
                self.send_response(412)
                self.end_headers()
                return
        rng = self.headers.get("Range")
        if rng and rng.startswith("bytes="):
            lo_s, hi_s = rng[len("bytes=") :].split("-", 1)
            lo = int(lo_s)
            hi = int(hi_s) if hi_s else len(data) - 1
            chunk = data[lo : hi + 1]
            self.send_response(206)
            self.send_header("ETag", cur_etag)
            self.send_header("Content-Range", f"bytes {lo}-{hi}/{len(data)}")
            self.send_header("Content-Length", str(len(chunk)))
            self.end_headers()
            self.wfile.write(chunk)
        else:
            self.send_response(200)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    def log_message(self, fmt: str, *args: object) -> None:
        return


# ---------------------------------------------------------------------------
# 1. Remote HTTP-206 GGUF Header + Block-Scale Auditor tests
# ---------------------------------------------------------------------------


def test_remote_gguf_strided_scan_skips_body_sends_if_match_and_catches_tail_nan() -> None:
    # Large Q4_K tensor: 4000 blocks (576 KB) > max_full_tensor_bytes (4 KB) -> strided head+tail sample!
    big_clean = _make_q4_k(4000)
    big_tail_nan = bytearray(big_clean)
    # Plant NaN in the very last block's FP16 d scale
    struct.pack_into("<H", big_tail_nan, 3999 * 144, 0x7E00)

    # Also test MXFP4, NVFP4, IQ1_M, Q6_K, F16 norm, and skipping a large scalar array in metadata
    skip_scores_arr = struct.pack("<IQ", 6, 128) + struct.pack("<128f", *([1.0] * 128))  # 128 F32 scores (> 64 -> skipped!)
    small_norm = np.ones(16, dtype="<f2").tobytes()
    mxfp4_ok = bytes([0x7F]) + bytes(16)
    nvfp4_ok = bytes([0x38, 0x40, 0x38, 0x38]) + bytes(32)
    iq1m_ok = _iq1_m_block(0x3C00)
    q6k_ok = bytearray(210)
    struct.pack_into("<H", q6k_ok, 208, 0x3C00)

    clean_blob = _build_gguf_bytes(
        [
            ("blk.0.attn_norm.weight", [16], 1, small_norm),
            ("blk.0.ffn_down.weight", [256, 4000], 12, bytes(big_clean)),
            ("blk.0.mxfp4.weight", [32], 39, mxfp4_ok),
            ("blk.0.nvfp4.weight", [64], 40, nvfp4_ok),
            ("blk.0.iq1m.weight", [256], 29, iq1m_ok),
            ("blk.0.q6k.weight", [256], 14, bytes(q6k_ok)),
        ],
        arch="qwen35moe",
        extra_kv=[("tokenizer.ggml.scores", 9, skip_scores_arr)],
    )
    nan_blob = _build_gguf_bytes(
        [
            ("blk.0.attn_norm.weight", [16], 1, small_norm),
            ("blk.0.ffn_down.weight", [256, 4000], 12, bytes(big_tail_nan)),
        ],
        arch="qwen35moe",
    )
    nvfp4_bad_blob = _build_gguf_bytes(
        [
            ("blk.0.nvfp4.weight", [64], 40, bytes([0x38, 0x85, 0x38, 0x38]) + bytes(32)),
        ],
        arch="qwen35moe",
    )

    _StrictRangeServer.files = {
        "/clean.gguf": clean_blob,
        "/tail_nan.gguf": nan_blob,
        "/nvfp4_sign.gguf": nvfp4_bad_blob,
    }
    _StrictRangeServer.etags = {}
    _StrictRangeServer.seen_if_match = []
    _StrictRangeServer.fail_if_match_on_req = -1
    _StrictRangeServer.req_count = 0

    server = ThreadingHTTPServer(("127.0.0.1", 0), _StrictRangeServer)
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        res = audit_remote_gguf(
            f"http://127.0.0.1:{port}/clean.gguf",
            max_full_tensor_bytes=4096,
            max_sample_bytes_per_window=2048,
            workers=2,
        )
        assert res["format"] == "gguf_remote"
        assert res["status"] == "PASS_PARTIAL"
        assert res["coverage"] == "PARTIAL_HEADER_NORMS_AND_STRIDED_BLOCK_SCALES"
        assert res["object_identity_verified"] is True
        assert res["summary"]["architecture"] == "qwen35moe"
        assert res["summary"]["tensors_sampled"] == 1
        assert res["summary"]["tensors_fully_scanned"] == 5
        assert res["summary"]["checked_quant_blocks"] < res["summary"]["total_quant_blocks"]
        assert res["summary"]["downloaded_fraction"] < 0.25
        # Subsequent HTTP 206 requests MUST have carried If-Match pinning the strong ETag!
        assert any(im == f'"etag-{len(clean_blob)}"' for im in _StrictRangeServer.seen_if_match[1:])

        # Tail NaN inside huge strided tensor must be caught!
        res_nan = audit_remote_gguf(
            f"http://127.0.0.1:{port}/tail_nan.gguf",
            max_full_tensor_bytes=4096,
            max_sample_bytes_per_window=2048,
        )
        assert res_nan["status"] == "FAIL"
        assert res_nan["summary"]["nan_total"] == 1
        assert "blk.0.ffn_down.weight" in res_nan["nonfinite_detail"]

        # NVFP4 negative sign-bit scale caught via audit_weights dispatch!
        res_nv = audit_weights(f"http://127.0.0.1:{port}/nvfp4_sign.gguf")
        assert res_nv["format"] == "gguf_remote"
        assert res_nv["status"] == "FAIL"
        assert res_nv["summary"]["invalid_scales"] == 1

        # HTTP 412 Precondition Failed on If-Match mid-scan raises RuntimeError
        _StrictRangeServer.req_count = 0
        _StrictRangeServer.fail_if_match_on_req = 2
        with pytest.raises(RuntimeError, match="412 Precondition Failed"):
            audit_remote_gguf(f"http://127.0.0.1:{port}/clean.gguf")
    finally:
        server.shutdown()
        server.server_close()


def test_remote_gguf_layout_alignment_overlap_and_hf_auto_discovery(monkeypatch: pytest.MonkeyPatch) -> None:
    import quantcheck.remote as remote_mod

    q4k = bytes(_make_q4_k(2))
    # Overlapping tensor offsets (both at offset 0!) + out-of-bounds eos_token_id
    toks_arr = struct.pack("<IQ", 8, 2) + _pack_gguf_str("a") + _pack_gguf_str("b")
    bad_layout_blob = _build_gguf_bytes(
        [
            ("blk.0.a.weight", [256, 2], 12, q4k),
            ("blk.0.b.weight", [256, 2], 12, q4k),
        ],
        raw_offsets=[0, 0],
        extra_kv=[
            ("tokenizer.ggml.tokens", 9, toks_arr),
            ("tokenizer.ggml.eos_token_id", 4, struct.pack("<I", 99)),
        ],
    )
    clean_gguf = _build_gguf_bytes([("blk.0.w.weight", [256, 2], 12, q4k)], arch="llama")

    _StrictRangeServer.files = {
        "/bad_overlap.gguf": bad_layout_blob,
        "/api/models/org/gguf-only/revision/abc123": json.dumps(
            {
                "siblings": [
                    {"rfilename": "mmproj-BF16.gguf"},
                    {"rfilename": "model-Q4_K_M.gguf"},
                    {"rfilename": "model-Q8_0.gguf"},
                ]
            }
        ).encode("utf-8"),
        "/org/gguf-only/resolve/abc123/model-Q4_K_M.gguf": clean_gguf,
    }
    _StrictRangeServer.etags = {}
    _StrictRangeServer.fail_if_match_on_req = -1
    _StrictRangeServer.req_count = 0

    server = ThreadingHTTPServer(("127.0.0.1", 0), _StrictRangeServer)
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    monkeypatch.setattr(remote_mod, "_HF_BASE_URL", f"http://127.0.0.1:{port}")
    try:
        bad_res = audit_remote_gguf(f"http://127.0.0.1:{port}/bad_overlap.gguf")
        assert bad_res["status"] == "FAIL"
        assert any("overlapping GGUF tensor spans" in e for e in bad_res["layout_errors"])
        assert any("eos_token_id=99 out of bounds" in m for m in bad_res["gguf_metadata"]["metadata_issues"])

        # Bare hf://org/gguf-only@abc123 falls back from 404 safetensors to auto-discovered Q4_K_M GGUF!
        auto_res = audit_weights("hf://org/gguf-only@abc123")
        assert auto_res["format"] == "gguf_remote"
        assert auto_res["status"] == "PASS_PARTIAL"
        assert auto_res["auto_selected_file"] == "model-Q4_K_M.gguf"

        # Works inside quantcheck sweep + HTML report!
        sw = run_sweep(["hf://org/gguf-only@abc123"], workers=1)
        assert sw["summary"]["remote_targets"] == 1
        md = render_sweep_markdown(sw)
        assert "gguf_remote" in md
        hdoc = render_html_report(sw)
        assert "GGUF Remote" in hdoc
        wdoc = render_html_report(auto_res)
        assert "Quant Blocks" in wdoc
    finally:
        server.shutdown()
        server.server_close()


# ---------------------------------------------------------------------------
# 2. Row-structured dead-neuron vs. quantizer-corruption MoE tests
# ---------------------------------------------------------------------------


def test_zero_scale_forensics_distinguishes_dead_rows_down_cols_symmetry_and_cross_layer_shifts(tmp_path: Path) -> None:
    # Build an NVFP4 MoE fixture across layers 8, 9, 20, 21 (+12 shift!):
    # - Expert 25 gate_proj & up_proj [32, 8]: exact same 16 rows [0..15] all zero -> whole zero rows!
    # - Expert 25 down_proj [16, 2]: column 0 all zero (corresponding to dead 16-neuron block 0!) -> whole zero col!
    tensors: dict[str, tuple[str, list[int], bytes]] = {}
    for layer in (8, 9, 20, 21):
        gate = np.full((32, 8), 0x38, dtype=np.uint8)
        up = np.full((32, 8), 0x38, dtype=np.uint8)
        down = np.full((16, 2), 0x38, dtype=np.uint8)
        # Layers (8, 20) share 16 dead rows [0..15]; layers (9, 21) share 18 dead rows [0..17]
        n_dead = 16 if layer in (8, 20) else 18
        gate[:n_dead, :] = 0x00
        up[:n_dead, :] = 0x00
        down[:, 0] = 0x00  # whole zero column!
        for proj, arr in (("gate_proj", gate), ("up_proj", up), ("down_proj", down)):
            p = f"model.layers.{layer}.mlp.experts.25.{proj}"
            tensors[f"{p}.weight_scale"] = ("F8_E4M3", list(arr.shape), arr.tobytes())
            tensors[f"{p}.weight_scale_2"] = ("F32", [], struct.pack("<f", 1.0))

    d_struct = tmp_path / "moe_structured"
    d_struct.mkdir()
    (d_struct / "config.json").write_text(json.dumps({"quantization_config": {"quant_method": "nvfp4"}}), encoding="utf-8")
    _write_st(d_struct / "model.safetensors", tensors)

    res = audit_weights(d_struct)
    assert res["status"] == "WARN"
    zsf = res["zero_scale_forensics"]
    assert zsf is not None
    assert zsf["diagnosis"] == "STRUCTURED_DEAD_NEURONS"
    assert zsf["partial_zero_blocks"] == 0
    assert zsf["whole_zero_rows"] == 2 * (16 + 18 + 16 + 18)  # 136 whole rows across gate/up
    assert zsf["whole_zero_cols"] == 4  # 1 whole col per layer in down_proj
    assert zsf["structured_zero_share"] == 1.0

    moe = zsf["moe_summary"]
    assert moe["symmetric_gate_up_pairs"] == 4
    assert moe["symmetric_gate_up_exact_index_pairs"] == 4
    assert moe["asymmetric_gate_up_pairs"] == 0
    assert len(moe["identical_cross_layer_groups"]) == 2
    assert len(moe["identical_cross_layer_exact_index_groups"]) == 2
    assert moe["cross_layer_shift_runs"] == [
        {"source_layers": [8, 9], "target_layers": [20, 21], "layer_shift": 12, "length": 2}
    ]

    # Verify HTML report renders the zero-scale card cleanly
    hdoc = render_html_report(res)
    assert "Row-Structured Zero-Scale" in hdoc
    assert "STRUCTURED_DEAD_NEURONS" in hdoc
    assert "L8..9 == L20..21 (+12)" in hdoc

    # Now plant ONE isolated partial zero block inside an active row -> SUSPICIOUS_PARTIAL_UNDERFLOW!
    d_partial = tmp_path / "partial_underflow"
    d_partial.mkdir()
    (d_partial / "config.json").write_text(json.dumps({"quantization_config": {"quant_method": "nvfp4"}}), encoding="utf-8")
    corrupt = np.full((32, 8), 0x38, dtype=np.uint8)
    corrupt[5, 3] = 0x00  # single isolated zero block inside an active row!
    _write_st(
        d_partial / "model.safetensors",
        {
            "model.layers.0.mlp.experts.1.gate_proj.weight_scale": ("F8_E4M3", [32, 8], corrupt.tobytes()),
            "model.layers.0.mlp.experts.1.gate_proj.weight_scale_2": ("F32", [], struct.pack("<f", 1.0)),
        },
    )
    res_p = audit_weights(d_partial)
    assert res_p["status"] == "WARN"
    zsf_p = res_p["zero_scale_forensics"]
    assert zsf_p["diagnosis"] == "SUSPICIOUS_PARTIAL_UNDERFLOW"
    assert zsf_p["whole_zero_rows"] == 0
    assert zsf_p["whole_zero_cols"] == 0
    assert zsf_p["partial_zero_blocks"] == 1
    assert zsf_p["partial_zero_rows"] == 1


# ---------------------------------------------------------------------------
# 3. config.json <-> Safetensors Quantization Contract Verifier tests
# ---------------------------------------------------------------------------


def test_config_contract_catches_missing_scales_ratio_mismatches_and_ignore_lies(tmp_path: Path) -> None:
    # A. FP8 missing weight_scale_inv + weight_block_size ratio mismatch + ignored module quantized!
    d_fp8 = tmp_path / "bad_fp8_contract"
    d_fp8.mkdir()
    (d_fp8 / "config.json").write_text(
        json.dumps(
            {
                "quantization_config": {
                    "quant_method": "fp8",
                    "fmt": "e4m3",
                    "weight_block_size": [128, 128],
                    "modules_to_not_convert": ["lm_head"],
                    "kv_cache_scheme": {"dynamic": False, "num_bits": 8, "type": "float"},
                }
            }
        ),
        encoding="utf-8",
    )
    _write_st(
        d_fp8 / "model.safetensors",
        {
            # Missing companion scale!
            "model.layers.0.mlp.gate_proj.weight": ("F8_E4M3", [128, 256], bytes([0x38] * (128 * 256))),
            # Wrong scale shape: [128, 256] with [128, 128] expects [1, 2], NOT [2, 2]!
            "model.layers.0.mlp.up_proj.weight": ("F8_E4M3", [128, 256], bytes([0x38] * (128 * 256))),
            "model.layers.0.mlp.up_proj.weight_scale_inv": ("F32", [2, 2], struct.pack("<4f", 1.0, 1.0, 1.0, 1.0)),
            # Ignored module lm_head is actually quantized FP8!
            "lm_head.weight": ("F8_E4M3", [128, 128], bytes([0x38] * (128 * 128))),
            "lm_head.weight_scale_inv": ("F32", [1, 1], struct.pack("<f", 1.0)),
        },
    )
    res_fp8 = audit_weights(d_fp8)
    assert res_fp8["status"] == "FAIL"
    kinds = {i["kind"] for i in res_fp8["config_contract_issues"]}
    assert "missing_scale_tensor" in kinds
    assert "block_size_ratio_mismatch" in kinds
    assert "ignored_module_is_quantized" in kinds
    assert "missing_kv_cache_scales" in kinds
    assert "Quantization Contract Issues" in render_html_report(res_fp8)

    # B. NVFP4 missing global scale + wrong block-size ratio (expects 16 weights = 8 U8 bytes per scale)
    d_nv = tmp_path / "bad_nvfp4_contract"
    d_nv.mkdir()
    (d_nv / "config.json").write_text(
        json.dumps(
            {
                "quantization_config": {
                    "quant_method": "modelopt",
                    "quant_algo": "NVFP4",
                    "config_groups": {
                        "g0": {
                            "weights": {"type": "float", "num_bits": 4, "group_size": 16},
                            "targets": ["model.layers.0.mlp.unquantized_target"],
                        }
                    },
                }
            }
        ),
        encoding="utf-8",
    )
    _write_st(
        d_nv / "model.safetensors",
        {
            # Missing weight_scale_2 / weight_global_scale!
            "model.layers.0.mlp.a.weight": ("U8", [4, 16], bytes([0x22] * 64)),
            "model.layers.0.mlp.a.weight_scale": ("F8_E4M3", [4, 2], bytes([0x38] * 8)),
            # Ratio mismatch: U8 [4, 16] = 32 logical cols -> expects scale [4, 2], NOT [4, 4]!
            "model.layers.0.mlp.b.weight": ("U8", [4, 16], bytes([0x22] * 64)),
            "model.layers.0.mlp.b.weight_scale": ("F8_E4M3", [4, 4], bytes([0x38] * 16)),
            "model.layers.0.mlp.b.weight_scale_2": ("F32", [], struct.pack("<f", 1.0)),
            # Explicitly targeted module left BF16!
            "model.layers.0.mlp.unquantized_target.weight": ("BF16", [4, 4], struct.pack("<16H", *([0x3F80] * 16))),
        },
    )
    res_nv = audit_weights(d_nv)
    assert res_nv["status"] == "FAIL"
    nv_kinds = {i["kind"] for i in res_nv["config_contract_issues"]}
    assert "missing_nvfp4_global_scale" in nv_kinds
    assert "block_size_ratio_mismatch" in nv_kinds
    assert "targeted_module_not_quantized" in nv_kinds

    # C. AMD Quark global_quant_config MXFP4: valid layout passes with 0 contract issues; wrong ratio fails!
    d_quark = tmp_path / "amd_quark_mxfp4"
    d_quark.mkdir()
    quark_cfg = {
        "quantization_config": {
            "global_quant_config": {
                "weight": {"dtype": "fp4", "group_size": 32, "scale_format": "e8m0"},
            },
            "exclude": ["lm_head"],
        }
    }
    (d_quark / "config.json").write_text(json.dumps(quark_cfg), encoding="utf-8")
    _write_st(
        d_quark / "model.safetensors",
        {
            # U8 [4, 32] = 64 FP4 weights -> 64/32 = 2 E8M0 scales per row
            "model.layers.0.mlp.w1.weight": ("U8", [4, 32], bytes([0x11] * 128)),
            "model.layers.0.mlp.w1.weight_scale": ("U8", [4, 2], bytes([0x7F] * 8)),
            "lm_head.weight": ("BF16", [4, 4], struct.pack("<16H", *([0x3F80] * 16))),
        },
    )
    res_q = audit_weights(d_quark)
    assert res_q["status"] == "PASS"
    assert res_q["config_contract_issues"] == []
    assert res_q["summary"]["inferred_scale_formats"] == {"U8": "F8_E8M0"}

    # C2. compressed-tensors `ignore` container names match exact modules only (not quantized child projections),
    #     while an exact match on a quantized child projection STILL triggers ignored_module_is_quantized!
    d_ct = tmp_path / "ct_exact_ignore"
    d_ct.mkdir()
    (d_ct / "config.json").write_text(
        json.dumps(
            {
                "quantization_config": {
                    "quant_method": "compressed-tensors",
                    "ignore": [
                        "model.layers.0.linear_attn",
                        "model.layers.0.linear_attn.in_proj_a",
                    ],
                    "config_groups": {
                        "group_0": {
                            "format": "float-quantized",
                            "weights": {"type": "float", "num_bits": 8},
                            "targets": ["re:.*linear_attn\\.in_proj_qkv$"],
                        }
                    },
                }
            }
        ),
        encoding="utf-8",
    )
    _write_st(
        d_ct / "model.safetensors",
        {
            "model.layers.0.linear_attn.in_proj_a.weight": ("BF16", [4, 4], struct.pack("<16H", *([0x3F80] * 16))),
            "model.layers.0.linear_attn.in_proj_qkv.weight": ("F8_E4M3", [4, 4], bytes([0x38] * 16)),
            "model.layers.0.linear_attn.in_proj_qkv.weight_scale": ("F32", [1], struct.pack("<f", 1.0)),
        },
    )
    res_ct = audit_weights(d_ct)
    assert res_ct["status"] == "PASS"
    assert res_ct["config_contract_issues"] == []

    # D. Remote safetensors also runs config contract verification!
    bad_mlx_st = _make_raw_st(
        {
            # MLX group_size=64, bits=4: U32 [4, 8] expects scales [4, 1], NOT [4, 2]!
            "layer.weight": ("U32", [4, 8], bytes([0x12] * 128)),
            "layer.scales": ("BF16", [4, 2], struct.pack("<8H", *([0x3F80] * 8))),
        }
    )
    bad_mlx_cfg = json.dumps({"quantization": {"bits": 4, "group_size": 64}}).encode("utf-8")

    _StrictRangeServer.files = {
        "/org/bad-mlx/resolve/main/config.json": bad_mlx_cfg,
        "/org/bad-mlx/resolve/main/model.safetensors": bad_mlx_st,
    }
    _StrictRangeServer.fail_if_match_on_req = -1
    server = ThreadingHTTPServer(("127.0.0.1", 0), _StrictRangeServer)
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    import quantcheck.remote as remote_mod

    old_base = remote_mod._HF_BASE_URL
    remote_mod._HF_BASE_URL = f"http://127.0.0.1:{port}"
    try:
        r_mlx = audit_remote_safetensors("hf://org/bad-mlx@main")
        assert r_mlx["status"] == "FAIL"
        assert any(i["kind"] == "block_size_ratio_mismatch" for i in r_mlx["config_contract_issues"])
    finally:
        remote_mod._HF_BASE_URL = old_base
        server.shutdown()
        server.server_close()


def test_examples_sweep_public_hub_targets_are_pinned_40char_shas() -> None:
    import importlib.util
    import re

    script = Path(__file__).resolve().parent.parent / "examples" / "sweep_public_hub.py"
    if not script.is_file():
        pytest.skip("examples/sweep_public_hub.py not present outside source checkout")
    spec = importlib.util.spec_from_file_location("sweep_public_hub", script)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    targets = mod.PINNED_2026_TARGETS
    assert len(targets) >= 30
    sha_re = re.compile(r"@[0-9a-f]{40}(?:/|$)")
    for t in targets:
        assert t.startswith("hf://"), f"Expected hf:// URI: {t}"
        assert sha_re.search(t), f"Target missing 40-char pinned SHA: {t}"

