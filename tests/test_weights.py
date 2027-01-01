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


def test_expanded_2026_scale_suffixes_and_no_false_positives(tmp_path: Path) -> None:
    from quantcheck.weights import _is_scale_tensor_name

    expected_scales = [
        "model.layers.0.mlp.scales",
        "model.layers.0.self_attn.q_proj.weight_scale",
        "model.layers.0.self_attn.q_proj.weight_scale_inv",
        "model.layers.0.mlp.down_proj.weight_scale_2",
        "model.layers.0.mlp.down_proj.weight_global_scale",
        "model.layers.0.mlp.down_proj.input_global_scale",
        "model.layers.0.self_attn.q_proj.input_scale",
        "model.layers.0.router.scale",
        "blocks.0.self_attn.q.scale_weight",
        "blocks.0.self_attn.q.scale_input",
        "model.layers.0.self_attn.k_scale",
        "model.layers.0.self_attn.v_scale",
        "model.layers.0.router.per_expert_scale",
        "model.layers.0.mlp.experts.down_proj_scales",
        "model.layers.0.mlp.experts.gate_up_proj_scales",
    ]
    for name in expected_scales:
        assert _is_scale_tensor_name(name), f"Expected scale name: {name}"

    non_scales = [
        "model.rotary_emb.inv_freq",
        "model.layers.0.input_layernorm.weight",
        "model.vision_tower.std_scale",
        "blocks.0.scaled_fp8",
        "model.layers.0.mlp.experts.down_proj_blocks",
        "model.layers.0.mlp.experts.down_proj_bias",
    ]
    for name in non_scales:
        assert not _is_scale_tensor_name(name), f"False positive scale name: {name}"


def test_config_gated_mxfp4_u8_e8m0_scales_and_zero_false_positives(tmp_path: Path) -> None:
    # 1. Without MXFP4 config, U8 tensors with 0xFF and 0x00 MUST NOT be scanned as E8M0
    no_cfg = tmp_path / "no_mxfp4_cfg"
    no_cfg.mkdir()
    _write_safetensors(
        no_cfg / "model.safetensors",
        {
            "model.layers.0.mlp.experts.down_proj_scales": ("U8", [4], bytes([0xFF, 0x00, 0x7F, 0x80])),
            "model.layers.0.mlp.experts.down_proj_blocks": ("U8", [4], bytes([0xFF, 0x00, 0xFF, 0x00])),
        },
    )
    res_no = audit_weights(no_cfg)
    # Nothing in this file could be checked, so the verdict is WARN, not PASS.
    assert res_no["status"] == "WARN"
    assert res_no["summary"]["scanned_tensors"] == 0
    assert res_no["summary"]["nonfinite_total"] == 0
    assert res_no["summary"]["subnormal_scales"] == 0
    assert res_no["summary"]["inferred_scale_formats"] == {}

    # 2. With explicit MXFP4 config (quant_method="mxfp4"), U8 scale tensors decode as F8_E8M0;
    #    non-scale U8 blocks remain untouched.
    clean_mx = tmp_path / "clean_mxfp4"
    clean_mx.mkdir()
    (clean_mx / "config.json").write_text(json.dumps({"quantization_config": {"quant_method": "mxfp4"}}), encoding="utf-8")
    _write_safetensors(
        clean_mx / "model.safetensors",
        {
            "model.layers.0.mlp.experts.down_proj_scales": ("U8", [4], bytes([0x75, 0x7F, 0x80, 0xFE])),
            "model.layers.0.mlp.experts.down_proj_blocks": ("U8", [4], bytes([0xFF, 0x00, 0xFF, 0x00])),
        },
    )
    res_clean = audit_weights(clean_mx)
    assert res_clean["status"] == "PASS"
    assert res_clean["summary"]["nonfinite_total"] == 0
    assert res_clean["summary"]["scale_elements"] == 4
    assert res_clean["summary"]["inferred_scale_formats"] == {"U8": "F8_E8M0"}
    assert "mxfp4_e8m0" in res_clean["summary"]["quant_config_detected"]

    # 3. Planted 0xFF (NaN) and 0x00 (subnormal) in U8 scale under MLX mode="mxfp4" and scale_format="e8m0"
    for idx, cfg_obj in enumerate(
        (
            {"quantization": {"mode": "mxfp4", "bits": 4, "group_size": 32}},
            {"quantization_config": {"scale_format": "e8m0"}},
        )
    ):
        bad_mx = tmp_path / f"bad_mxfp4_{idx}"
        bad_mx.mkdir()
        (bad_mx / "config.json").write_text(json.dumps(cfg_obj), encoding="utf-8")
        _write_safetensors(
            bad_mx / "model.safetensors",
            {
                "model.layers.0.mlp.experts.gate_up_proj_scales": ("U8", [4], bytes([0x7F, 0xFF, 0x00, 0x80])),
            },
        )
        res_bad = audit_weights(bad_mx)
        assert res_bad["status"] == "FAIL"
        assert res_bad["summary"]["nan_total"] == 1
        assert res_bad["summary"]["subnormal_scales"] == 1
        assert res_bad["summary"]["inferred_scale_formats"] == {"U8": "F8_E8M0"}


def test_config_gated_nvfp4_ue4m3_unsigned_scale_validation(tmp_path: Path) -> None:
    from quantcheck.weights import _scan_float_bytes

    all_bytes = np.arange(256, dtype=np.uint8)
    st_ue4m3 = _scan_float_bytes(all_bytes, "F8_E4M3", is_scale=True, nvfp4_unsigned_scale=True)
    assert st_ue4m3 == {
        "nan": 2,
        "pos_inf": 0,
        "neg_inf": 0,
        "nonfinite": 2,
        "invalid_sign": 127,
        "zero": 1,
        "subnormal": 7,
    }

    # Without NVFP4 config, signed F8_E4M3 scales with sign bit set (0xB8, 0xFE) are valid FP8
    fp8_dir = tmp_path / "plain_fp8"
    fp8_dir.mkdir()
    (fp8_dir / "config.json").write_text(
        json.dumps({"quantization_config": {"quant_method": "fp8", "fmt": "e4m3"}}),
        encoding="utf-8",
    )
    _write_safetensors(
        fp8_dir / "model.safetensors",
        {"layer.weight_scale": ("F8_E4M3", [3], bytes([0x38, 0xB8, 0xFE]))},
    )
    res_fp8 = audit_weights(fp8_dir)
    assert res_fp8["status"] == "PASS"
    assert res_fp8["summary"]["invalid_scales"] == 0
    assert res_fp8["summary"]["inferred_scale_formats"] == {}

    # With NVFP4 config (ModelOpt / compressed-tensors), clean positive UE4M3 scales PASS,
    # while negative sign-bit bytes (0x80..0xFE) FAIL in invalid_scale_detail!
    nv_cfg = {
        "quantization_config": {
            "quant_method": "modelopt",
            "quant_algo": "MIXED_PRECISION",
            "config_groups": {
                "group_0": {"weights": {"type": "float", "num_bits": 8}},
                "group_1": {"weights": {"type": "float", "num_bits": 4, "group_size": 16}},
            },
        }
    }
    clean_nv = tmp_path / "clean_nvfp4"
    clean_nv.mkdir()
    (clean_nv / "config.json").write_text(json.dumps(nv_cfg), encoding="utf-8")
    _write_safetensors(
        clean_nv / "model.safetensors",
        {
            "layer.weight": ("F8_E4M3", [4], bytes([0x38, 0xB8, 0xFE, 0x80])),  # non-scale weight can be signed!
            "layer.weight_scale": ("F8_E4M3", [4], bytes([0x08, 0x38, 0x7E, 0x40])),
            "layer.weight_global_scale": ("F32", [1], struct.pack("<f", 1.5)),
        },
    )
    res_nv_clean = audit_weights(clean_nv)
    assert res_nv_clean["status"] == "PASS"
    assert res_nv_clean["summary"]["invalid_scales"] == 0
    assert res_nv_clean["summary"]["inferred_scale_formats"] == {"F8_E4M3": "UE4M3"}

    bad_nv = tmp_path / "bad_nvfp4"
    bad_nv.mkdir()
    (bad_nv / "config.json").write_text(json.dumps(nv_cfg), encoding="utf-8")
    _write_safetensors(
        bad_nv / "model.safetensors",
        {
            "layer.weight_scale": ("F8_E4M3", [4], bytes([0x38, 0x80, 0xB8, 0xFE])),
        },
    )
    res_nv_bad = audit_weights(bad_nv)
    assert res_nv_bad["status"] == "FAIL"
    assert res_nv_bad["summary"]["nonfinite_total"] == 0
    assert res_nv_bad["summary"]["invalid_scales"] == 3
    assert res_nv_bad["summary"]["invalid_scale_tensors"] == 1
    assert res_nv_bad["invalid_scale_detail"]["layer.weight_scale"]["invalid_sign_scales"] == 3
    assert any("invalid NVFP4 unsigned UE4M3" in r for r in res_nv_bad["reasons"])


def test_local_2d_mlx_mxfp4_zero_rows_pass_without_dead_group_false_positive(tmp_path: Path) -> None:
    # Local 2D MLX MXFP4 checkpoint: U32 weights (including all-zero 0x00000000 and -0.0 0x88888888 FP4 rows)
    # with U8 E8M0 scales and no .biases must PASS with 0 dead groups.
    mx_dir = tmp_path / "mlx_mxfp4_2d"
    mx_dir.mkdir()
    (mx_dir / "config.json").write_text(
        json.dumps({"quantization": {"mode": "mxfp4", "bits": 4, "group_size": 32}}),
        encoding="utf-8",
    )
    w = np.array(
        [
            [0x00000000] * 4,
            [0x88888888] * 4,
            [0x01234567, 0x89ABCDEF, 0x11223344, 0x55667788],
            [0x00000000] * 4,
        ],
        dtype="<u4",
    )
    scales = np.array([[0x7F], [0x80], [0x7E], [0x81]], dtype=np.uint8)
    _write_safetensors(
        mx_dir / "model.safetensors",
        {
            "model.layers.0.mlp.down_proj.weight": ("U32", [4, 4], w.tobytes()),
            "model.layers.0.mlp.down_proj.scales": ("U8", [4, 1], scales.tobytes()),
        },
        metadata={"format": "mlx"},
    )
    res = audit_weights(mx_dir)
    assert res["status"] == "PASS"
    assert res["summary"]["nonzero_constant_groups"] == 0
    assert res["summary"]["checked_4bit_groups"] == 0
    assert res["summary"]["scale_elements"] == 4
    assert res["summary"]["inferred_scale_formats"] == {"U8": "F8_E8M0"}

    # Mixed-mode MLX config: default affine 4-bit + per-layer mxfp4 override.
    mixed_dir = tmp_path / "mlx_mixed_mode"
    mixed_dir.mkdir()
    (mixed_dir / "config.json").write_text(
        json.dumps(
            {
                "quantization": {
                    "mode": "affine",
                    "bits": 4,
                    "group_size": 64,
                    "mx_layer": {"mode": "mxfp4", "bits": 4, "group_size": 32},
                }
            }
        ),
        encoding="utf-8",
    )
    aff_w = np.array([[0x01234567, 0x89ABCDEF] * 4, [0x76543210, 0xFEDCBA98] * 4], dtype="<u4")
    aff_s = _f32_to_bf16_u16(np.array([[0.25], [0.5]], dtype=np.float32))
    aff_b = _f32_to_bf16_u16(np.array([[-1.0], [-2.0]], dtype=np.float32))
    _write_safetensors(
        mixed_dir / "model.safetensors",
        {
            "mx_layer.weight": ("U32", [4, 4], w.tobytes()),
            "mx_layer.scales": ("U8", [4, 1], scales.tobytes()),
            "aff_layer.weight": ("U32", [2, 8], aff_w.tobytes()),
            "aff_layer.scales": ("BF16", [2, 1], aff_s.tobytes()),
            "aff_layer.biases": ("BF16", [2, 1], aff_b.tobytes()),
        },
    )
    res_mixed = audit_weights(mixed_dir)
    assert res_mixed["status"] == "PASS"
    assert res_mixed["summary"]["nonzero_constant_groups"] == 0
    assert res_mixed["summary"]["checked_4bit_groups"] == 2


def test_local_multishard_index_validation(tmp_path: Path) -> None:
    s_bytes = struct.pack("<2H", 0x3F80, 0x3F80)

    # 1. Valid 2-shard indexed directory -> PASS + index_verified=True
    good_dir = tmp_path / "good_indexed"
    good_dir.mkdir()
    _write_safetensors(good_dir / "model-00001-of-00002.safetensors", {"a.scales": ("BF16", [2], s_bytes)})
    _write_safetensors(good_dir / "model-00002-of-00002.safetensors", {"b.scales": ("BF16", [2], s_bytes)})
    (good_dir / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "weight_map": {
                    "a.scales": "model-00001-of-00002.safetensors",
                    "b.scales": "model-00002-of-00002.safetensors",
                }
            }
        ),
        encoding="utf-8",
    )
    res_good = audit_weights(good_dir)
    assert res_good["status"] == "PASS"
    assert res_good["index_verified"] is True
    assert res_good["summary"]["index_verified"] is True
    assert res_good["layout_errors"] == []

    # 2. Missing shard 2 -> FAIL + index_verified=False
    miss_dir = tmp_path / "missing_shard2"
    miss_dir.mkdir()
    _write_safetensors(miss_dir / "model-00001-of-00002.safetensors", {"a.scales": ("BF16", [2], s_bytes)})
    (miss_dir / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "weight_map": {
                    "a.scales": "model-00001-of-00002.safetensors",
                    "b.scales": "model-00002-of-00002.safetensors",
                }
            }
        ),
        encoding="utf-8",
    )
    res_miss = audit_weights(miss_dir)
    assert res_miss["status"] == "FAIL"
    assert res_miss["summary"]["index_verified"] is False
    assert any("missing shard" in e and "model-00002-of-00002.safetensors" in e for e in res_miss["layout_errors"])

    # 3. Path traversal / absolute path / backslash rejected without opening outside files
    outside = tmp_path / "escape.safetensors"
    _write_safetensors(outside, {"secret.scales": ("BF16", [2], struct.pack("<2H", 0x7FC0, 0x7FC0))})
    for idx, bad_ref in enumerate(("../escape.safetensors", str(outside), "sub\\win.safetensors")):
        trav_dir = tmp_path / f"trav_{idx}"
        trav_dir.mkdir()
        _write_safetensors(trav_dir / "model-00001-of-00001.safetensors", {"a.scales": ("BF16", [2], s_bytes)})
        (trav_dir / "model.safetensors.index.json").write_text(
            json.dumps({"weight_map": {"secret.scales": bad_ref, "a.scales": "model-00001-of-00001.safetensors"}}),
            encoding="utf-8",
        )
        res_trav = audit_weights(trav_dir)
        assert res_trav["status"] == "FAIL"
        assert res_trav["summary"]["index_verified"] is False
        assert res_trav["summary"]["nonfinite_total"] == 0  # outside file was never opened
        assert res_trav["layout_errors"]

    # 4. Duplicate tensor key across shards, missing tensor, extra tensor, and wrong-shard ownership
    dup_dir = tmp_path / "dup_and_mismatch"
    dup_dir.mkdir()
    _write_safetensors(
        dup_dir / "s1.safetensors",
        {"dup.scales": ("BF16", [2], s_bytes), "extra.scales": ("BF16", [2], s_bytes), "swapped.scales": ("BF16", [2], s_bytes)},
    )
    _write_safetensors(dup_dir / "s2.safetensors", {"dup.scales": ("BF16", [2], s_bytes)})
    (dup_dir / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "weight_map": {
                    "dup.scales": "s1.safetensors",
                    "missing.scales": "s2.safetensors",
                    "swapped.scales": "s2.safetensors",
                }
            }
        ),
        encoding="utf-8",
    )
    res_dup = audit_weights(dup_dir)
    assert res_dup["status"] == "FAIL"
    assert res_dup["summary"]["index_verified"] is False
    errs_joined = "\n".join(res_dup["layout_errors"])
    assert "duplicate tensor key across shards" in errs_joined
    assert "missing tensor(s)" in errs_joined
    assert "absent from model.safetensors.index.json" in errs_joined
    assert "different shard than model.safetensors.index.json" in errs_joined

    # 5. Unindexed local directory exposes index_verified == False cleanly
    unidx_dir = tmp_path / "unindexed"
    unidx_dir.mkdir()
    _write_safetensors(unidx_dir / "model.safetensors", {"a.scales": ("BF16", [2], s_bytes)})
    res_unidx = audit_weights(unidx_dir)
    assert res_unidx["status"] == "PASS"
    assert res_unidx["summary"]["index_verified"] is False





def _one_scale_file(tmp_path: Path, dtype: str, raw: bytes, n: int) -> Path:
    path = tmp_path / "model.safetensors"
    _write_safetensors(path, {"model.layers.0.mlp.fc.scales": (dtype, [n, 1], raw)})
    return path


def test_one_flipped_exponent_bit_in_a_bf16_scale_warns(tmp_path: Path) -> None:
    rng = np.random.default_rng(0)
    scales = _f32_to_bf16_u16(-rng.uniform(0.002, 0.02, size=256).astype(np.float32))
    scales[0] = 0xBBA4  # -0.005
    path = _one_scale_file(tmp_path, "BF16", scales.tobytes(), 256)
    assert audit_weights(path)["status"] == "PASS"

    scales[0] ^= 0x4000  # one bit: -0.005 becomes about -1.7e36, still finite
    path = _one_scale_file(tmp_path, "BF16", scales.tobytes(), 256)
    res = audit_weights(path)
    assert res["status"] == "WARN"
    assert res["summary"]["nonfinite_total"] == 0
    assert res["summary"]["outlier_scales"] == 1
    assert res["summary"]["outlier_scale_tensors"] == 1
    detail = res["outlier_scale_detail"]["model.layers.0.mlp.fc.scales"]
    assert detail["outlier"] == 1
    assert detail["largest_abs"] > 1e36
    assert 0.002 < detail["median_abs"] < 0.02
    assert any("finite scale(s)" in r for r in res["reasons"])


def test_absurd_finite_scale_warns_for_f16_f32_f64(tmp_path: Path) -> None:
    for dtype, np_dt, absurd in (("F16", "<f2", 60000.0), ("F32", "<f4", 1.0e30), ("F64", "<f8", 1.0e200)):
        vals = np.full(64, 0.01, dtype=np_dt)
        path = _one_scale_file(tmp_path, dtype, vals.tobytes(), 64)
        assert audit_weights(path)["status"] == "PASS", dtype
        vals[7] = absurd
        path = _one_scale_file(tmp_path, dtype, vals.tobytes(), 64)
        res = audit_weights(path)
        assert res["status"] == "WARN", dtype
        assert res["summary"]["outlier_scales"] == 1, dtype


def test_wide_but_plausible_scale_spread_still_passes(tmp_path: Path) -> None:
    # Five orders of magnitude inside one tensor is unusual but not absurd.
    vals = np.geomspace(1.0e-4, 10.0, num=128).astype("<f4")
    path = _one_scale_file(tmp_path, "F32", vals.tobytes(), 128)
    res = audit_weights(path)
    assert res["status"] == "PASS"
    assert res["summary"]["outlier_scales"] == 0


def test_single_scale_is_judged_by_the_ceiling_only(tmp_path: Path) -> None:
    path = _one_scale_file(tmp_path, "F32", np.array([1000.0], dtype="<f4").tobytes(), 1)
    assert audit_weights(path)["status"] == "PASS"
    path = _one_scale_file(tmp_path, "F32", np.array([1.0e20], dtype="<f4").tobytes(), 1)
    res = audit_weights(path)
    assert res["status"] == "WARN"
    assert res["summary"]["outlier_scales"] == 1


def test_one_flipped_exponent_bit_in_an_mlx_bias_warns(tmp_path: Path) -> None:
    rng = np.random.default_rng(1)
    scales = _f32_to_bf16_u16(rng.uniform(0.002, 0.02, size=256).astype(np.float32))
    biases = _f32_to_bf16_u16(rng.uniform(0.02, 0.09, size=256).astype(np.float32))
    biases[0] = 0x3D39  # about 0.045

    def write(b: np.ndarray) -> Path:
        path = tmp_path / "model.safetensors"
        _write_safetensors(
            path,
            {
                "model.layers.0.mlp.fc.scales": ("BF16", [256, 1], scales.tobytes()),
                "model.layers.0.mlp.fc.biases": ("BF16", [256, 1], b.tobytes()),
            },
        )
        return path

    assert audit_weights(write(biases))["status"] == "PASS"

    biases[0] ^= 0x4000  # one bit: 0.045 becomes about 1.5e37, still finite
    res = audit_weights(write(biases))
    assert res["status"] == "WARN"
    assert res["summary"]["nonfinite_total"] == 0
    assert res["summary"]["outlier_scales"] == 0
    assert res["summary"]["outlier_biases"] == 1
    assert res["outlier_bias_detail"]["model.layers.0.mlp.fc.biases"]["largest_abs"] > 1e37
    assert any("finite bias value(s)" in r for r in res["reasons"])


def test_a_bias_with_no_scales_beside_it_is_not_judged_as_a_quantization_bias(tmp_path: Path) -> None:
    # An ordinary float tensor that happens to be called ".biases" may hold any values.
    vals = np.full(64, 0.01, dtype="<f4")
    vals[3] = 1.0e30
    path = tmp_path / "model.safetensors"
    _write_safetensors(path, {"head.biases": ("F32", [64], vals.tobytes())})
    res = audit_weights(path)
    assert res["status"] == "PASS"
    assert res["summary"]["outlier_biases"] == 0


def test_nan_and_inf_fail_in_f16_f32_and_f64_tensors(tmp_path: Path) -> None:
    for dtype, np_dt in (("F16", "<f2"), ("F32", "<f4"), ("F64", "<f8")):
        clean = np.array([1.0, 0.5, -0.25, 2.0, 0.125], dtype=np_dt)
        path = tmp_path / f"clean_{dtype}.safetensors"
        _write_safetensors(path, {"model.norm.weight": (dtype, [5], clean.tobytes())})
        assert audit_weights(path)["status"] == "PASS", dtype

        for bad, key in ((np.nan, "nan_total"), (np.inf, "pos_inf_total"), (-np.inf, "neg_inf_total")):
            vals = clean.copy()
            vals[3] = bad
            path = tmp_path / f"{key}_{dtype}.safetensors"
            _write_safetensors(path, {"model.norm.weight": (dtype, [5], vals.tobytes())})
            res = audit_weights(path)
            assert res["status"] == "FAIL", (dtype, key)
            assert res["summary"]["nonfinite_total"] == 1, (dtype, key)
            assert res["summary"][key] == 1, (dtype, key)
            assert res["nonfinite_detail"]["model.norm.weight"]["nonfinite"] == 1, (dtype, key)


def test_file_with_nothing_to_check_does_not_pass(tmp_path: Path) -> None:
    ints = tmp_path / "ints.safetensors"
    _write_safetensors(ints, {"a.weight": ("U32", [2], struct.pack("<2I", 1, 2))})
    res = audit_weights(ints)
    assert res["status"] == "WARN"
    assert res["summary"]["scanned_tensors"] == 0
    assert any("no values were checked" in r for r in res["reasons"])

    empty = tmp_path / "empty.safetensors"
    _write_safetensors(empty, {}, metadata={"format": "pt"})
    res = audit_weights(empty)
    assert res["status"] == "WARN"
    assert res["summary"]["tensor_count"] == 0
    assert any("no values were checked" in r for r in res["reasons"])


def test_unknown_dtype_is_reported_not_skipped_silently(tmp_path: Path) -> None:
    path = tmp_path / "model.safetensors"
    _write_safetensors(
        path,
        {
            "a.scales": ("C64", [1], struct.pack("<2f", float("nan"), 1.0)),
            "b.scales": ("F32", [2], struct.pack("<2f", 0.5, 0.25)),
        },
    )
    res = audit_weights(path)
    assert res["status"] == "WARN"
    assert res["summary"]["scanned_tensors"] == 1
    assert res["summary"]["unknown_dtype_tensors"] == 1
    assert res["unknown_dtype_detail"] == {"a.scales": "C64"}
    assert any("a.scales (C64)" in r for r in res["reasons"])


def _write_raw_header(path: Path, header_json: str, payload: bytes = b"") -> Path:
    hb = header_json.encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(hb)) + hb + payload)
    return path


def test_malformed_headers_raise_a_clear_error(tmp_path: Path) -> None:
    import pytest

    two_floats = struct.pack("<2f", 1.0, 2.0)
    cases = {
        "list.safetensors": ("[1,2,3]", b"", "expected an object"),
        "notjson.safetensors": ("{not json", b"", "not valid JSON"),
        "entry.safetensors": ('{"a.scales":"oops"}', b"", "entry is not an object"),
        "nooffsets.safetensors": ('{"a.scales":{"dtype":"F32","shape":[2]}}', two_floats, "data_offsets"),
        "badshape.safetensors": ('{"a.scales":{"dtype":"F32","shape":"x","data_offsets":[0,8]}}', two_floats, "shape"),
        "nodtype.safetensors": ('{"a.scales":{"shape":[2],"data_offsets":[0,8]}}', two_floats, "dtype"),
        "meta.safetensors": ('{"__metadata__":[1]}', b"", "__metadata__"),
    }
    for fname, (header_json, payload, needle) in cases.items():
        path = _write_raw_header(tmp_path / fname, header_json, payload)
        with pytest.raises(ValueError, match=needle):
            audit_weights(path)
