"""config.json <-> safetensors quantization contract verifier."""

from __future__ import annotations

import fnmatch
import math
import re
from typing import Any

_FP8_WEIGHT_DTYPES = frozenset({"F8_E4M3", "F8_E5M2"})
_HIGH_PREC_FLOAT_DTYPES = frozenset({"BF16", "F16", "F32", "F64"})
_FP8_SCALE_SUFFIXES = (".weight_scale_inv", ".weight_scale", ".scale_weight", ".weight_global_scale", ".scales")


def _extract_quant_sections(config: dict[str, Any] | None) -> list[dict[str, Any]]:
    if not isinstance(config, dict):
        return []
    sections: list[dict[str, Any]] = []
    for key in ("quantization_config", "quantization"):
        val = config.get(key)
        if isinstance(val, dict):
            sections.append(val)
    text_cfg = config.get("text_config")
    if not sections and isinstance(text_cfg, dict):
        for key in ("quantization_config", "quantization"):
            val = text_cfg.get(key)
            if isinstance(val, dict):
                sections.append(val)
    return sections


def _compile_ignore_matchers(
    patterns: list[str],
    *,
    allow_subtree_prefix: bool = True,
) -> list[tuple[str, Any]]:
    """Compile exact/prefix, glob, and `re:` module ignore patterns safely."""
    matchers: list[tuple[str, Any]] = []
    for pat in patterns:
        if not isinstance(pat, str) or not pat.strip():
            continue
        p = pat.strip()
        if p.startswith("re:"):
            try:
                matchers.append(("regex", re.compile(p[3:])))
            except re.error:
                continue
        elif any(ch in p for ch in ("*", "?", "[")):
            matchers.append(("glob", p))
        else:
            matchers.append(("exact_or_prefix" if allow_subtree_prefix else "exact_only", p))
    return matchers


def _matches_any_pattern(module_name: str, matchers: list[tuple[str, Any]]) -> str | None:
    """Return the matched pattern string if module_name matches any ignore/exclude rule."""
    for kind, val in matchers:
        if kind == "exact_or_prefix":
            # Exact match, dot-child match (e.g. "model.layers.0.self_attn" -> "...self_attn.q_proj"),
            # or suffix match for bare module names like "lm_head" matching "language_model.lm_head".
            if (
                module_name == val
                or module_name.startswith(val + ".")
                or ("." not in val and module_name.endswith("." + val))
            ):
                return val
        elif kind == "exact_only":
            # compressed-tensors `ignore` entries without glob/re match exact module names only
            # (container entries like "layers.0.linear_attn" ignore direct params, not quantized child projections).
            if module_name == val or ("." not in val and module_name.endswith("." + val)):
                return val
        elif kind == "glob":
            if fnmatch.fnmatchcase(module_name, val) or fnmatch.fnmatchcase(module_name, val + ".*"):
                return val
            # If pattern ends with '*' like "model.embed_vision*", fnmatchcase already covers prefix children.
        elif kind == "regex":
            if val.search(module_name):
                return f"re:{val.pattern}"
    return None


def _is_module_quantized(
    prefix: str,
    tensor_specs: dict[str, dict[str, Any]],
) -> tuple[bool, str | None]:
    """Return (is_quantized, reason_tag) for a module prefix based on actual safetensors specs."""
    w_spec = tensor_specs.get(prefix + ".weight")
    if w_spec is not None:
        w_dt = str(w_spec.get("dtype") or "")
        if w_dt in _FP8_WEIGHT_DTYPES:
            return True, f"weight dtype={w_dt}"
        if w_dt in ("U8", "U32", "I8", "I32"):
            for suf in (".weight_scale", ".weight_scale_inv", ".scales", ".weight_scale_2", ".weight_global_scale"):
                if (prefix + suf) in tensor_specs:
                    return True, f"weight dtype={w_dt} + {suf}"
    # OpenAI stacked MXFP4 blocks/scales convention (e.g. model.layers.0.mlp.experts.down_proj_blocks)
    if (prefix + "_blocks") in tensor_specs and (prefix + "_scales") in tensor_specs:
        return True, "stacked _blocks + _scales"
    return False, None


def verify_config_contract(
    config: dict[str, Any] | None,
    tensor_specs: dict[str, dict[str, Any]],
    quant_info: dict[str, Any],
) -> list[dict[str, Any]]:
    """Verify config.json quantization_config declarations against actual safetensors names/dtypes/shapes.

    Returns a list of contract issue dicts:
      {"kind": ..., "severity": "FAIL"|"WARN", "module": ..., "message": ..., ...}
    """
    sections = _extract_quant_sections(config)
    if not sections or not tensor_specs:
        return []

    issues: list[dict[str, Any]] = []
    seen_keys: set[tuple[str, str]] = set()

    def _add(kind: str, severity: str, module: str, message: str, **extra: Any) -> None:
        dedup = (kind, module)
        if dedup in seen_keys:
            return
        seen_keys.add(dedup)
        rec: dict[str, Any] = {
            "kind": kind,
            "severity": severity,
            "module": module,
            "message": message,
        }
        rec.update(extra)
        issues.append(rec)

    # Gather contract declarations across quantization sections
    subtree_ignore_patterns: list[str] = []
    exact_ignore_patterns: list[str] = []
    explicit_named_targets: list[str] = []
    fp8_declared = False
    weight_block_size: tuple[int, int] | None = None
    kv_cache_static_fp8 = False
    mlx_default_bits: int | None = None
    mlx_default_gs: int | None = None
    mlx_default_mode: str | None = None
    mlx_layer_overrides: dict[str, dict[str, Any]] = {}
    nvfp4_group_size = 16
    mxfp4_group_size = 32

    for sec in sections:
        qm = str(sec.get("quant_method") or "").lower()
        qa = str(sec.get("quant_algo") or "").lower()
        fmt = str(sec.get("format") or "").lower()
        if qm == "fp8" or "fp8" in qa or fmt == "float-quantized":
            fp8_declared = True

        wbs = sec.get("weight_block_size")
        if (
            isinstance(wbs, list)
            and len(wbs) == 2
            and all(isinstance(x, int) and not isinstance(x, bool) and x > 0 for x in wbs)
        ):
            weight_block_size = (wbs[0], wbs[1])

        kv_scheme = sec.get("kv_cache_scheme")
        if isinstance(kv_scheme, dict) and kv_scheme:
            # Static FP8 KV cache requires stored k_scale / v_scale tensors
            if kv_scheme.get("dynamic") is False and kv_scheme.get("num_bits") == 8:
                kv_cache_static_fp8 = True

        for ign_key in ("modules_to_not_convert", "ignore", "ignored_layers", "exclude"):
            val = sec.get(ign_key)
            if isinstance(val, list):
                if ign_key == "ignore" and qm == "compressed-tensors":
                    exact_ignore_patterns.extend(x for x in val if isinstance(x, str))
                else:
                    subtree_ignore_patterns.extend(x for x in val if isinstance(x, str))

        groups = sec.get("config_groups")
        if isinstance(groups, dict):
            for grp in groups.values():
                if not isinstance(grp, dict):
                    continue
                w_spec = grp.get("weights")
                if isinstance(w_spec, dict):
                    nb = w_spec.get("num_bits")
                    wt = str(w_spec.get("type") or "").lower()
                    gs = w_spec.get("group_size")
                    if wt == "float" and nb == 8:
                        fp8_declared = True
                    if wt == "float" and nb == 4 and isinstance(gs, int) and gs > 0:
                        nvfp4_group_size = gs
                targets = grp.get("targets")
                if isinstance(targets, list):
                    for t in targets:
                        if (
                            isinstance(t, str)
                            and "." in t
                            and not t.startswith("re:")
                            and "*" not in t
                        ):
                            explicit_named_targets.append(t)

        gqc = sec.get("global_quant_config")
        if isinstance(gqc, dict):
            w_gqc = gqc.get("weight")
            if isinstance(w_gqc, dict):
                gs = w_gqc.get("group_size")
                if isinstance(gs, int) and not isinstance(gs, bool) and gs > 0:
                    mxfp4_group_size = gs

        # MLX quantization section
        if isinstance(sec.get("bits"), int) and not isinstance(sec.get("bits"), bool):
            mlx_default_bits = sec["bits"]
        if isinstance(sec.get("group_size"), int) and not isinstance(sec.get("group_size"), bool):
            mlx_default_gs = sec["group_size"]
        if isinstance(sec.get("mode"), str):
            mlx_default_mode = sec["mode"].lower()
        for k, v in sec.items():
            if k in ("config_groups", "quantized_layers", "global_quant_config") or not isinstance(v, dict):
                continue
            if "bits" in v or "group_size" in v or "mode" in v:
                mlx_layer_overrides[k] = v

    is_nvfp4 = bool(quant_info.get("nvfp4_ue4m3"))
    is_mxfp4 = bool(quant_info.get("mxfp4_e8m0"))
    ignore_matchers = _compile_ignore_matchers(subtree_ignore_patterns, allow_subtree_prefix=True) + (
        _compile_ignore_matchers(exact_ignore_patterns, allow_subtree_prefix=False)
    )

    # 1. Static FP8 KV-cache contract check
    if kv_cache_static_fp8:
        has_k = any(n.endswith((".k_scale", ".kv_scale", ".k_cache_scale")) for n in tensor_specs)
        has_v = any(n.endswith((".v_scale", ".kv_scale", ".v_cache_scale")) for n in tensor_specs)
        if not (has_k and has_v):
            _add(
                "missing_kv_cache_scales",
                "WARN",
                "kv_cache_scheme",
                "config.json declares static FP8 kv_cache_scheme (dynamic=false, num_bits=8), "
                "but k_scale/v_scale tensors are missing from safetensors",
            )

    # 2. Per-tensor missing scale & block-size ratio checks
    # Index all weight prefixes and _blocks prefixes
    for name, spec in sorted(tensor_specs.items()):
        dtype = str(spec.get("dtype") or "")
        shape = spec.get("shape")
        if not isinstance(shape, list):
            continue

        # A. OpenAI stacked MXFP4 _blocks <-> _scales check
        if is_mxfp4 and name.endswith("_blocks") and dtype == "U8":
            prefix = name[: -len("_blocks")]
            s_name = prefix + "_scales"
            s_spec = tensor_specs.get(s_name)
            if s_spec is None:
                _add(
                    "missing_scale_tensor",
                    "FAIL",
                    prefix,
                    f"MXFP4 tensor {name} is missing companion scale tensor {s_name}",
                )
            else:
                s_shape = s_spec.get("shape")
                if isinstance(s_shape, list) and len(shape) >= 2:
                    expected_bytes_per_block = mxfp4_group_size // 2
                    if shape[:-1] != s_shape or shape[-1] != expected_bytes_per_block:
                        _add(
                            "block_size_ratio_mismatch",
                            "FAIL",
                            prefix,
                            f"MXFP4 shape mismatch: {name} shape {shape} vs {s_name} shape {s_shape} "
                            f"(expected leading dims equal and last dim={expected_bytes_per_block} for group_size={mxfp4_group_size})",
                            weight_shape=shape,
                            scale_shape=s_shape,
                        )
            continue

        if not name.endswith(".weight"):
            continue
        prefix = name[: -len(".weight")]

        # B. FP8 weights: check companion scale presence & weight_block_size ratio
        if dtype in _FP8_WEIGHT_DTYPES and len(shape) >= 2 and fp8_declared:
            scale_key = next((prefix + s for s in _FP8_SCALE_SUFFIXES if (prefix + s) in tensor_specs), None)
            if scale_key is None:
                _add(
                    "missing_scale_tensor",
                    "FAIL",
                    prefix,
                    f"FP8 weight {name} ({dtype}{shape}) is missing companion scale tensor (weight_scale_inv / weight_scale)",
                )
            elif weight_block_size is not None and scale_key.endswith((".weight_scale_inv", ".weight_scale")):
                s_shape = tensor_specs[scale_key].get("shape")
                if isinstance(s_shape, list) and len(shape) == 2 and len(s_shape) == 2:
                    br, bc = weight_block_size
                    exp_r = math.ceil(shape[0] / br)
                    exp_c = math.ceil(shape[1] / bc)
                    if s_shape[0] != exp_r or s_shape[1] != exp_c:
                        _add(
                            "block_size_ratio_mismatch",
                            "FAIL",
                            prefix,
                            f"FP8 weight_block_size={list(weight_block_size)} mismatch: {name} {shape} expects "
                            f"scale shape [{exp_r}, {exp_c}], got {scale_key} {s_shape}",
                            weight_shape=shape,
                            scale_shape=s_shape,
                        )

        # C. NVFP4 packed U8 weights: must have both block weight_scale (F8_E4M3) AND global FP32 scale,
        #    with 16 weights (8 packed U8 bytes) per UE4M3 block scale.
        if is_nvfp4 and dtype == "U8":
            ws_key = prefix + ".weight_scale"
            has_ws = ws_key in tensor_specs
            has_global = (prefix + ".weight_scale_2") in tensor_specs or (prefix + ".weight_global_scale") in tensor_specs
            if has_ws and not has_global:
                _add(
                    "missing_nvfp4_global_scale",
                    "FAIL",
                    prefix,
                    f"NVFP4 layer {prefix} has {ws_key} but is missing global FP32 scale (weight_scale_2 or weight_global_scale)",
                )
            elif has_global and not has_ws:
                _add(
                    "missing_scale_tensor",
                    "FAIL",
                    prefix,
                    f"NVFP4 layer {prefix} has packed U8 weight + global scale but is missing block scale {ws_key}",
                )
            elif has_ws and len(shape) >= 2:
                ws_spec = tensor_specs[ws_key]
                ws_shape = ws_spec.get("shape")
                if isinstance(ws_shape, list) and len(ws_shape) == len(shape):
                    logical_in = shape[-1] * 2
                    exp_cols = math.ceil(logical_in / nvfp4_group_size)
                    if shape[:-1] != ws_shape[:-1] or ws_shape[-1] != exp_cols:
                        _add(
                            "block_size_ratio_mismatch",
                            "FAIL",
                            prefix,
                            f"NVFP4 block-size mismatch (group_size={nvfp4_group_size}): {name} U8{shape} "
                            f"(logical_in={logical_in}) expects {ws_key} shape {shape[:-1] + [exp_cols]}, got {ws_shape}",
                            weight_shape=shape,
                            scale_shape=ws_shape,
                        )

        # D. AMD Quark / 2D packed U8 MXFP4 weights
        if is_mxfp4 and not is_nvfp4 and dtype == "U8" and len(shape) >= 2:
            ws_key = prefix + ".weight_scale" if (prefix + ".weight_scale") in tensor_specs else (
                prefix + ".scales" if (prefix + ".scales") in tensor_specs else None
            )
            if ws_key is None:
                if _matches_any_pattern(prefix, ignore_matchers) is None:
                    _add(
                        "missing_scale_tensor",
                        "FAIL",
                        prefix,
                        f"MXFP4 packed U8 weight {name} ({shape}) is missing companion E8M0 scale tensor (weight_scale / scales)",
                    )
            else:
                ws_shape = tensor_specs[ws_key].get("shape")
                if isinstance(ws_shape, list) and len(ws_shape) == len(shape):
                    logical_in = shape[-1] * 2
                    exp_cols = math.ceil(logical_in / mxfp4_group_size)
                    if shape[:-1] != ws_shape[:-1] or ws_shape[-1] != exp_cols:
                        _add(
                            "block_size_ratio_mismatch",
                            "FAIL",
                            prefix,
                            f"MXFP4 block-size mismatch (group_size={mxfp4_group_size}): {name} U8{shape} "
                            f"(logical_in={logical_in}) expects {ws_key} shape {shape[:-1] + [exp_cols]}, got {ws_shape}",
                            weight_shape=shape,
                            scale_shape=ws_shape,
                        )

        # E. MLX packed U32 weights + .scales group_size/bits ratio check
        if dtype == "U32" and len(shape) >= 2 and (mlx_default_gs is not None or prefix in mlx_layer_overrides):
            s_key = prefix + ".scales"
            layer_ovr = mlx_layer_overrides.get(prefix, {})
            bits = layer_ovr.get("bits", mlx_default_bits)
            gs = layer_ovr.get("group_size", mlx_default_gs)
            if s_key not in tensor_specs:
                if _matches_any_pattern(prefix, ignore_matchers) is None:
                    _add(
                        "missing_scale_tensor",
                        "FAIL",
                        prefix,
                        f"MLX packed U32 weight {name} ({shape}) is missing companion {s_key}",
                    )
            elif isinstance(bits, int) and bits > 0 and isinstance(gs, int) and gs > 0:
                s_shape = tensor_specs[s_key].get("shape")
                if isinstance(s_shape, list) and len(s_shape) == len(shape):
                    # MLX packs 32/bits weights per U32 word along the last dimension:
                    # packed_cols * 32 == logical_cols * bits == scale_cols * group_size * bits
                    lhs = shape[-1] * 32
                    rhs = s_shape[-1] * gs * bits
                    if shape[:-1] != s_shape[:-1] or lhs != rhs:
                        _add(
                            "block_size_ratio_mismatch",
                            "FAIL",
                            prefix,
                            f"MLX group_size={gs}, bits={bits} mismatch: {name} U32{shape} "
                            f"(packed_bits={lhs}) != {s_key} {s_shape} (expected {rhs} bits)",
                            weight_shape=shape,
                            scale_shape=s_shape,
                        )

    # 3. Ignored / excluded module contract check:
    #    Flag any module declared in modules_to_not_convert / ignore / ignored_layers / exclude that IS quantized!
    if ignore_matchers:
        candidate_prefixes: set[str] = set()
        for name in tensor_specs:
            if name.endswith(".weight"):
                candidate_prefixes.add(name[: -len(".weight")])
            elif name.endswith("_blocks"):
                candidate_prefixes.add(name[: -len("_blocks")])
        for prefix in sorted(candidate_prefixes):
            matched_pat = _matches_any_pattern(prefix, ignore_matchers)
            if matched_pat is None:
                continue
            is_q, q_reason = _is_module_quantized(prefix, tensor_specs)
            if is_q:
                _add(
                    "ignored_module_is_quantized",
                    "WARN",
                    prefix,
                    f"Module {prefix} matches config ignore/exclude pattern {matched_pat!r}, "
                    f"yet safetensors stores it quantized ({q_reason})",
                    pattern=matched_pat,
                )

    # 4. Explicitly targeted module check:
    #    If config_groups explicitly names a concrete module path (not ignored), verify it isn't left unquantized.
    if explicit_named_targets:
        for target_mod in sorted(set(explicit_named_targets)):
            if _matches_any_pattern(target_mod, ignore_matchers) is not None:
                continue
            w_spec = tensor_specs.get(target_mod + ".weight")
            if w_spec is None:
                continue
            w_dt = str(w_spec.get("dtype") or "")
            is_q, _ = _is_module_quantized(target_mod, tensor_specs)
            if not is_q and w_dt in _HIGH_PREC_FLOAT_DTYPES:
                _add(
                    "targeted_module_not_quantized",
                    "WARN",
                    target_mod,
                    f"Module {target_mod} is explicitly listed in quantization_config targets, "
                    f"yet {target_mod}.weight is unquantized {w_dt} without scale tensors",
                    dtype=w_dt,
                )

    return issues
