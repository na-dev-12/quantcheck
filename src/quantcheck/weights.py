"""Gate 1: Zero-copy weight integrity audit (safetensors, GGUF v2/v3, and remote HF Range requests)."""

from __future__ import annotations

import hashlib
import json
import math
import struct
from pathlib import Path
from typing import Any

import numpy as np

from .contract import verify_config_contract
from .forensics import analyze_zero_scale_structure, build_zero_scale_forensics

DTYPE_WIDTH: dict[str, int] = {
    "BOOL": 1,
    "U8": 1,
    "I8": 1,
    "F8_E4M3": 1,
    "F8_E5M2": 1,
    "F8_E8M0": 1,
    "I16": 2,
    "U16": 2,
    "F16": 2,
    "BF16": 2,
    "I32": 4,
    "U32": 4,
    "F32": 4,
    "I64": 8,
    "U64": 8,
    "F64": 8,
}


FLOAT_DTYPES: tuple[str, ...] = ("BF16", "F16", "F32", "F64", "F8_E4M3", "F8_E5M2", "F8_E8M0")

_SCALE_SUFFIXES: tuple[str, ...] = (
    ".scales",
    ".weight_scale",
    ".weight_scale_inv",
    ".weight_scale_2",
    ".weight_global_scale",
    ".input_global_scale",
    ".input_scale",
    ".scale",
    ".scale_weight",
    ".scale_input",
    ".k_scale",
    ".v_scale",
    ".per_expert_scale",
    "_scales",
)

_SCALE_EXACT_NAMES: frozenset[str] = frozenset(s[1:] for s in _SCALE_SUFFIXES if s.startswith("."))


def _is_scale_tensor_name(name: str) -> bool:
    return name in _SCALE_EXACT_NAMES or name.endswith(_SCALE_SUFFIXES)


def _is_quant_bias_name(name: str, header: dict[str, Any]) -> bool:
    """True for a `.biases` tensor that sits next to a `.scales` tensor (MLX affine quantization)."""
    return name.endswith(".biases") and (name[: -len(".biases")] + ".scales") in header


# A finite scale or bias can still be absurd: one flipped exponent bit turns -0.005 into -1.7e36.
# Both limits are deliberately loose and only ever produce WARN.
OUTLIER_SCALE_RATIO = 1.0e6
OUTLIER_SCALE_CEILING = 1.0e15
_OUTLIER_DTYPES: tuple[str, ...] = ("BF16", "F16", "F32", "F64")
_MAG_BINS = 32768


def _magnitude_bins(dtype: str) -> tuple[np.ndarray, int, int]:
    """Lower edge of each magnitude bin, plus the first normal and first nonfinite bin.

    A bin is the top 16 bits of the element with the sign bit dropped, so bins sort by |value|.
    """
    keys = np.arange(_MAG_BINS, dtype=np.uint64)
    with np.errstate(invalid="ignore"):
        if dtype == "F16":
            return keys.astype("<u2").view("<f2").astype(np.float64), 0x0400, 0x7C00
        if dtype in ("BF16", "F32"):
            return (keys.astype("<u4") << np.uint32(16)).view("<f4").astype(np.float64), 0x0080, 0x7F80
        return (keys << np.uint64(48)).view("<f8"), 0x0010, 0x7FF0


def _outlier_scale_stats(hist: np.ndarray, dtype: str) -> dict[str, Any]:
    """Count finite values far above their tensor's median, or above an absolute ceiling.

    Zeros and subnormals are left out of the median; they are reported separately.
    """
    edges, first_normal, first_nonfinite = _magnitude_bins(dtype)
    pop = hist[first_normal:first_nonfinite]
    n = int(pop.sum())
    if n == 0:
        return {"outlier": 0, "median_abs": None, "largest_abs": None}
    pop_edges = edges[first_normal:first_nonfinite]
    median = float(pop_edges[int(np.searchsorted(np.cumsum(pop), (n + 1) // 2))])
    largest = float(pop_edges[int(np.nonzero(pop)[0][-1])])
    flagged = pop_edges >= OUTLIER_SCALE_CEILING
    if n >= 2:
        flagged |= pop_edges > median * OUTLIER_SCALE_RATIO
    return {"outlier": int(pop[flagged].sum()), "median_abs": median, "largest_abs": largest}


def outlier_scale_reason(detail: dict[str, dict[str, Any]], what: str = "scale") -> str:
    """One line naming the worst tensor, for the reasons list."""
    total = sum(int(d["outlier"]) for d in detail.values())
    worst_name, worst = max(detail.items(), key=lambda kv: kv[1]["largest_abs"])
    return (
        f"{total:,} finite {what}(s) across {len(detail)} tensor(s) are more than "
        f"{OUTLIER_SCALE_RATIO:,.0f}x their tensor's median or above {OUTLIER_SCALE_CEILING:g} "
        f"(largest about {worst['largest_abs']:.3g} in {worst_name}, median there about {worst['median_abs']:.3g})"
    )


def _detect_quant_config(config: dict[str, Any] | None) -> dict[str, Any]:
    """Conservatively detect explicit MXFP4 (U8 E8M0) and NVFP4 (UE4M3) declarations in config.json."""
    if not isinstance(config, dict):
        return {
            "mxfp4_e8m0": False,
            "nvfp4_ue4m3": False,
            "quant_method": None,
            "quant_algo": None,
            "bits": None,
            "detected": [],
        }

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

    mxfp4_e8m0 = False
    nvfp4_ue4m3 = False
    quant_method: str | None = None
    quant_algo: str | None = None
    bits: int | None = None

    for sec in sections:
        b = sec.get("bits")
        if isinstance(b, int) and not isinstance(b, bool) and bits is None:
            bits = b
        qm = sec.get("quant_method")
        if isinstance(qm, str) and qm:
            if quant_method is None:
                quant_method = qm
            qm_l = qm.lower()
            if qm_l == "mxfp4":
                mxfp4_e8m0 = True
            elif qm_l == "nvfp4":
                nvfp4_ue4m3 = True

        mode = sec.get("mode")
        if isinstance(mode, str) and mode:
            mode_l = mode.lower()
            if quant_method is None:
                quant_method = f"mlx:{mode}"
            if mode_l == "mxfp4":
                mxfp4_e8m0 = True
            elif mode_l == "nvfp4":
                nvfp4_ue4m3 = True

        scale_fmt = sec.get("scale_format")
        if isinstance(scale_fmt, str) and scale_fmt.lower() == "e8m0":
            mxfp4_e8m0 = True

        qa = sec.get("quant_algo")
        if isinstance(qa, str) and qa:
            if quant_algo is None:
                quant_algo = qa
            qa_l = qa.lower()
            if "mxfp4" in qa_l:
                mxfp4_e8m0 = True
            if "nvfp4" in qa_l:
                nvfp4_ue4m3 = True

        fmt = sec.get("format")
        if isinstance(fmt, str) and fmt:
            if quant_algo is None:
                quant_algo = fmt
            fmt_l = fmt.lower()
            if "mxfp4" in fmt_l:
                mxfp4_e8m0 = True
            if "nvfp4" in fmt_l:
                nvfp4_ue4m3 = True

        groups = sec.get("config_groups")
        if isinstance(groups, dict):
            for grp in groups.values():
                if not isinstance(grp, dict):
                    continue
                g_fmt = str(grp.get("format") or "").lower()
                if "mxfp4" in g_fmt:
                    mxfp4_e8m0 = True
                if "nvfp4" in g_fmt:
                    nvfp4_ue4m3 = True
                w_spec = grp.get("weights")
                if isinstance(w_spec, dict):
                    w_scale_dt = str(w_spec.get("scale_dtype") or "").lower()
                    w_scale_fmt = str(w_spec.get("scale_format") or "").lower()
                    if "e8m0" in w_scale_dt or w_scale_fmt == "e8m0":
                        mxfp4_e8m0 = True
                    if (
                        str(w_spec.get("type") or "").lower() == "float"
                        and w_spec.get("num_bits") == 4
                        and w_spec.get("group_size") == 16
                    ):
                        nvfp4_ue4m3 = True

        q_layers = sec.get("quantized_layers")
        if isinstance(q_layers, dict):
            for layer_cfg in q_layers.values():
                if not isinstance(layer_cfg, dict):
                    continue
                l_algo = str(layer_cfg.get("quant_algo") or "").lower()
                if "mxfp4" in l_algo:
                    mxfp4_e8m0 = True
                if "nvfp4" in l_algo:
                    nvfp4_ue4m3 = True

        # AMD Quark format: global_quant_config.{weight,input_tensors}.{dtype,scale_format}
        gqc = sec.get("global_quant_config")
        if isinstance(gqc, dict):
            for sub_key in ("weight", "input_tensors"):
                sub_spec = gqc.get(sub_key)
                if not isinstance(sub_spec, dict):
                    continue
                sub_dt = str(sub_spec.get("dtype") or "").lower()
                sub_sf = str(sub_spec.get("scale_format") or "").lower()
                if sub_sf == "e8m0" and (sub_dt in ("fp4", "mxfp4", "fp4_e2m1") or sub_spec.get("group_size") == 32):
                    mxfp4_e8m0 = True
                    if quant_method is None:
                        quant_method = "quark:mxfp4"
                elif sub_dt == "nvfp4":
                    nvfp4_ue4m3 = True

        for k, v in sec.items():
            if k in ("config_groups", "quantized_layers", "global_quant_config") or not isinstance(v, dict):
                continue
            v_mode = str(v.get("mode") or "").lower()
            if v_mode == "mxfp4":
                mxfp4_e8m0 = True
            elif v_mode == "nvfp4":
                nvfp4_ue4m3 = True

    detected: list[str] = []
    if mxfp4_e8m0:
        detected.append("mxfp4_e8m0")
    if nvfp4_ue4m3:
        detected.append("nvfp4_ue4m3")

    return {
        "mxfp4_e8m0": mxfp4_e8m0,
        "nvfp4_ue4m3": nvfp4_ue4m3,
        "quant_method": quant_method,
        "quant_algo": quant_algo,
        "bits": bits,
        "detected": detected,
    }


def _extract_tie_word_embeddings(config: dict[str, Any] | None) -> Any:
    if not isinstance(config, dict):
        return None
    val = config.get("tie_word_embeddings")
    if val is None and isinstance(config.get("text_config"), dict):
        val = config["text_config"].get("tie_word_embeddings")
    return val


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


_MAX_LOCAL_INDEX_BYTES = 64 * 1024 * 1024


def _validate_local_index_shard_path(path_str: Any) -> str:
    """Validate a relative .safetensors filename inside a local checkpoint directory."""
    if not isinstance(path_str, str) or not path_str:
        raise ValueError(f"invalid shard filename in model.safetensors.index.json: {path_str!r}")
    if "\\" in path_str or "://" in path_str or "?" in path_str or "#" in path_str:
        raise ValueError(f"unsafe shard path in model.safetensors.index.json: {path_str!r}")
    if path_str.startswith("/") or path_str.startswith("~"):
        raise ValueError(f"absolute or home-relative shard path in model.safetensors.index.json: {path_str!r}")
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in path_str):
        raise ValueError(f"control character in shard path in model.safetensors.index.json: {path_str!r}")
    parts = path_str.split("/")
    for part in parts:
        if part in ("", ".", "..") or ":" in part:
            raise ValueError(f"path traversal or invalid segment in model.safetensors.index.json: {path_str!r}")
    normalized = "/".join(parts)
    if not normalized.endswith(".safetensors"):
        raise ValueError(f"expected .safetensors shard filename in model.safetensors.index.json, got: {path_str!r}")
    return normalized


def _load_json_reject_dupes(raw: bytes) -> dict[str, Any]:
    def _hook(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for k, v in pairs:
            if k in out:
                raise ValueError(f"Duplicate JSON key in safetensors header: {k!r}")
            out[k] = v
        return out

    return json.loads(raw.decode("utf-8"), object_pairs_hook=_hook)


def parse_safetensors_header(raw_header: bytes, label: str) -> tuple[dict[str, Any], dict[str, Any]]:
    """Parse header JSON into (metadata, tensors). A header of the wrong shape raises ValueError."""
    try:
        header = _load_json_reject_dupes(raw_header)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"{label}: safetensors header is not valid JSON ({exc})") from exc
    if not isinstance(header, dict):
        raise ValueError(f"{label}: safetensors header is a JSON {type(header).__name__}, expected an object")
    metadata = header.pop("__metadata__", {})
    if not isinstance(metadata, dict):
        raise ValueError(f"{label}: __metadata__ is a JSON {type(metadata).__name__}, expected an object")
    return metadata, header


def _tensor_entry_problem(spec: Any) -> str | None:
    """Say what is wrong with one header entry, or None if it has a dtype, a shape and two offsets."""
    if not isinstance(spec, dict):
        return "entry is not an object"
    if not isinstance(spec.get("dtype"), str):
        return f"missing or invalid dtype {spec.get('dtype')!r}"
    shape = spec.get("shape")
    if not isinstance(shape, list) or not all(type(d) is int for d in shape):
        return f"missing or invalid shape {shape!r}"
    offsets = spec.get("data_offsets")
    if not isinstance(offsets, list) or len(offsets) != 2 or not all(type(x) is int for x in offsets):
        return f"missing or invalid data_offsets {offsets!r}"
    return None


def read_safetensors_header(path: Path) -> tuple[int, bytes, dict[str, Any], dict[str, Any]]:
    """Read and validate safetensors binary header without loading payload into RAM."""
    file_size = path.stat().st_size
    if file_size < 8:
        raise ValueError(f"{path}: file smaller than 8-byte safetensors header")
    with path.open("rb") as f:
        header_len = struct.unpack("<Q", f.read(8))[0]
        if 8 + header_len > file_size:
            raise ValueError(f"{path}: header_len={header_len} exceeds file_size={file_size}")
        raw_header = f.read(header_len)
    metadata, header = parse_safetensors_header(raw_header, str(path))
    for name, spec in header.items():
        problem = _tensor_entry_problem(spec)
        if problem:
            raise ValueError(f"{path}: tensor {name!r}: {problem}")
    return 8 + header_len, raw_header, metadata, header


def _scan_float_bytes(
    buf: np.ndarray,
    dtype: str,
    is_scale: bool,
    chunk_elems: int = 4_194_304,
    *,
    nvfp4_unsigned_scale: bool = False,
    check_outliers: bool | None = None,
) -> dict[str, int]:
    """Scan BF16/F16/F32/F64/F8_E4M3/F8_E5M2/F8_E8M0 tensor bytes in bounded chunks for NaN, Inf, zero, and subnormal.

    Scale tensors also get the finite-outlier check. Pass check_outliers=True to run it on another tensor.
    """
    out: dict[str, Any] = {
        "nan": 0,
        "pos_inf": 0,
        "neg_inf": 0,
        "nonfinite": 0,
        "zero": 0,
        "subnormal": 0,
    }
    want_outliers = is_scale if check_outliers is None else check_outliers
    mag_hist = np.zeros(_MAG_BINS, dtype=np.int64) if (want_outliers and dtype in _OUTLIER_DTYPES) else None
    if dtype == "F8_E4M3":
        if is_scale and nvfp4_unsigned_scale:
            # NVFP4 unsigned UE4M3 scale: 0x7F/0xFF are NaN, 0x80..0xFE have an invalid sign bit, 0x00 zero, 0x01..0x07 subnormal.
            out["invalid_sign"] = 0
            for start in range(0, buf.size, chunk_elems):
                x = buf[start : start + chunk_elems]
                is_nan = (x & np.uint8(0x7F)) == np.uint8(0x7F)
                is_neg_non_nan = ((x & np.uint8(0x80)) != 0) & (~is_nan)
                is_valid_unsigned = (x & np.uint8(0x80)) == 0
                out["nan"] += int(np.count_nonzero(is_nan))
                out["invalid_sign"] += int(np.count_nonzero(is_neg_non_nan))
                out["zero"] += int(np.count_nonzero(x == np.uint8(0x00)))
                out["subnormal"] += int(
                    np.count_nonzero(is_valid_unsigned & (x > np.uint8(0x00)) & (x < np.uint8(0x08)))
                )
        else:
            # OCP FP8 E4M3FN: sign(1), exp(4), mant(3). 0x7F and 0xFF are NaN; there is no Inf.
            for start in range(0, buf.size, chunk_elems):
                x = buf[start : start + chunk_elems]
                ax = x & np.uint8(0x7F)
                out["nan"] += int(np.count_nonzero(ax == np.uint8(0x7F)))
                if is_scale:
                    is_zero_exp = (ax & np.uint8(0x78)) == 0
                    if np.any(is_zero_exp):
                        out["zero"] += int(np.count_nonzero(ax == 0))
                        out["subnormal"] += int(np.count_nonzero(is_zero_exp & ((ax & np.uint8(0x07)) != 0)))
    elif dtype == "F8_E5M2":
        # OCP/IEEE FP8 E5M2: sign(1), exp(5), mant(2). 0x7C/+Inf, 0xFC/-Inf, 0x7D..0x7F & 0xFD..0xFF NaN.
        for start in range(0, buf.size, chunk_elems):
            x = buf[start : start + chunk_elems]
            exp = x & np.uint8(0x7C)
            frac = x & np.uint8(0x03)
            is_nf = exp == np.uint8(0x7C)
            if np.any(is_nf):
                is_nan = is_nf & (frac != 0)
                is_inf = is_nf & (frac == 0)
                out["nan"] += int(np.count_nonzero(is_nan))
                out["pos_inf"] += int(np.count_nonzero(is_inf & ((x & np.uint8(0x80)) == 0)))
                out["neg_inf"] += int(np.count_nonzero(is_inf & ((x & np.uint8(0x80)) != 0)))
            if is_scale:
                is_zero_exp = exp == 0
                if np.any(is_zero_exp):
                    out["zero"] += int(np.count_nonzero(is_zero_exp & (frac == 0)))
                    out["subnormal"] += int(np.count_nonzero(is_zero_exp & (frac != 0)))
    elif dtype == "F8_E8M0":
        # OCP MX E8M0 unsigned power-of-two scale: 0xFF is NaN; no zero and no Inf; 0x00 is 2^-127 (FP32 subnormal).
        for start in range(0, buf.size, chunk_elems):
            x = buf[start : start + chunk_elems]
            out["nan"] += int(np.count_nonzero(x == np.uint8(0xFF)))
            if is_scale:
                out["subnormal"] += int(np.count_nonzero(x == np.uint8(0x00)))
    elif dtype == "BF16":
        u16 = buf.view("<u2")
        for start in range(0, u16.size, chunk_elems):
            x = u16[start : start + chunk_elems]
            if mag_hist is not None:
                mag_hist += np.bincount(x & 0x7FFF, minlength=_MAG_BINS)
            exp = x & 0x7F80
            frac = x & 0x007F
            is_nf = exp == 0x7F80
            if np.any(is_nf):
                is_nan = is_nf & (frac != 0)
                is_inf = is_nf & (frac == 0)
                out["nan"] += int(np.count_nonzero(is_nan))
                out["pos_inf"] += int(np.count_nonzero(is_inf & ((x & 0x8000) == 0)))
                out["neg_inf"] += int(np.count_nonzero(is_inf & ((x & 0x8000) != 0)))
            if is_scale:
                is_zero_exp = exp == 0
                if np.any(is_zero_exp):
                    out["zero"] += int(np.count_nonzero(is_zero_exp & (frac == 0)))
                    out["subnormal"] += int(np.count_nonzero(is_zero_exp & (frac != 0)))
    elif dtype == "F16":
        u16 = buf.view("<u2")
        for start in range(0, u16.size, chunk_elems):
            x = u16[start : start + chunk_elems]
            if mag_hist is not None:
                mag_hist += np.bincount(x & 0x7FFF, minlength=_MAG_BINS)
            exp = x & 0x7C00
            frac = x & 0x03FF
            is_nf = exp == 0x7C00
            if np.any(is_nf):
                is_nan = is_nf & (frac != 0)
                is_inf = is_nf & (frac == 0)
                out["nan"] += int(np.count_nonzero(is_nan))
                out["pos_inf"] += int(np.count_nonzero(is_inf & ((x & 0x8000) == 0)))
                out["neg_inf"] += int(np.count_nonzero(is_inf & ((x & 0x8000) != 0)))
            if is_scale:
                is_zero_exp = exp == 0
                if np.any(is_zero_exp):
                    out["zero"] += int(np.count_nonzero(is_zero_exp & (frac == 0)))
                    out["subnormal"] += int(np.count_nonzero(is_zero_exp & (frac != 0)))
    elif dtype in ("F32", "F64"):
        np_dt = np.float32 if dtype == "F32" else np.float64
        arr = buf.view(np_dt)
        bits = buf.view("<u4" if dtype == "F32" else "<u8")
        top_shift = 16 if dtype == "F32" else 48
        tiny = float(np.finfo(np_dt).tiny)
        for start in range(0, arr.size, chunk_elems):
            x = arr[start : start + chunk_elems]
            if mag_hist is not None:
                top = (bits[start : start + chunk_elems] >> top_shift) & 0x7FFF
                mag_hist += np.bincount(top.astype(np.intp), minlength=_MAG_BINS)
            out["nan"] += int(np.count_nonzero(np.isnan(x)))
            out["pos_inf"] += int(np.count_nonzero(np.isposinf(x)))
            out["neg_inf"] += int(np.count_nonzero(np.isneginf(x)))
            if is_scale:
                ax = np.abs(x)
                out["zero"] += int(np.count_nonzero(ax == 0.0))
                out["subnormal"] += int(np.count_nonzero((ax > 0.0) & (ax < tiny)))
    out["nonfinite"] = out["nan"] + out["pos_inf"] + out["neg_inf"]
    if mag_hist is not None:
        out.update(_outlier_scale_stats(mag_hist, dtype))
    return out


def _decode_group_floats_f32(
    raw_u8: np.ndarray | None,
    dtype: str | None,
    rows: int,
    n_groups: int,
) -> np.ndarray | None:
    """View a 2D BF16/F16/F32 scale or bias buffer ready for chunked float32 decoding."""
    if raw_u8 is None or dtype not in ("BF16", "F16", "F32"):
        return None
    if dtype == "F32":
        return raw_u8.view("<f4").reshape(rows, n_groups)
    if dtype == "F16":
        return raw_u8.view("<f2").reshape(rows, n_groups)
    return raw_u8.view("<u2").reshape(rows, n_groups)


def _slice_to_f32(arr: np.ndarray, dtype: str) -> np.ndarray:
    if dtype == "BF16":
        return (arr.astype(np.uint32) << np.uint32(16)).view(np.float32)
    return arr.astype(np.float32)


def _count_constant_4bit_groups(
    raw_u8: np.ndarray,
    scales_u8: np.ndarray | None,
    scales_dtype: str | None,
    biases_u8: np.ndarray | None,
    biases_dtype: str | None,
    weight_shape: list[int],
    scales_shape: list[int],
    row_chunk: int = 2048,
) -> tuple[int, int, int]:
    """Count constant 4-bit MLX packed groups, splitting all-zero decoded groups from nonzero dead groups.

    Returns (nonzero_constant_groups, all_zero_groups, total_groups).
    """
    if len(weight_shape) != 2 or len(scales_shape) != 2:
        return 0, 0, 0
    if scales_dtype is not None and scales_dtype not in ("BF16", "F16", "F32"):
        return 0, 0, 0
    rows, packed_cols = weight_shape
    s_rows, n_groups = scales_shape
    if rows != s_rows or n_groups <= 0 or packed_cols % n_groups != 0:
        return 0, 0, 0
    words_per_group = packed_cols // n_groups
    u32 = raw_u8.view("<u4").reshape(rows, packed_cols)

    s_view = _decode_group_floats_f32(scales_u8, scales_dtype, rows, n_groups)
    b_view = _decode_group_floats_f32(biases_u8, biases_dtype, rows, n_groups)

    nonzero_const = 0
    all_zero_const = 0
    total_groups = rows * n_groups
    for r0 in range(0, rows, row_chunk):
        r1 = min(rows, r0 + row_chunk)
        blk = u32[r0:r1].reshape(r1 - r0, n_groups, words_per_group)
        first_nib = (blk[:, :, 0] & np.uint32(0xF)).astype(np.uint32)
        rep_word = first_nib * np.uint32(0x11111111)
        all_same = np.all(blk == rep_word[:, :, None], axis=2)
        if not np.any(all_same):
            continue
        if s_view is not None and scales_dtype is not None:
            sc = _slice_to_f32(s_view[r0:r1], scales_dtype)
            if b_view is not None and biases_dtype is not None:
                bi = _slice_to_f32(b_view[r0:r1], biases_dtype)
                decoded = sc * first_nib.astype(np.float32) + bi
            else:
                decoded = sc * first_nib.astype(np.float32)
            is_zero = all_same & ((sc == 0.0) | (decoded == 0.0))
            all_zero_const += int(np.count_nonzero(is_zero))
            nonzero_const += int(np.count_nonzero(all_same & (~is_zero)))
        else:
            nonzero_const += int(np.count_nonzero(all_same))
    return nonzero_const, all_zero_const, total_groups


def resolve_safetensors_paths(target: Path) -> list[Path]:
    if target.is_file():
        return [target]
    if target.is_dir():
        files = sorted(target.glob("*.safetensors"))
        if not files:
            raise FileNotFoundError(f"No .safetensors files found in {target}")
        return files
    raise FileNotFoundError(f"Path not found: {target}")


def audit_weights(
    target: str | Path,
    *,
    per_tensor_hashes: bool = False,
    fail_on_zero_scales: bool = False,
    max_nonzero_constant_group_ratio: float = 0.01,
    token: str | None = None,
    workers: int = 4,
) -> dict[str, Any]:
    """Audit weights across local safetensors, local GGUF v2/v3, or remote hf:// / http(s):// URIs."""
    target_str = str(target)
    if target_str.startswith(("hf://", "http://", "https://")):
        if per_tensor_hashes:
            raise ValueError("per_tensor_hashes is not supported for partial-download remote HTTP Range scans")
        from .remote import audit_remote_weights

        return audit_remote_weights(
            target_str,
            token=token,
            fail_on_zero_scales=fail_on_zero_scales,
            workers=workers,
        )

    target_path = Path(target_str)
    if target_path.is_file() and target_path.suffix.lower() == ".gguf":
        from .gguf import audit_gguf_weights

        return audit_gguf_weights(target_path, fail_on_zero_scales=fail_on_zero_scales)
    if target_path.is_dir() and not list(target_path.glob("*.safetensors")) and list(target_path.glob("*.gguf")):
        from .gguf import audit_gguf_weights

        return audit_gguf_weights(target_path, fail_on_zero_scales=fail_on_zero_scales)

    shard_paths = resolve_safetensors_paths(target_path)
    config: dict[str, Any] = {}
    config_path = (target_path / "config.json") if target_path.is_dir() else (target_path.parent / "config.json")
    if config_path.is_file():
        try:
            config = json.loads(config_path.read_text(encoding="utf-8"))
        except Exception:
            config = {}

    total_tensors = 0
    total_file_bytes = 0
    total_payload_bytes = 0
    dtype_counts: dict[str, int] = {}
    nonfinite_tensors: dict[str, dict[str, int]] = {}
    invalid_scale_tensors: dict[str, dict[str, Any]] = {}
    zero_scale_tensors: dict[str, dict[str, int]] = {}
    subnormal_scale_tensors: dict[str, dict[str, int]] = {}
    outlier_scale_tensors: dict[str, dict[str, Any]] = {}
    outlier_bias_tensors: dict[str, dict[str, Any]] = {}
    unknown_dtype_tensors: dict[str, str] = {}
    value_scanned_tensors = 0
    constant_group_tensors: dict[str, dict[str, int]] = {}
    tensor_hashes: dict[str, str] = {}
    shard_summaries: list[dict[str, Any]] = []
    all_tensor_names: set[str] = set()
    all_tensor_specs: dict[str, dict[str, Any]] = {}
    seen_tensor_keys: set[str] = set()
    tensor_owners: dict[str, list[str]] = {}

    total_nonfinite = 0
    total_nan = 0
    total_pos_inf = 0
    total_neg_inf = 0
    total_invalid_scales = 0
    total_zero_scales = 0
    total_subnormal_scales = 0
    total_outlier_scales = 0
    total_outlier_biases = 0
    total_scale_elements = 0
    total_nonzero_constant_groups = 0
    total_all_zero_groups = 0
    total_checked_groups = 0
    layout_errors: list[str] = []

    quant_info = _detect_quant_config(config)
    inferred_scale_formats: dict[str, str] = {}
    quant_cfg = config.get("quantization")
    if not isinstance(quant_cfg, dict):
        quant_cfg = config.get("quantization_config")
    if not isinstance(quant_cfg, dict) and isinstance(config.get("text_config"), dict):
        tc = config["text_config"]
        quant_cfg = tc.get("quantization") if isinstance(tc.get("quantization"), dict) else tc.get("quantization_config")
    if not isinstance(quant_cfg, dict):
        quant_cfg = {}
    default_bits = quant_cfg.get("bits")
    default_group_size = quant_cfg.get("group_size")
    default_mode = quant_cfg.get("mode")

    for shard in shard_paths:
        data_offset, raw_header, metadata, header = read_safetensors_header(shard)
        file_bytes = shard.stat().st_size
        total_file_bytes += file_bytes
        header_sha256 = hashlib.sha256(raw_header).hexdigest()
        file_sha256 = sha256_file(shard)

        raw_mm = np.memmap(shard, mode="r", dtype=np.uint8, offset=data_offset)
        shard_payload_bytes = file_bytes - data_offset
        total_payload_bytes += shard_payload_bytes

        cursor = 0
        for name, spec in sorted(header.items(), key=lambda kv: kv[1]["data_offsets"][0]):
            lo, hi = spec["data_offsets"]
            dtype = spec["dtype"]
            shape = spec["shape"]
            expected = math.prod(shape) * DTYPE_WIDTH[dtype] if dtype in DTYPE_WIDTH else (hi - lo)
            if lo != cursor or (hi - lo) != expected:
                layout_errors.append(
                    f"{shard.name}:{name}: span [{lo},{hi}) expected [{cursor},{cursor+expected})"
                )
            cursor = hi
        if cursor != shard_payload_bytes:
            layout_errors.append(
                f"{shard.name}: payload span ends at {cursor}, file payload is {shard_payload_bytes}"
            )

        for name, spec in header.items():
            all_tensor_names.add(name)
            if name not in all_tensor_specs:
                all_tensor_specs[name] = {"dtype": spec["dtype"], "shape": spec["shape"]}
            tensor_owners.setdefault(name, []).append(shard.name)
            total_tensors += 1
            if name not in seen_tensor_keys:
                t_key = name
            else:
                base_key = f"{shard.name}:{name}"
                t_key = base_key
                dup_idx = 2
                while t_key in seen_tensor_keys:
                    t_key = f"{base_key}#{dup_idx}"
                    dup_idx += 1
            seen_tensor_keys.add(t_key)
            dtype = spec["dtype"]
            dtype_counts[dtype] = dtype_counts.get(dtype, 0) + 1
            lo, hi = spec["data_offsets"]
            buf = raw_mm[lo:hi]
            if per_tensor_hashes:
                tensor_hashes[t_key] = hashlib.sha256(buf.tobytes()).hexdigest()

            is_scale = _is_scale_tensor_name(name)
            scan_dtype: str | None = None
            use_nvfp4_ue4m3 = False
            if dtype in FLOAT_DTYPES:
                scan_dtype = dtype
                if dtype == "F8_E4M3" and is_scale and quant_info["nvfp4_ue4m3"]:
                    use_nvfp4_ue4m3 = True
                    inferred_scale_formats["F8_E4M3"] = "UE4M3"
            elif dtype == "U8" and is_scale and quant_info["mxfp4_e8m0"]:
                scan_dtype = "F8_E8M0"
                inferred_scale_formats["U8"] = "F8_E8M0"

            if dtype not in DTYPE_WIDTH:
                unknown_dtype_tensors[t_key] = dtype

            if scan_dtype is not None:
                value_scanned_tensors += 1
                is_quant_bias = _is_quant_bias_name(name, header)
                if use_nvfp4_ue4m3:
                    stats = _scan_float_bytes(buf, scan_dtype, is_scale=is_scale, nvfp4_unsigned_scale=True)
                elif is_quant_bias:
                    stats = _scan_float_bytes(buf, scan_dtype, is_scale=is_scale, check_outliers=True)
                else:
                    stats = _scan_float_bytes(buf, scan_dtype, is_scale=is_scale)
                n_elem = math.prod(spec["shape"])
                if stats["nonfinite"] > 0:
                    nonfinite_tensors[t_key] = {
                        "nonfinite": stats["nonfinite"],
                        "nan": stats["nan"],
                        "pos_inf": stats["pos_inf"],
                        "neg_inf": stats["neg_inf"],
                        "size": n_elem,
                    }
                    total_nonfinite += stats["nonfinite"]
                    total_nan += stats["nan"]
                    total_pos_inf += stats["pos_inf"]
                    total_neg_inf += stats["neg_inf"]
                inv_sign = stats.get("invalid_sign", 0)
                if inv_sign > 0:
                    invalid_scale_tensors[t_key] = {
                        "invalid_sign_scales": inv_sign,
                        "size": n_elem,
                        "dtype": dtype,
                        "format": "UE4M3",
                    }
                    total_invalid_scales += inv_sign
                if is_scale:
                    total_scale_elements += n_elem
                    if stats["zero"] > 0:
                        z_entry: dict[str, Any] = {
                            "zero": stats["zero"],
                            "size": n_elem,
                        }
                        z_struct = analyze_zero_scale_structure(
                            buf,
                            scan_dtype,
                            spec["shape"],
                            nvfp4_unsigned_scale=use_nvfp4_ue4m3,
                        )
                        z_entry.update(z_struct)
                        zero_scale_tensors[t_key] = z_entry
                        total_zero_scales += stats["zero"]
                    if stats["subnormal"] > 0:
                        subnormal_scale_tensors[t_key] = {
                            "subnormal": stats["subnormal"],
                            "size": n_elem,
                        }
                        total_subnormal_scales += stats["subnormal"]
                if stats.get("outlier", 0) > 0:
                    entry = {
                        "outlier": stats["outlier"],
                        "size": n_elem,
                        "largest_abs": stats["largest_abs"],
                        "median_abs": stats["median_abs"],
                    }
                    if is_scale:
                        outlier_scale_tensors[t_key] = entry
                        total_outlier_scales += stats["outlier"]
                    else:
                        outlier_bias_tensors[t_key] = entry
                        total_outlier_biases += stats["outlier"]

            if dtype == "U32" and name.endswith(".weight"):
                prefix = name[: -len(".weight")]
                scales_key = prefix + ".scales"
                biases_key = prefix + ".biases"
                if scales_key in header:
                    w_shape = spec["shape"]
                    s_shape = header[scales_key]["shape"]
                    s_dtype = header[scales_key]["dtype"]
                    layer_qcfg = quant_cfg.get(prefix) if isinstance(quant_cfg.get(prefix), dict) else None
                    gs = layer_qcfg.get("group_size", default_group_size) if layer_qcfg is not None else default_group_size
                    bits = layer_qcfg.get("bits", default_bits) if layer_qcfg is not None else default_bits
                    raw_mode = layer_qcfg.get("mode", default_mode) if layer_qcfg is not None else default_mode
                    mode = raw_mode.lower() if isinstance(raw_mode, str) else raw_mode
                    is_4bit = False
                    if (
                        mode in (None, "affine")
                        and s_dtype in ("BF16", "F16", "F32")
                        and len(w_shape) == 2
                        and len(s_shape) == 2
                        and s_shape[1] > 0
                    ):
                        if bits == 4:
                            is_4bit = True
                        elif bits is None and gs and (w_shape[1] * 32 == s_shape[1] * gs * 4):
                            is_4bit = True
                        elif bits is None and gs is None and (w_shape[1] == s_shape[1] * 8):
                            is_4bit = True
                    if is_4bit:
                        slo, shi = header[scales_key]["data_offsets"]
                        s_buf = raw_mm[slo:shi]
                        b_buf = None
                        b_dtype = None
                        if biases_key in header:
                            blo, bhi = header[biases_key]["data_offsets"]
                            b_buf = raw_mm[blo:bhi]
                            b_dtype = header[biases_key]["dtype"]
                        nz_c, z_c, tg = _count_constant_4bit_groups(
                            buf,
                            s_buf,
                            s_dtype,
                            b_buf,
                            b_dtype,
                            w_shape,
                            s_shape,
                        )
                        total_checked_groups += tg
                        total_nonzero_constant_groups += nz_c
                        total_all_zero_groups += z_c
                        if nz_c > 0 or z_c > 0:
                            constant_group_tensors[t_key] = {
                                "nonzero_constant_groups": nz_c,
                                "all_zero_groups": z_c,
                                "total_groups": tg,
                            }

        shard_summaries.append(
            {
                "file": shard.name,
                "file_bytes": file_bytes,
                "payload_bytes": shard_payload_bytes,
                "header_bytes": len(raw_header),
                "header_sha256": header_sha256,
                "file_sha256": file_sha256,
                "metadata": metadata,
                "tensor_count": len(header),
            }
        )

    # Validate local model.safetensors.index.json strictly against already-discovered shards (never open paths outside target_path).
    index_verified = False
    index_path = (target_path / "model.safetensors.index.json") if target_path.is_dir() else None
    if index_path is not None and index_path.is_file():
        index_errors: list[str] = []
        discovered_shards = {s.name for s in shard_paths}
        valid_weight_map: dict[str, str] = {}
        raw_index: bytes | None = None
        try:
            idx_size = index_path.stat().st_size
            if idx_size > _MAX_LOCAL_INDEX_BYTES:
                raise ValueError(
                    f"model.safetensors.index.json size {idx_size} exceeds maximum allowed {_MAX_LOCAL_INDEX_BYTES} bytes"
                )
            raw_index = index_path.read_bytes()
            idx_obj = _load_json_reject_dupes(raw_index)
            if not isinstance(idx_obj, dict):
                raise ValueError("model.safetensors.index.json must be a JSON object")
            raw_wm = idx_obj.get("weight_map")
            if not isinstance(raw_wm, dict) or not raw_wm:
                raise ValueError("model.safetensors.index.json must contain a non-empty 'weight_map' object")
            for t_name, shard_file in raw_wm.items():
                if not isinstance(t_name, str) or not t_name:
                    index_errors.append(f"invalid tensor key in model.safetensors.index.json: {t_name!r}")
                    continue
                try:
                    safe_shard = _validate_local_index_shard_path(shard_file)
                except ValueError as exc:
                    index_errors.append(str(exc))
                    continue
                valid_weight_map[t_name] = safe_shard
        except (OSError, UnicodeDecodeError, ValueError) as exc:
            index_errors.append(f"invalid model.safetensors.index.json: {exc}")

        if valid_weight_map:
            missing_shards = sorted(s for s in set(valid_weight_map.values()) if s not in discovered_shards)
            for s in missing_shards:
                index_errors.append(f"missing shard listed in model.safetensors.index.json: {s}")

            for t_name, owners in sorted(tensor_owners.items()):
                if len(owners) > 1:
                    index_errors.append(f"duplicate tensor key across shards: {t_name} in {', '.join(owners)}")

            expected_keys = set(valid_weight_map.keys())
            missing_keys = sorted(
                k for k in expected_keys if k not in all_tensor_names and valid_weight_map[k] in discovered_shards
            )
            extra_keys = sorted(all_tensor_names - expected_keys)
            wrong_shard = []
            for k in sorted(expected_keys & all_tensor_names):
                owners = tensor_owners[k]
                if len(owners) == 1 and owners[0] != valid_weight_map[k]:
                    wrong_shard.append(f"{k} (index={valid_weight_map[k]}, actual={owners[0]})")
                elif len(owners) > 1 and valid_weight_map[k] not in owners:
                    wrong_shard.append(f"{k} (index={valid_weight_map[k]}, actual={','.join(owners)})")

            if missing_keys:
                sample = ", ".join(missing_keys[:5])
                index_errors.append(
                    f"model.safetensors.index.json lists {len(missing_keys)} missing tensor(s) (e.g. {sample})"
                )
            if extra_keys:
                sample = ", ".join(extra_keys[:5])
                index_errors.append(
                    f"shards contain {len(extra_keys)} tensor(s) absent from model.safetensors.index.json (e.g. {sample})"
                )
            if wrong_shard:
                sample = ", ".join(wrong_shard[:5])
                index_errors.append(
                    f"{len(wrong_shard)} tensor(s) located in a different shard than model.safetensors.index.json ({sample})"
                )

        layout_errors.extend(index_errors)
        index_verified = len(index_errors) == 0

    tie_declared = _extract_tie_word_embeddings(config)
    has_lm_head = any(n.startswith("lm_head.") for n in all_tensor_names)
    tied_head_warning = bool(tie_declared is True and has_lm_head)
    zero_scale_forensics = build_zero_scale_forensics(zero_scale_tensors)
    config_contract_issues = verify_config_contract(config, all_tensor_specs, quant_info) if not layout_errors else []

    reasons: list[str] = []
    status = "PASS"
    if value_scanned_tensors == 0:
        # Nothing was read for NaN, Inf or bad scales, so PASS would be a claim with nothing behind it.
        status = "WARN"
        reasons.append(
            f"0 float or scale tensors found to inspect among {total_tensors:,} tensor(s); no values were checked"
        )
    if layout_errors:
        status = "FAIL"
        reasons.append(f"{len(layout_errors)} safetensors layout error(s)")
    if total_nonfinite > 0:
        status = "FAIL"
        reasons.append(
            f"{total_nonfinite:,} nonfinite value(s) across {len(nonfinite_tensors)} tensor(s) "
            f"(nan={total_nan:,}, +inf={total_pos_inf:,}, -inf={total_neg_inf:,})"
        )
    if total_invalid_scales > 0:
        status = "FAIL"
        reasons.append(
            f"{total_invalid_scales:,} invalid NVFP4 unsigned UE4M3 scale(s) with sign bit set across "
            f"{len(invalid_scale_tensors)} tensor(s)"
        )
    if config_contract_issues:
        fail_issues = [i for i in config_contract_issues if i.get("severity") == "FAIL"]
        warn_issues = [i for i in config_contract_issues if i.get("severity") != "FAIL"]
        if fail_issues:
            status = "FAIL"
            reasons.append(
                f"{len(fail_issues)} config.json quantization contract failure(s) "
                f"(e.g. {fail_issues[0]['message']})"
            )
        if warn_issues:
            if status == "PASS":
                status = "WARN"
            reasons.append(
                f"{len(warn_issues)} config.json quantization contract warning(s) "
                f"(e.g. {warn_issues[0]['message']})"
            )
    if total_zero_scales > 0:
        if fail_on_zero_scales:
            status = "FAIL"
        elif status == "PASS":
            status = "WARN"
        forensics_note = ""
        if zero_scale_forensics is not None and (
            zero_scale_forensics["structured_zero_scales"] + zero_scale_forensics["partial_zero_blocks"]
        ) > 0:
            forensics_note = (
                f" [{zero_scale_forensics['diagnosis']}: "
                f"{zero_scale_forensics['whole_zero_rows']:,} whole zero rows, "
                f"{zero_scale_forensics['whole_zero_cols']:,} whole zero cols, "
                f"{zero_scale_forensics['partial_zero_blocks']:,} partial zero blocks]"
            )
        reasons.append(
            f"{total_zero_scales:,} exact-zero scale(s) across {len(zero_scale_tensors)} tensor(s){forensics_note} "
            "(verify against BF16 source for legitimately all-zero rows/blocks)"
        )

    if total_subnormal_scales > 0:
        if status == "PASS":
            status = "WARN"
        reasons.append(
            f"{total_subnormal_scales:,} subnormal scale(s) across {len(subnormal_scale_tensors)} tensor(s)"
        )

    if total_outlier_scales > 0:
        if status == "PASS":
            status = "WARN"
        reasons.append(outlier_scale_reason(outlier_scale_tensors))
    if total_outlier_biases > 0:
        if status == "PASS":
            status = "WARN"
        reasons.append(outlier_scale_reason(outlier_bias_tensors, "bias value"))
    if unknown_dtype_tensors:
        if status == "PASS":
            status = "WARN"
        shown = ", ".join(f"{n} ({d})" for n, d in list(unknown_dtype_tensors.items())[:5])
        more = len(unknown_dtype_tensors) - min(len(unknown_dtype_tensors), 5)
        reasons.append(
            f"{len(unknown_dtype_tensors):,} tensor(s) have a dtype this tool does not know and were not checked: "
            f"{shown}" + (f" and {more:,} more" if more else "")
        )

    nz_ratio = (total_nonzero_constant_groups / total_checked_groups) if total_checked_groups else 0.0
    if nz_ratio > max_nonzero_constant_group_ratio:
        status = "FAIL"
        reasons.append(
            f"nonzero constant-code dead groups {total_nonzero_constant_groups:,}/{total_checked_groups:,} "
            f"({nz_ratio:.4%}) exceeds threshold {max_nonzero_constant_group_ratio:.2%}"
        )
    elif total_nonzero_constant_groups > 0 and status == "PASS":
        status = "WARN"
        reasons.append(
            f"{total_nonzero_constant_groups:,}/{total_checked_groups:,} nonzero constant-code dead groups"
        )
    if total_all_zero_groups > 0 and status == "PASS":
        reasons.append(
            f"info: {total_all_zero_groups:,}/{total_checked_groups:,} all-zero decoded groups (may be unused vocab/pruned)"
        )
    if tied_head_warning:
        if status == "PASS":
            status = "WARN"
        reasons.append("tie_word_embeddings=true but lm_head.* tensor present in safetensors")

    result: dict[str, Any] = {
        "gate": "weights",
        "format": "safetensors",
        "status": status,
        "target": str(target_path),
        "index_verified": index_verified,
        "reasons": reasons,
        "quant_config_detected": quant_info,
        "config_contract_issues": config_contract_issues,
        "zero_scale_forensics": zero_scale_forensics,
        "summary": {
            "shards": len(shard_paths),
            "index_verified": index_verified,
            "tensor_count": total_tensors,
            "scanned_tensors": value_scanned_tensors,
            "unknown_dtype_tensors": len(unknown_dtype_tensors),
            "file_bytes": total_file_bytes,
            "payload_bytes": total_payload_bytes,
            "dtype_counts": dtype_counts,
            "quant_config_detected": quant_info["detected"],
            "inferred_scale_formats": inferred_scale_formats,
            "config_contract_issues": len(config_contract_issues),
            "nonfinite_tensors": len(nonfinite_tensors),
            "nonfinite_total": total_nonfinite,
            "nan_total": total_nan,
            "pos_inf_total": total_pos_inf,
            "neg_inf_total": total_neg_inf,
            "invalid_scales": total_invalid_scales,
            "invalid_scale_tensors": len(invalid_scale_tensors),
            "scale_elements": total_scale_elements,
            "zero_scales": total_zero_scales,
            "zero_scale_tensors": len(zero_scale_tensors),
            "subnormal_scales": total_subnormal_scales,
            "subnormal_scale_tensors": len(subnormal_scale_tensors),
            "outlier_scales": total_outlier_scales,
            "outlier_scale_tensors": len(outlier_scale_tensors),
            "outlier_biases": total_outlier_biases,
            "outlier_bias_tensors": len(outlier_bias_tensors),
            "checked_4bit_groups": total_checked_groups,
            "constant_code_groups": total_nonzero_constant_groups + total_all_zero_groups,
            "nonzero_constant_groups": total_nonzero_constant_groups,
            "all_zero_groups": total_all_zero_groups,
            "nonzero_constant_group_ratio": nz_ratio,
            "tie_word_embeddings": tie_declared,
            "has_lm_head_tensor": has_lm_head,
        },
        "shards": shard_summaries,
        "layout_errors": layout_errors,
        "nonfinite_detail": nonfinite_tensors,
        "invalid_scale_detail": invalid_scale_tensors,
        "zero_scale_detail": zero_scale_tensors,
        "subnormal_scale_detail": subnormal_scale_tensors,
        "outlier_scale_detail": outlier_scale_tensors,
        "outlier_bias_detail": outlier_bias_tensors,
        "unknown_dtype_detail": unknown_dtype_tensors,
        "constant_group_detail": constant_group_tensors,
    }
    if per_tensor_hashes:
        result["tensor_sha256"] = tensor_hashes
    return result
