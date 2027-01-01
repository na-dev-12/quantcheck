"""Native zero-copy GGUF v2/v3 binary tensor scanner (float, FP8, integer, and Q/K/IQ/TQ/MXFP4/NVFP4 super-block scales)."""

from __future__ import annotations

import math
import os
import struct
from pathlib import Path
from typing import Any

import numpy as np

from .weights import sha256_file

GGUF_MAGIC = b"GGUF"
_GGML_TYPE_IQ1_M = 29
_GGML_TYPE_MXFP4 = 39
_GGML_TYPE_NVFP4 = 40
_GGML_TYPE_F8_E4M3 = 43
_GGML_INT_TYPES = frozenset({24, 25, 26, 27})
_BLOCK_CHUNK = 1_048_576

# GGUF metadata value type IDs
_GGUF_SCALAR_FMT: dict[int, str] = {
    0: "<B",   # UINT8
    1: "<b",   # INT8
    2: "<H",   # UINT16
    3: "<h",   # INT16
    4: "<I",   # UINT32
    5: "<i",   # INT32
    6: "<f",   # FLOAT32
    7: "<?",   # BOOL
    10: "<Q",  # UINT64
    11: "<q",  # INT64
    12: "<d",  # FLOAT64
}

# ggml_type -> (name, block_elements, block_bytes, scale_offsets_fp16)
# scale_offsets_fp16 lists byte offsets within each block where an FP16 scale/min (d, dmin) sits.
GGML_TYPES: dict[int, tuple[str, int, int, tuple[int, ...]]] = {
    0: ("F32", 1, 4, ()),
    1: ("F16", 1, 2, ()),
    2: ("Q4_0", 32, 18, (0,)),
    3: ("Q4_1", 32, 20, (0, 2)),
    6: ("Q5_0", 32, 22, (0,)),
    7: ("Q5_1", 32, 24, (0, 2)),
    8: ("Q8_0", 32, 34, (0,)),
    9: ("Q8_1", 32, 36, (0, 2)),
    10: ("Q2_K", 256, 84, (80, 82)),
    11: ("Q3_K", 256, 110, (108,)),
    12: ("Q4_K", 256, 144, (0, 2)),
    13: ("Q5_K", 256, 176, (0, 2)),
    14: ("Q6_K", 256, 210, (208,)),
    15: ("Q8_K", 256, 292, ()),  # F32 d at offset 0 (handled specially)
    16: ("IQ2_XXS", 256, 66, (0,)),
    17: ("IQ2_XS", 256, 74, (0,)),
    18: ("IQ3_XXS", 256, 98, (0,)),
    19: ("IQ1_S", 256, 50, (0,)),
    20: ("IQ4_NL", 32, 18, (0,)),
    21: ("IQ3_S", 256, 110, (0,)),
    22: ("IQ2_S", 256, 82, (0,)),
    23: ("IQ4_XS", 256, 136, (0,)),
    24: ("I8", 1, 1, ()),
    25: ("I16", 1, 2, ()),
    26: ("I32", 1, 4, ()),
    27: ("I64", 1, 8, ()),
    28: ("F64", 1, 8, ()),
    _GGML_TYPE_IQ1_M: ("IQ1_M", 256, 56, ()),  # FP16 scale split across four words
    30: ("BF16", 1, 2, ()),
    34: ("TQ1_0", 256, 54, (52,)),  # BitNet ternary 1.58-bit: qs[48] + qh[4] + FP16 d
    35: ("TQ2_0", 256, 66, (64,)),  # BitNet ternary 2-bit: qs[64] + FP16 d
    _GGML_TYPE_MXFP4: ("MXFP4", 32, 17, ()),  # uint8 E8M0 e at offset 0 + qs[16]
    _GGML_TYPE_NVFP4: ("NVFP4", 64, 36, ()),  # uint8 UE4M3 d[4] at offsets 0..3 + qs[32]
    41: ("Q1_0", 128, 18, (0,)),  # FP16 d + qs[16]
    42: ("Q2_0", 64, 18, (0,)),  # FP16 d + qs[16]
    _GGML_TYPE_F8_E4M3: ("F8_E4M3", 1, 1, ()),  # OCP FP8 E4M3FN element-wise
    143: ("PTQ1_0", 128, 28, (26,)),  # Ternary group-128: qs[24] + qh[2] + FP16 d
}


def _read_exact(f: Any, n: int) -> bytes:
    # A corrupt length field can ask for exabytes. Compare with what is left in the file before reading.
    try:
        left = os.fstat(f.fileno()).st_size - f.tell()
    except (AttributeError, OSError):
        left = None
    if left is not None and n > left:
        raise ValueError(f"Unexpected EOF reading GGUF header (wanted {n} bytes, got {max(left, 0)})")
    buf = f.read(n)
    if len(buf) != n:
        raise ValueError(f"Unexpected EOF reading GGUF header (wanted {n} bytes, got {len(buf)})")
    return buf


def _read_str(f: Any) -> str:
    n = struct.unpack("<Q", _read_exact(f, 8))[0]
    return _read_exact(f, n).decode("utf-8", errors="replace")


def _read_kv_value(f: Any, vtype: int) -> Any:
    if vtype in _GGUF_SCALAR_FMT:
        fmt = _GGUF_SCALAR_FMT[vtype]
        return struct.unpack(fmt, _read_exact(f, struct.calcsize(fmt)))[0]
    if vtype == 8:  # STRING
        return _read_str(f)
    if vtype == 9:  # ARRAY
        elem_type, count = struct.unpack("<IQ", _read_exact(f, 12))
        if elem_type in _GGUF_SCALAR_FMT:
            sz = struct.calcsize(_GGUF_SCALAR_FMT[elem_type])
            # Skip large scalar arrays without materializing millions of Python ints
            if count > 64:
                f.seek(sz * count, 1)
                return f"<array[{count}]>"
            return [struct.unpack(_GGUF_SCALAR_FMT[elem_type], _read_exact(f, sz))[0] for _ in range(count)]
        if elem_type == 8:
            if count > 64:
                for _ in range(count):
                    slen = struct.unpack("<Q", _read_exact(f, 8))[0]
                    f.seek(slen, 1)
                return f"<str_array[{count}]>"
            return [_read_str(f) for _ in range(count)]
        return [_read_kv_value(f, elem_type) for _ in range(count)]
    raise ValueError(f"Unsupported GGUF metadata value type: {vtype}")


def parse_gguf_header(path: Path) -> tuple[int, int, dict[str, Any], list[dict[str, Any]]]:
    """Parse GGUF v2/v3 header and return (version, data_offset, metadata, tensors)."""
    with path.open("rb") as f:
        magic = _read_exact(f, 4)
        if magic != GGUF_MAGIC:
            raise ValueError(f"{path}: invalid GGUF magic {magic!r}")
        version, n_tensors, n_kv = struct.unpack("<IQQ", _read_exact(f, 20))
        if version not in (2, 3):
            raise ValueError(f"{path}: unsupported GGUF version {version}")

        metadata: dict[str, Any] = {}
        for _ in range(n_kv):
            key = _read_str(f)
            vtype = struct.unpack("<I", _read_exact(f, 4))[0]
            val = _read_kv_value(f, vtype)
            if not (isinstance(val, str) and val.startswith("<")):
                metadata[key] = val

        tensors: list[dict[str, Any]] = []
        for _ in range(n_tensors):
            name = _read_str(f)
            n_dims = struct.unpack("<I", _read_exact(f, 4))[0]
            dims = list(struct.unpack(f"<{n_dims}Q", _read_exact(f, 8 * n_dims)))
            ggml_type, offset = struct.unpack("<IQ", _read_exact(f, 12))
            tensors.append(
                {
                    "name": name,
                    "dims": dims,
                    "ggml_type": ggml_type,
                    "offset": offset,
                }
            )

        alignment = int(metadata.get("general.alignment", 32))
        if alignment <= 0:
            raise ValueError(f"{path}: invalid GGUF alignment {alignment}")
        pos = f.tell()
        rem = pos % alignment
        data_offset = pos if rem == 0 else pos + (alignment - rem)
    return version, data_offset, metadata, tensors


def _iq1_m_scales(blocks: np.ndarray) -> np.ndarray:
    """Collect the top nibble of each little-endian scale word, least significant first."""
    high = blocks[:, 49:56:2].astype(np.uint16)
    bits = (
        ((high[:, 0] >> 4) & 0x0F)
        | (high[:, 1] & 0xF0)
        | ((high[:, 2] & 0xF0) << 4)
        | ((high[:, 3] & 0xF0) << 8)
    )
    return bits.astype("<u2", copy=False)


def _scan_fp16_u16(u16: np.ndarray) -> dict[str, int]:
    exp = u16 & 0x7C00
    frac = u16 & 0x03FF
    is_nf = exp == 0x7C00
    nan = int(np.count_nonzero(is_nf & (frac != 0)))
    pos_inf = int(np.count_nonzero(is_nf & (frac == 0) & ((u16 & 0x8000) == 0)))
    neg_inf = int(np.count_nonzero(is_nf & (frac == 0) & ((u16 & 0x8000) != 0)))
    is_ze = exp == 0
    zero = int(np.count_nonzero(is_ze & (frac == 0)))
    subnormal = int(np.count_nonzero(is_ze & (frac != 0)))
    return {
        "nan": nan,
        "pos_inf": pos_inf,
        "neg_inf": neg_inf,
        "nonfinite": nan + pos_inf + neg_inf,
        "zero": zero,
        "subnormal": subnormal,
    }


def _scan_bf16_u16(u16: np.ndarray) -> dict[str, int]:
    exp = u16 & 0x7F80
    frac = u16 & 0x007F
    is_nf = exp == 0x7F80
    nan = int(np.count_nonzero(is_nf & (frac != 0)))
    pos_inf = int(np.count_nonzero(is_nf & (frac == 0) & ((u16 & 0x8000) == 0)))
    neg_inf = int(np.count_nonzero(is_nf & (frac == 0) & ((u16 & 0x8000) != 0)))
    is_ze = exp == 0
    zero = int(np.count_nonzero(is_ze & (frac == 0)))
    subnormal = int(np.count_nonzero(is_ze & (frac != 0)))
    return {
        "nan": nan,
        "pos_inf": pos_inf,
        "neg_inf": neg_inf,
        "nonfinite": nan + pos_inf + neg_inf,
        "zero": zero,
        "subnormal": subnormal,
    }


def _scan_f32_u32(u32: np.ndarray) -> dict[str, int]:
    exp = u32 & np.uint32(0x7F800000)
    frac = u32 & np.uint32(0x007FFFFF)
    is_nf = exp == np.uint32(0x7F800000)
    nan = int(np.count_nonzero(is_nf & (frac != 0)))
    pos_inf = int(np.count_nonzero(is_nf & (frac == 0) & ((u32 & np.uint32(0x80000000)) == 0)))
    neg_inf = int(np.count_nonzero(is_nf & (frac == 0) & ((u32 & np.uint32(0x80000000)) != 0)))
    is_ze = exp == 0
    zero = int(np.count_nonzero(is_ze & (frac == 0)))
    subnormal = int(np.count_nonzero(is_ze & (frac != 0)))
    return {
        "nan": nan,
        "pos_inf": pos_inf,
        "neg_inf": neg_inf,
        "nonfinite": nan + pos_inf + neg_inf,
        "zero": zero,
        "subnormal": subnormal,
    }


def _scan_f8_e4m3_u8(u8: np.ndarray) -> dict[str, int]:
    """Scan OCP FP8 E4M3FN bytes (0x7F and 0xFF are NaN; no Inf)."""
    ax = u8 & np.uint8(0x7F)
    nan = int(np.count_nonzero(ax == np.uint8(0x7F)))
    is_ze = (ax & np.uint8(0x78)) == 0
    zero = int(np.count_nonzero(ax == 0))
    subnormal = int(np.count_nonzero(is_ze & ((ax & np.uint8(0x07)) != 0)))
    return {
        "nan": nan,
        "pos_inf": 0,
        "neg_inf": 0,
        "nonfinite": nan,
        "zero": zero,
        "subnormal": subnormal,
    }


def _scan_mxfp4_e8m0_u8(u8: np.ndarray) -> dict[str, int]:
    """Scan MXFP4 E8M0 scale bytes (0xFF is NaN; no zero; 0..1 decode to FP32 subnormals under GGML_E8M0_TO_FP32_HALF)."""
    nan = int(np.count_nonzero(u8 == np.uint8(0xFF)))
    subnormal = int(np.count_nonzero(u8 < np.uint8(2)))
    return {
        "nan": nan,
        "pos_inf": 0,
        "neg_inf": 0,
        "nonfinite": nan,
        "zero": 0,
        "subnormal": subnormal,
    }


def _scan_nvfp4_ue4m3_u8(u8: np.ndarray) -> dict[str, int]:
    """Scan NVFP4 unsigned UE4M3 scale bytes: 0x7F/0xFF are NaN, 0x80..0xFE have an invalid sign bit."""
    is_nan = (u8 & np.uint8(0x7F)) == np.uint8(0x7F)
    is_neg_non_nan = ((u8 & np.uint8(0x80)) != 0) & (~is_nan)
    is_valid_unsigned = (u8 & np.uint8(0x80)) == 0
    nan = int(np.count_nonzero(is_nan))
    invalid_sign = int(np.count_nonzero(is_neg_non_nan))
    zero = int(np.count_nonzero(u8 == np.uint8(0x00)))
    subnormal = int(np.count_nonzero(is_valid_unsigned & (u8 > np.uint8(0x00)) & (u8 < np.uint8(0x08))))
    return {
        "nan": nan,
        "pos_inf": 0,
        "neg_inf": 0,
        "nonfinite": nan,
        "invalid_sign": invalid_sign,
        "zero": zero,
        "subnormal": subnormal,
    }


def _alloc_tensor_key(seen: set[str], shard_name: str, tensor_name: str) -> str:
    """Return a unique, consistent detail key for a tensor across all detail dicts in a scan."""
    if tensor_name not in seen:
        seen.add(tensor_name)
        return tensor_name
    base = f"{shard_name}:{tensor_name}"
    if base not in seen:
        seen.add(base)
        return base
    idx = 2
    while f"{base}#{idx}" in seen:
        idx += 1
    key = f"{base}#{idx}"
    seen.add(key)
    return key


def audit_gguf_weights(
    target: str | Path,
    *,
    fail_on_zero_scales: bool = False,
) -> dict[str, Any]:
    """Zero-copy memmap audit of one or more GGUF v2/v3 files for NaN/Inf/zero super-block scales."""
    target_path = Path(target)
    if target_path.is_file():
        files = [target_path]
    elif target_path.is_dir():
        files = sorted(target_path.glob("*.gguf"))
        if not files:
            raise FileNotFoundError(f"No .gguf files found in {target_path}")
    else:
        raise FileNotFoundError(f"GGUF path not found: {target_path}")

    total_tensors = 0
    value_checked_tensors = 0
    total_file_bytes = 0
    total_blocks_checked = 0
    total_scales_checked = 0
    total_nonfinite = 0
    total_nan = 0
    total_pos_inf = 0
    total_neg_inf = 0
    total_zero_scales = 0
    total_subnormal_scales = 0
    total_invalid_scales = 0
    type_counts: dict[str, int] = {}
    unknown_tensors: list[dict[str, Any]] = []
    seen_tensor_keys: set[str] = set()
    nonfinite_detail: dict[str, dict[str, Any]] = {}
    invalid_scale_detail: dict[str, dict[str, Any]] = {}
    zero_scale_detail: dict[str, dict[str, Any]] = {}
    subnormal_scale_detail: dict[str, dict[str, Any]] = {}
    layout_errors: list[str] = []
    shard_summaries: list[dict[str, Any]] = []
    block_chunk = _BLOCK_CHUNK

    for shard in files:
        file_bytes = shard.stat().st_size
        total_file_bytes += file_bytes
        version, data_offset, metadata, tensors = parse_gguf_header(shard)
        mm = np.memmap(shard, mode="r", dtype=np.uint8, offset=data_offset)
        payload_len = file_bytes - data_offset

        for t in tensors:
            total_tensors += 1
            name = t["name"]
            t_key = _alloc_tensor_key(seen_tensor_keys, shard.name, name)
            gtype = t["ggml_type"]
            dims = t["dims"]
            n_elems = math.prod(dims) if dims else 0
            if gtype not in GGML_TYPES:
                tname = f"UNKNOWN_{gtype}"
                type_counts[tname] = type_counts.get(tname, 0) + 1
                unknown_tensors.append({"shard": shard.name, "name": name, "ggml_type": gtype})
                continue

            tname, blk_elems, blk_bytes, scale_offsets = GGML_TYPES[gtype]
            type_counts[tname] = type_counts.get(tname, 0) + 1
            if n_elems % blk_elems != 0:
                layout_errors.append(f"{shard.name}:{name}: elements {n_elems} not divisible by block size {blk_elems}")
                continue
            n_blocks = n_elems // blk_elems
            n_bytes = n_blocks * blk_bytes
            lo = t["offset"]
            hi = lo + n_bytes
            if hi > payload_len:
                layout_errors.append(f"{shard.name}:{name}: span [{lo},{hi}) exceeds payload {payload_len}")
                continue

            raw = mm[lo:hi]
            value_checked = True
            if gtype in _GGML_INT_TYPES:
                # Exact integer element span already verified above; integers cannot encode NaN/Inf.
                continue
            elif gtype == 0:  # F32
                arr = raw.view("<f4")
                nan = int(np.count_nonzero(np.isnan(arr)))
                pinf = int(np.count_nonzero(np.isposinf(arr)))
                ninf = int(np.count_nonzero(np.isneginf(arr)))
                nf = nan + pinf + ninf
                if nf:
                    nonfinite_detail[t_key] = {
                        "nonfinite": nf,
                        "nan": nan,
                        "pos_inf": pinf,
                        "neg_inf": ninf,
                        "size": n_elems,
                    }
                    total_nonfinite += nf
                    total_nan += nan
                    total_pos_inf += pinf
                    total_neg_inf += ninf
            elif gtype == 1:  # F16
                st = _scan_fp16_u16(raw.view("<u2"))
                if st["nonfinite"]:
                    nonfinite_detail[t_key] = {
                        **{k: st[k] for k in ("nonfinite", "nan", "pos_inf", "neg_inf")},
                        "size": n_elems,
                    }
                    total_nonfinite += st["nonfinite"]
                    total_nan += st["nan"]
                    total_pos_inf += st["pos_inf"]
                    total_neg_inf += st["neg_inf"]
            elif gtype == 30:  # BF16
                st = _scan_bf16_u16(raw.view("<u2"))
                if st["nonfinite"]:
                    nonfinite_detail[t_key] = {
                        **{k: st[k] for k in ("nonfinite", "nan", "pos_inf", "neg_inf")},
                        "size": n_elems,
                    }
                    total_nonfinite += st["nonfinite"]
                    total_nan += st["nan"]
                    total_pos_inf += st["pos_inf"]
                    total_neg_inf += st["neg_inf"]
            elif gtype == 28:  # F64
                arr = raw.view("<f8")
                nan = int(np.count_nonzero(np.isnan(arr)))
                pinf = int(np.count_nonzero(np.isposinf(arr)))
                ninf = int(np.count_nonzero(np.isneginf(arr)))
                nf = nan + pinf + ninf
                if nf:
                    nonfinite_detail[t_key] = {
                        "nonfinite": nf,
                        "nan": nan,
                        "pos_inf": pinf,
                        "neg_inf": ninf,
                        "size": n_elems,
                    }
                    total_nonfinite += nf
                    total_nan += nan
                    total_pos_inf += pinf
                    total_neg_inf += ninf
            elif gtype == _GGML_TYPE_F8_E4M3:  # F8_E4M3 (element-wise OCP E4M3FN)
                nan = 0
                elem_chunk = block_chunk * 4
                for e0 in range(0, n_elems, elem_chunk):
                    st = _scan_f8_e4m3_u8(raw[e0 : e0 + elem_chunk])
                    nan += st["nan"]
                if nan:
                    nonfinite_detail[t_key] = {
                        "nonfinite": nan,
                        "nan": nan,
                        "pos_inf": 0,
                        "neg_inf": 0,
                        "size": n_elems,
                        "ggml_type": tname,
                    }
                    total_nonfinite += nan
                    total_nan += nan
            elif gtype == _GGML_TYPE_MXFP4:  # MXFP4 (32 elems, 17 bytes: E8M0 e at offset 0)
                blks = raw.reshape(n_blocks, blk_bytes)
                total_blocks_checked += n_blocks
                total_scales_checked += n_blocks
                nan = subnormals = 0
                for b0 in range(0, n_blocks, block_chunk):
                    st = _scan_mxfp4_e8m0_u8(blks[b0 : b0 + block_chunk, 0])
                    nan += st["nan"]
                    subnormals += st["subnormal"]
                if nan:
                    nonfinite_detail[t_key] = {
                        "nonfinite": nan,
                        "nan": nan,
                        "pos_inf": 0,
                        "neg_inf": 0,
                        "size": n_blocks,
                        "ggml_type": tname,
                    }
                    total_nonfinite += nan
                    total_nan += nan
                if subnormals:
                    subnormal_scale_detail[t_key] = {
                        "subnormal": subnormals,
                        "size": n_blocks,
                        "ggml_type": tname,
                    }
                    total_subnormal_scales += subnormals
            elif gtype == _GGML_TYPE_NVFP4:  # NVFP4 (64 elems, 36 bytes: 4 UE4M3 scales at offsets 0..3)
                blks = raw.reshape(n_blocks, blk_bytes)
                total_blocks_checked += n_blocks
                n_scales = n_blocks * 4
                total_scales_checked += n_scales
                nan = inv_sign = zeros = subnormals = 0
                for b0 in range(0, n_blocks, block_chunk):
                    st = _scan_nvfp4_ue4m3_u8(blks[b0 : b0 + block_chunk, 0:4].ravel())
                    nan += st["nan"]
                    inv_sign += st["invalid_sign"]
                    zeros += st["zero"]
                    subnormals += st["subnormal"]
                if nan:
                    nonfinite_detail[t_key] = {
                        "nonfinite": nan,
                        "nan": nan,
                        "pos_inf": 0,
                        "neg_inf": 0,
                        "size": n_scales,
                        "ggml_type": tname,
                    }
                    total_nonfinite += nan
                    total_nan += nan
                if inv_sign:
                    invalid_scale_detail[t_key] = {
                        "invalid_sign_scales": inv_sign,
                        "size": n_scales,
                        "ggml_type": tname,
                    }
                    total_invalid_scales += inv_sign
                if zeros:
                    zero_scale_detail[t_key] = {
                        "zero": zeros,
                        "size": n_scales,
                        "ggml_type": tname,
                    }
                    total_zero_scales += zeros
                if subnormals:
                    subnormal_scale_detail[t_key] = {
                        "subnormal": subnormals,
                        "size": n_scales,
                        "ggml_type": tname,
                    }
                    total_subnormal_scales += subnormals
            elif gtype == 15:  # Q8_K (F32 d at offset 0)
                blks = raw.reshape(n_blocks, blk_bytes)
                total_blocks_checked += n_blocks
                total_scales_checked += n_blocks
                nan = pinf = ninf = zeros = subnormals = 0
                for b0 in range(0, n_blocks, block_chunk):
                    d_u32 = np.ascontiguousarray(blks[b0 : b0 + block_chunk, 0:4]).view("<u4").ravel()
                    st = _scan_f32_u32(d_u32)
                    nan += st["nan"]
                    pinf += st["pos_inf"]
                    ninf += st["neg_inf"]
                    zeros += st["zero"]
                    subnormals += st["subnormal"]
                nf = nan + pinf + ninf
                if nf:
                    nonfinite_detail[t_key] = {
                        "nonfinite": nf,
                        "nan": nan,
                        "pos_inf": pinf,
                        "neg_inf": ninf,
                        "size": n_blocks,
                        "ggml_type": tname,
                    }
                    total_nonfinite += nf
                    total_nan += nan
                    total_pos_inf += pinf
                    total_neg_inf += ninf
                if zeros:
                    zero_scale_detail[t_key] = {
                        "zero": zeros,
                        "size": n_blocks,
                        "ggml_type": tname,
                    }
                    total_zero_scales += zeros
                if subnormals:
                    subnormal_scale_detail[t_key] = {
                        "subnormal": subnormals,
                        "size": n_blocks,
                        "ggml_type": tname,
                    }
                    total_subnormal_scales += subnormals
            elif gtype == _GGML_TYPE_IQ1_M or scale_offsets:
                # Quantized super-blocks with FP16 d (and optionally dmin), including split-scale IQ1_M
                blks = raw.reshape(n_blocks, blk_bytes)
                total_blocks_checked += n_blocks
                t_nf = t_nan = t_pinf = t_ninf = t_zero = t_sub = 0
                fields = 1 if gtype == _GGML_TYPE_IQ1_M else len(scale_offsets)
                for field in range(fields):
                    for b0 in range(0, n_blocks, block_chunk):
                        chunk = blks[b0 : b0 + block_chunk]
                        if gtype == _GGML_TYPE_IQ1_M:
                            u16 = _iq1_m_scales(chunk)
                        else:
                            off = scale_offsets[field]
                            u16 = np.ascontiguousarray(chunk[:, off : off + 2]).view("<u2").ravel()
                        st = _scan_fp16_u16(u16)
                        total_scales_checked += int(u16.size)
                        t_nf += st["nonfinite"]
                        t_nan += st["nan"]
                        t_pinf += st["pos_inf"]
                        t_ninf += st["neg_inf"]
                        t_zero += st["zero"]
                        t_sub += st["subnormal"]
                if t_nf:
                    nonfinite_detail[t_key] = {
                        "nonfinite": t_nf,
                        "nan": t_nan,
                        "pos_inf": t_pinf,
                        "neg_inf": t_ninf,
                        "size": n_blocks * fields,
                        "ggml_type": tname,
                    }
                    total_nonfinite += t_nf
                    total_nan += t_nan
                    total_pos_inf += t_pinf
                    total_neg_inf += t_ninf
                if t_zero:
                    zero_scale_detail[t_key] = {
                        "zero": t_zero,
                        "size": n_blocks * fields,
                        "ggml_type": tname,
                    }
                    total_zero_scales += t_zero
                if t_sub:
                    subnormal_scale_detail[t_key] = {
                        "subnormal": t_sub,
                        "size": n_blocks * fields,
                        "ggml_type": tname,
                    }
                    total_subnormal_scales += t_sub
            else:
                # Knowing a block's size does not mean we checked its values.
                value_checked = False
                unknown_tensors.append({"shard": shard.name, "name": name, "ggml_type": gtype})
            if value_checked and n_elems > 0:
                value_checked_tensors += 1

        shard_summaries.append(
            {
                "file": shard.name,
                "gguf_version": version,
                "file_bytes": file_bytes,
                "file_sha256": sha256_file(shard),
                "tensor_count": len(tensors),
                "architecture": metadata.get("general.architecture"),
                "file_type": metadata.get("general.file_type"),
            }
        )

    reasons: list[str] = []
    info_notes: list[str] = []
    status = "PASS"
    if value_checked_tensors == 0:
        # Nothing was read for NaN, Inf or bad scales, so PASS would be a claim with nothing behind it.
        status = "WARN"
        reasons.append(
            f"0 float tensors or block scales found to inspect among {total_tensors:,} tensor(s); no values were checked"
        )
    if layout_errors:
        status = "FAIL"
        reasons.append(f"{len(layout_errors)} GGUF layout error(s)")
    if total_nonfinite > 0:
        status = "FAIL"
        reasons.append(
            f"{total_nonfinite:,} nonfinite GGUF value(s)/super-block scale(s) across {len(nonfinite_detail)} tensor(s) "
            f"(nan={total_nan:,}, +inf={total_pos_inf:,}, -inf={total_neg_inf:,})"
        )
    if total_invalid_scales > 0:
        status = "FAIL"
        reasons.append(
            f"{total_invalid_scales:,} invalid NVFP4 unsigned UE4M3 scale(s) with sign bit set across "
            f"{len(invalid_scale_detail)} tensor(s)"
        )
    if total_zero_scales > 0:
        if fail_on_zero_scales:
            status = "FAIL"
        elif status == "PASS":
            status = "WARN"
        reasons.append(
            f"{total_zero_scales:,} exact-zero super-block scale(s) across {len(zero_scale_detail)} tensor(s) "
            "(may include legitimately all-zero blocks/rows)"
        )
    if total_subnormal_scales > 0:
        # Finite FP16/F32 subnormal scales are common in valid GGUF checkpoints; report separately without WARN.
        info_notes.append(
            f"{total_subnormal_scales:,} finite subnormal super-block scale(s) across "
            f"{len(subnormal_scale_detail)} tensor(s) (informational; finite)"
        )

    if unknown_tensors:
        if status == "PASS":
            status = "WARN"
        reasons.append(
            f"{len(unknown_tensors)} tensor(s) skipped without a supported GGUF value check "
            "(coverage is partial for unscanned layouts)"
        )

    return {
        "gate": "weights",
        "format": "gguf",
        "experimental": True,
        "status": status,
        "target": str(target_path),
        "reasons": reasons,
        "info_notes": info_notes,
        "summary": {
            "shards": len(files),
            "tensor_count": total_tensors,
            "scanned_tensors": value_checked_tensors,
            "unknown_tensor_count": len(unknown_tensors),
            "file_bytes": total_file_bytes,
            "dtype_counts": type_counts,
            "checked_quant_blocks": total_blocks_checked,
            "scale_elements": total_scales_checked,
            "nonfinite_tensors": len(nonfinite_detail),
            "nonfinite_total": total_nonfinite,
            "nan_total": total_nan,
            "pos_inf_total": total_pos_inf,
            "neg_inf_total": total_neg_inf,
            "invalid_scales": total_invalid_scales,
            "invalid_scale_tensors": len(invalid_scale_detail),
            "zero_scales": total_zero_scales,
            "zero_scale_tensors": len(zero_scale_detail),
            "subnormal_scales": total_subnormal_scales,
            "subnormal_scale_tensors": len(subnormal_scale_detail),
            # Legacy compatibility alias for checked_quant_blocks (counts all scanned
            # quantized super-blocks across Q/K/IQ types, not only 4-bit groups).
            "checked_4bit_groups": total_blocks_checked,
            "constant_code_groups": 0,
        },
        "shards": shard_summaries,
        "layout_errors": layout_errors,
        "unknown_tensors": unknown_tensors,
        "nonfinite_detail": nonfinite_detail,
        "invalid_scale_detail": invalid_scale_detail,
        "zero_scale_detail": zero_scale_detail,
        "subnormal_scale_detail": subnormal_scale_detail,
    }
