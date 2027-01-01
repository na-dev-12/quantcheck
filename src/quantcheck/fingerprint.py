"""Gate 5: Cross-device affine tie-break probe, weight diffing, and shard digests."""

from __future__ import annotations

import json
import platform
import sys
from collections.abc import Callable
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

from .weights import read_safetensors_header, resolve_safetensors_paths, sha256_file


_DIFF_ROW_CHUNK = 2048


def _raw_float_view_2d(raw: np.ndarray, dtype: str, rows: int, cols: int) -> np.ndarray:
    if dtype == "BF16":
        return raw.view("<u2").reshape(rows, cols)
    if dtype == "F16":
        return raw.view("<f2").reshape(rows, cols)
    if dtype == "F32":
        return raw.view("<f4").reshape(rows, cols)
    raise ValueError(f"Unsupported scale/bias dtype for diff: {dtype}")


def _to_f32(arr: np.ndarray, dtype: str) -> np.ndarray:
    if dtype == "BF16":
        return (arr.astype(np.uint32) << np.uint32(16)).view(np.float32)
    return arr.astype(np.float32)


def _bits(arr: np.ndarray) -> np.ndarray:
    """The same elements as unsigned integers, so a NaN equals the same NaN and +0.0 differs from -0.0."""
    return arr if arr.dtype.kind == "u" else arr.view(f"<u{arr.dtype.itemsize}")


def _differs(a: np.ndarray, a_dtype: str, b: np.ndarray, b_dtype: str) -> np.ndarray:
    """Where two scale or bias blocks differ: by bits for one dtype, by float32 value (NaN equal to NaN) for two."""
    if a_dtype == b_dtype:
        return _bits(a) != _bits(b)
    fa, fb = _to_f32(a, a_dtype), _to_f32(b, b_dtype)
    return (fa != fb) & ~(np.isnan(fa) & np.isnan(fb))


def run_affine_tiebreak_probe_mlx() -> dict[str, Any]:
    """Run the 64-element affine 4-bit tie-break witness on CPU and GPU streams.

    Row: [-58.5, 76.5, 40.5] + 61 zeros.
    Round-to-even (CPU std::rint): scale=-9.5625, bias=76.5, codes(col 2,3)=[4, 8], outputs=[38.25, 0.0]
    Round-half-away-from-zero (Metal round): scale=-8.5, bias=76.5, codes(col 2,3)=[4, 9], outputs=[42.5, 0.0]
    """
    import mlx.core as mx

    kw = dict(group_size=64, bits=4, mode="affine")
    row = mx.array([[-58.5, 76.5, 40.5] + [0.0] * 61], dtype=mx.bfloat16)
    x = mx.array([[0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]], dtype=mx.bfloat16)
    x = mx.pad(x, [(0, 0), (0, 60)])
    mx.eval(row, x)

    infer_stream = mx.default_device()
    streams: list[tuple[str, Any]] = [("cpu", mx.cpu)]
    if mx.metal.is_available() or str(mx.default_device()).startswith("Device(gpu"):
        streams.append(("gpu", mx.gpu))

    observations: dict[str, dict[str, Any]] = {}
    for name, stream in streams:
        w, s, b = mx.quantize(row, stream=stream, **kw)
        mx.eval(w, s, b)
        y = mx.quantized_matmul(x, w, s, b, transpose=True, stream=infer_stream, **kw)
        mx.eval(y)
        word0 = int(w[0, 0].item())
        code_col2 = (word0 >> 8) & 0xF
        code_col3 = (word0 >> 12) & 0xF
        scale_val = float(s.item())
        bias_val = float(b.item())
        out_vals = [float(v) for v in y[:, 0].tolist()]
        if scale_val == -9.5625 and code_col3 == 8:
            tie_rule = "ties_to_even"
        elif scale_val == -8.5 and code_col3 == 9:
            tie_rule = "ties_away_from_zero"
        else:
            tie_rule = "other"
        observations[name] = {
            "scale": scale_val,
            "bias": bias_val,
            "code_col2": code_col2,
            "code_col3": code_col3,
            "output_col2": out_vals[0],
            "output_col3": out_vals[1],
            "inferred_tie_rule": tie_rule,
        }

    diverges = False
    if "cpu" in observations and "gpu" in observations:
        diverges = (
            observations["cpu"]["scale"] != observations["gpu"]["scale"]
            or observations["cpu"]["code_col3"] != observations["gpu"]["code_col3"]
            or observations["cpu"]["output_col2"] != observations["gpu"]["output_col2"]
        )

    gpu_info: dict[str, Any] = {}
    try:
        if hasattr(mx, "device_info"):
            info = mx.device_info()
            gpu_info = {
                "architecture": info.get("architecture"),
                "device_name": info.get("device_name"),
            }
        elif hasattr(mx, "metal") and mx.metal.is_available():
            info = mx.metal.device_info()
            gpu_info = {
                "architecture": info.get("architecture"),
                "device_name": info.get("device_name"),
            }
    except Exception:
        gpu_info = {}

    return {
        "mlx_version": mx.__version__,
        "inference_stream": str(infer_stream),
        "gpu_info": gpu_info,
        "cpu_vs_gpu_diverges": diverges,
        "streams": observations,
    }


class _ShardSet:
    """Pin shard membership and metadata to detect concurrent changes during a diff."""

    def __init__(self, target: Path):
        self.target = target
        self.paths = resolve_safetensors_paths(target)
        self.index = target / "model.safetensors.index.json" if target.is_dir() else None
        self.before = self._state(self.paths)

    def _state(self, paths: list[Path]) -> dict[Path, tuple[int, ...]]:
        state = {}
        files = paths + ([self.index] if self.index and self.index.is_file() else [])
        for path in files:
            s = path.stat()
            state[path] = (s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns)
        return state

    def check(self) -> None:
        try:
            if self._state(resolve_safetensors_paths(self.target)) == self.before:
                return
        except FileNotFoundError:
            pass
        raise ValueError(f"Checkpoint changed during comparison: {self.target.name!r}")


def _index_shards(source: _ShardSet) -> tuple[dict[str, Any], Callable[[str], np.ndarray]]:
    header: dict[str, Any] = {}
    locations: dict[str, tuple[Path, int]] = {}
    for path in source.paths:
        offset, _, _, tensors = read_safetensors_header(path)
        for name, spec in tensors.items():
            if name in locations:
                raise ValueError(f"Duplicate tensor {name!r} in {locations[name][0].name!r} and {path.name!r}")
            header[name] = spec
            locations[name] = path, offset

    if source.index is not None and source.index in source.before:
        # Compare the index strictly against files already discovered; never open paths supplied by the index.
        try:
            index = json.loads(source.index.read_bytes())
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"Invalid JSON in {source.index.name!r} in {source.target.name!r}") from exc
        actual = {name: path.name for name, (path, _) in locations.items()}
        if not isinstance(index, dict) or index.get("weight_map") != actual:
            raise ValueError(f"Tensor ownership differs from {source.index.name!r} in {source.target.name!r}")

    # Bound cached shard mappings per side. Active tensor views can outlive eviction.
    @lru_cache(maxsize=4)
    def payload(path: Path) -> np.memmap:
        return np.memmap(path, mode="r", dtype=np.uint8)

    def raw(name: str) -> np.ndarray:
        path, offset = locations[name]
        lo, hi = header[name]["data_offsets"]
        data = payload(path)
        if not 0 <= lo <= hi <= len(data) - offset:
            raise ValueError(f"Invalid span for {name!r} in {path.name!r}")
        return data[offset + lo : offset + hi]

    return header, raw


def diff_quantized_safetensors(
    target_a: str | Path,
    target_b: str | Path,
    *,
    row_chunk: int = _DIFF_ROW_CHUNK,
) -> dict[str, Any]:
    """Compare two MLX 4-bit safetensors checkpoints by BOTH packed codes AND decoded float32 values.

    Separates:
      - changed_codes vs changed_decoded_f32
      - changed_value_same_code (same 4-bit nibble, different scale/bias!)
      - changed_code_same_value (different 4-bit nibble decoding to exact same float32 value, e.g. 0.0!)
    """
    return _compare_shards(_ShardSet(Path(target_a)), _ShardSet(Path(target_b)), row_chunk)


def _compare_shards(
    a: _ShardSet, b: _ShardSet, row_chunk: int = _DIFF_ROW_CHUNK, *, hashes_a: dict[Path, str] | None = None
) -> dict[str, Any]:
    if row_chunk < 1:
        raise ValueError(f"row_chunk must be >= 1, got {row_chunk}")
    hdr_a, raw_a = _index_shards(a)
    hdr_b, raw_b = _index_shards(b)
    if hdr_a.keys() != hdr_b.keys():
        raise ValueError("Checkpoints have different tensor name sets")

    total_matrices = 0
    total_positions = 0
    total_groups = 0
    changed_matrices = 0
    changed_groups = 0
    changed_scales = 0
    changed_biases = 0
    changed_codes = 0
    changed_decoded_f32 = 0
    changed_value_same_code = 0
    changed_code_same_value = 0
    changed_code_both_zero = 0
    a_only_zero = 0
    b_only_zero = 0
    both_zero = 0
    untouched_float_tensors = 0
    changed_float_tensors = 0

    # Preserve the first checkpoint's file order instead of jumping between
    # shards when layer names sort differently from the on-disk layout.
    quant_prefixes: list[str] = []
    for name, spec in hdr_a.items():
        if name.endswith(".weight") and (spec["dtype"] == "U32" or hdr_b[name]["dtype"] == "U32"):
            prefix = name[: -len(".weight")]
            if (prefix + ".scales") in hdr_a and (prefix + ".biases") in hdr_a:
                quant_prefixes.append(prefix)

    quant_keys = {
        p + suf for p in quant_prefixes for suf in (".weight", ".scales", ".biases")
    }

    for name in hdr_a:
        if name in quant_keys:
            continue
        if (
            hdr_a[name]["dtype"] == hdr_b[name]["dtype"]
            and hdr_a[name]["shape"] == hdr_b[name]["shape"]
            and np.array_equal(raw_a(name), raw_b(name))
        ):
            untouched_float_tensors += 1
        else:
            changed_float_tensors += 1

    shifts = (np.arange(8, dtype=np.uint32) * np.uint32(4))[None, None, :]

    for prefix in quant_prefixes:
        w_name = prefix + ".weight"
        s_name = prefix + ".scales"
        b_name = prefix + ".biases"

        if hdr_a[w_name]["dtype"] != "U32" or hdr_b[w_name]["dtype"] != "U32":
            raise ValueError(f"Dtype mismatch on {w_name!r}: {hdr_a[w_name]['dtype']} vs {hdr_b[w_name]['dtype']}")
        if hdr_a[w_name]["shape"] != hdr_b[w_name]["shape"]:
            raise ValueError(f"Shape mismatch on {w_name!r}")
        if hdr_a[s_name]["shape"] != hdr_b[s_name]["shape"]:
            raise ValueError(f"Shape mismatch on {s_name!r}")
        if hdr_a[b_name]["shape"] != hdr_b[b_name]["shape"]:
            raise ValueError(f"Shape mismatch on {b_name!r}")
        if hdr_a[b_name]["shape"] != hdr_a[s_name]["shape"]:
            raise ValueError(f"Shape mismatch between {s_name!r} and {b_name!r}")

        w_shape = hdr_a[w_name]["shape"]
        s_shape = hdr_a[s_name]["shape"]
        if len(w_shape) != 2 or len(s_shape) != 2:
            raise ValueError(f"Expected 2D quantized tensors for {prefix!r}")
        rows, packed_cols = w_shape
        s_rows, n_groups = s_shape
        if rows < 0 or packed_cols <= 0 or s_rows != rows or n_groups <= 0 or packed_cols % n_groups != 0:
            raise ValueError(f"Invalid quantized group geometry for {prefix!r}: weight={w_shape}, scales={s_shape}")
        words_per_group = packed_cols // n_groups
        group_size = words_per_group * 8

        total_matrices += 1
        total_groups += rows * n_groups
        total_positions += rows * n_groups * group_size

        sa_dt = hdr_a[s_name]["dtype"]
        sb_dt = hdr_b[s_name]["dtype"]
        ba_dt = hdr_a[b_name]["dtype"]
        bb_dt = hdr_b[b_name]["dtype"]

        wa_all = raw_a(w_name).view("<u4").reshape(rows, packed_cols)
        wb_all = raw_b(w_name).view("<u4").reshape(rows, packed_cols)
        sa_all = _raw_float_view_2d(raw_a(s_name), sa_dt, rows, n_groups)
        sb_all = _raw_float_view_2d(raw_b(s_name), sb_dt, rows, n_groups)
        ba_all = _raw_float_view_2d(raw_a(b_name), ba_dt, rows, n_groups)
        bb_all = _raw_float_view_2d(raw_b(b_name), bb_dt, rows, n_groups)

        if (
            sa_dt == sb_dt
            and ba_dt == bb_dt
            and np.array_equal(wa_all, wb_all)
            and np.array_equal(_bits(sa_all), _bits(sb_all))
            and np.array_equal(_bits(ba_all), _bits(bb_all))
        ):
            continue

        changed_matrices += 1
        for r0 in range(0, rows, row_chunk):
            r1 = min(rows, r0 + row_chunk)
            wa = wa_all[r0:r1]
            wb = wb_all[r0:r1]
            sa_blk = sa_all[r0:r1]
            sb_blk = sb_all[r0:r1]
            ba_blk = ba_all[r0:r1]
            bb_blk = bb_all[r0:r1]

            s_diff = _differs(sa_blk, sa_dt, sb_blk, sb_dt)
            b_diff = _differs(ba_blk, ba_dt, bb_blk, bb_dt)
            w_grp_diff = np.any((wa != wb).reshape(r1 - r0, n_groups, words_per_group), axis=2)
            g_diff = s_diff | b_diff | w_grp_diff

            changed_scales += int(np.count_nonzero(s_diff))
            changed_biases += int(np.count_nonzero(b_diff))
            changed_groups += int(np.count_nonzero(g_diff))

            if not np.any(g_diff):
                continue

            # Only unpack groups that actually differ in code, scale, or bias
            gi, gj = np.nonzero(g_diff)
            wa_g = wa.reshape(r1 - r0, n_groups, words_per_group)[gi, gj]
            wb_g = wb.reshape(r1 - r0, n_groups, words_per_group)[gi, gj]

            ca = ((wa_g[:, :, None] >> shifts) & np.uint32(0xF)).reshape(-1, group_size)
            cb = ((wb_g[:, :, None] >> shifts) & np.uint32(0xF)).reshape(-1, group_size)

            sa_f = _to_f32(sa_blk[gi, gj], sa_dt)[:, None]
            sb_f = _to_f32(sb_blk[gi, gj], sb_dt)[:, None]
            ba_f = _to_f32(ba_blk[gi, gj], ba_dt)[:, None]
            bb_f = _to_f32(bb_blk[gi, gj], bb_dt)[:, None]

            va = sa_f * ca.astype(np.float32) + ba_f
            vb = sb_f * cb.astype(np.float32) + bb_f

            code_diff = ca != cb
            val_diff = va != vb
            za = va == 0.0
            zb = vb == 0.0

            changed_codes += int(np.count_nonzero(code_diff))
            changed_decoded_f32 += int(np.count_nonzero(val_diff))
            changed_value_same_code += int(np.count_nonzero((~code_diff) & val_diff))
            cc_sv = code_diff & (~val_diff)
            changed_code_same_value += int(np.count_nonzero(cc_sv))
            changed_code_both_zero += int(np.count_nonzero(cc_sv & za & zb))
            a_only_zero += int(np.count_nonzero(za & (~zb)))
            b_only_zero += int(np.count_nonzero((~za) & zb))
            both_zero += int(np.count_nonzero(za & zb))

    # Legacy path and hash fields refer to the first file only.
    provenance: dict[str, Any] = {}
    for side, paths in (("a", a.paths), ("b", b.paths)):
        records = []
        for path in paths:
            cached = hashes_a.get(path) if side == "a" and hashes_a else None
            records.append({"path": str(path), "file_sha256": cached or sha256_file(path)})
        provenance[f"path_{side}"] = records[0]["path"]
        provenance[f"sha256_{side}"] = records[0]["file_sha256"]
        provenance[f"shards_{side}"] = records

    a.check()
    b.check()
    # PASS here means no scale, bias, code or other tensor differs between the two checkpoints. Anything else is WARN.
    identical = not (changed_scales or changed_biases or changed_codes or changed_decoded_f32 or changed_float_tensors)
    return {
        "gate": "fingerprint_diff",
        "status": "PASS" if identical else "WARN",
        **provenance,
        "summary": {
            "identical": identical,
            "matrices": total_matrices,
            "changed_matrices": changed_matrices,
            "groups": total_groups,
            "changed_groups": changed_groups,
            "positions": total_positions,
            "changed_scales": changed_scales,
            "changed_biases": changed_biases,
            "changed_codes": changed_codes,
            "changed_decoded_f32": changed_decoded_f32,
            "changed_value_same_code": changed_value_same_code,
            "changed_code_same_value": changed_code_same_value,
            "changed_code_both_zero": changed_code_both_zero,
            "changed_groups_a_only_zero": a_only_zero,
            "changed_groups_b_only_zero": b_only_zero,
            "changed_groups_both_zero": both_zero,
            "untouched_float_tensors": untouched_float_tensors,
            "changed_float_tensors": changed_float_tensors,
        },
    }


def audit_fingerprint(
    target: str | Path,
    *,
    compare_to: str | Path | None = None,
    run_mlx_probe: bool = False,
) -> dict[str, Any]:
    """Record shard digests, with an optional MLX tie-break probe and an optional decoded-weight diff."""
    target_path = Path(target)
    source = _ShardSet(target_path) if compare_to is not None else None
    shards = source.paths if source else resolve_safetensors_paths(target_path)
    shard_digests = []
    for s in shards:
        _, raw_hdr, meta, hdr = read_safetensors_header(s)
        import hashlib

        shard_digests.append(
            {
                "file": s.name,
                "file_bytes": s.stat().st_size,
                "file_sha256": sha256_file(s),
                "header_sha256": hashlib.sha256(raw_hdr).hexdigest(),
                "tensor_count": len(hdr),
                "metadata": meta,
            }
        )

    env_info: dict[str, Any] = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "numpy": np.__version__,
    }

    reasons: list[str] = []
    status = "PASS"
    mlx_probe: dict[str, Any] | None = None
    if run_mlx_probe:
        mlx_probe = run_affine_tiebreak_probe_mlx()
        env_info["mlx"] = mlx_probe["mlx_version"]
        if mlx_probe["cpu_vs_gpu_diverges"]:
            status = "WARN"
            reasons.append(
                "backend tie-break divergence detected on this machine: CPU (ties_to_even) "
                "and GPU (ties_away_from_zero) produce different 4-bit scales/codes from identical BF16 weights; "
                "pin and publish conversion_device in the model card"
            )

    diff_report: dict[str, Any] | None = None
    if source is not None and compare_to is not None:
        diff_report = _compare_shards(
            source,
            _ShardSet(Path(compare_to)),
            hashes_a={p: entry["file_sha256"] for p, entry in zip(shards, shard_digests)},
        )
        ds = diff_report["summary"]
        if not ds["identical"]:
            if status == "PASS":
                status = "WARN"
            reasons.append(
                f"the two checkpoints differ: {ds['changed_scales']:,} scale(s), {ds['changed_biases']:,} bias(es), "
                f"{ds['changed_codes']:,} 4-bit code(s) and {ds['changed_float_tensors']:,} other tensor(s) changed"
            )
        if diff_report["summary"]["changed_value_same_code"] > 0:
            reasons.append(
                f"diff found {diff_report['summary']['changed_value_same_code']:,} weight(s) "
                "whose decoded float32 value changed without changing their 4-bit code"
            )

    return {
        "gate": "fingerprint",
        "status": status,
        "target": str(target_path),
        "reasons": reasons,
        "environment": env_info,
        "shards": shard_digests,
        "mlx_tiebreak_probe": mlx_probe,
        "diff": diff_report,
    }
