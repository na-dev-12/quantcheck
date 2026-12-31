"""Row-structured dead-neuron vs. quantizer-corruption forensics for exact-zero scale tensors."""

from __future__ import annotations

import hashlib
import math
import re
from typing import Any

import numpy as np

# Matches common MoE tensor naming patterns across Qwen, Mixtral, DeepSeek, MiniMax, Gemma, Llama:
# e.g. model.language_model.layers.0.mlp.experts.25.gate_proj.weight_scale
#      language_model.model.layers.48.block_sparse_moe.experts.108.w1.weight_scale
_MOE_EXPERT_RE = re.compile(
    r"(?:^|\.)layers\.(\d+)\.(?:[^.]+\.)*experts\.(\d+)\.([^.]+)\."
)


def _zero_mask_chunk(
    buf: np.ndarray,
    dtype: str,
    *,
    nvfp4_unsigned_scale: bool = False,
) -> np.ndarray:
    """Return a 1D boolean mask indicating exact-zero scale elements for a raw uint8 slice."""
    if dtype == "F8_E4M3":
        if nvfp4_unsigned_scale:
            return buf == np.uint8(0x00)
        return (buf & np.uint8(0x7F)) == np.uint8(0x00)
    if dtype == "F8_E5M2":
        return (buf & np.uint8(0x7F)) == np.uint8(0x00)
    if dtype == "F8_E8M0":
        return np.zeros(buf.size, dtype=bool)
    if dtype == "BF16":
        u16 = buf.view("<u2")
        return (u16 & np.uint16(0x7FFF)) == np.uint16(0x0000)
    if dtype == "F16":
        u16 = buf.view("<u2")
        return (u16 & np.uint16(0x7FFF)) == np.uint16(0x0000)
    if dtype == "F32":
        return buf.view("<f4") == 0.0
    if dtype == "F64":
        return buf.view("<f8") == 0.0
    return np.zeros(0, dtype=bool)


def _elem_width(dtype: str) -> int:
    if dtype in ("F8_E4M3", "F8_E5M2", "F8_E8M0"):
        return 1
    if dtype in ("BF16", "F16"):
        return 2
    if dtype == "F32":
        return 4
    if dtype == "F64":
        return 8
    return 0


def _analyze_2d_slice(
    raw_2d_u8: np.ndarray,
    dtype: str,
    rows: int,
    cols: int,
    *,
    nvfp4_unsigned_scale: bool = False,
    row_chunk: int = 4096,
) -> dict[str, Any]:
    """Partition exact-zero scales in a 2D [rows, cols] tensor into whole rows, whole cols, and partial blocks."""
    ew = _elem_width(dtype)
    row_stride = cols * ew
    col_all_zero = np.ones(cols, dtype=bool)
    whole_row_indices: list[int] = []
    row_zero_counts = np.zeros(rows, dtype=np.int64)
    total_zeros = 0

    for r0 in range(0, rows, row_chunk):
        r1 = min(rows, r0 + row_chunk)
        chunk_u8 = raw_2d_u8[r0 * row_stride : r1 * row_stride]
        z = _zero_mask_chunk(chunk_u8, dtype, nvfp4_unsigned_scale=nvfp4_unsigned_scale).reshape(r1 - r0, cols)
        rzc = z.sum(axis=1, dtype=np.int64)
        row_zero_counts[r0:r1] = rzc
        total_zeros += int(rzc.sum())
        wr_local = np.nonzero(rzc == cols)[0]
        if wr_local.size:
            whole_row_indices.extend((wr_local + r0).tolist())
        if np.any(col_all_zero):
            col_all_zero &= np.all(z, axis=0)

    r_z = len(whole_row_indices)
    c_z = int(np.count_nonzero(col_all_zero))
    whole_zero_col_indices = np.nonzero(col_all_zero)[0].tolist() if c_z else []

    whole_zero_row_scales = r_z * cols
    whole_zero_col_scales = c_z * rows
    # Inclusion-exclusion: cells in both a whole zero row and a whole zero col are counted once.
    structured_zero_scales = whole_zero_row_scales + whole_zero_col_scales - (r_z * c_z)
    partial_zero_blocks = total_zeros - structured_zero_scales

    # Every non-all-zero row contains c_z zeros from col_all_zero; any excess zero is an isolated partial block.
    partial_zero_rows = int(np.count_nonzero((row_zero_counts < cols) & (row_zero_counts > c_z)))

    row_hash: str | None = None
    if r_z > 0:
        row_hash = hashlib.sha256(",".join(str(i) for i in whole_row_indices).encode("ascii")).hexdigest()[:16]
    col_hash: str | None = None
    if c_z > 0:
        col_hash = hashlib.sha256(",".join(str(i) for i in whole_zero_col_indices).encode("ascii")).hexdigest()[:16]

    return {
        "total_zeros": total_zeros,
        "total_rows": rows,
        "blocks_per_row": cols,
        "whole_zero_rows": r_z,
        "whole_zero_cols": c_z,
        "whole_zero_row_scales": whole_zero_row_scales,
        "whole_zero_col_scales": whole_zero_col_scales,
        "structured_zero_scales": structured_zero_scales,
        "partial_zero_rows": partial_zero_rows,
        "partial_zero_blocks": partial_zero_blocks,
        "whole_zero_row_hash": row_hash,
        "whole_zero_col_hash": col_hash,
        "whole_zero_col_indices_sample": whole_zero_col_indices[:16],
    }


def analyze_zero_scale_structure(
    buf: np.ndarray,
    dtype: str,
    shape: list[int],
    *,
    nvfp4_unsigned_scale: bool = False,
    row_chunk: int = 4096,
) -> dict[str, Any]:
    """Analyze exact-zero scale spatial structure for 2D [out, blocks] or 3D [experts, out, blocks] scale tensors."""
    ew = _elem_width(dtype)
    if ew == 0 or not shape or math.prod(shape) == 0:
        return {"shape": list(shape), "structure": "unstructured_1d_or_scalar"}

    if len(shape) == 2 and shape[0] >= 1 and shape[1] >= 2:
        rows, cols = int(shape[0]), int(shape[1])
        st = _analyze_2d_slice(
            buf, dtype, rows, cols, nvfp4_unsigned_scale=nvfp4_unsigned_scale, row_chunk=row_chunk
        )
        classification = _classify_tensor_zeros(st["structured_zero_scales"], st["partial_zero_blocks"])
        return {
            "shape": [rows, cols],
            "structure": "2d_matrix",
            "total_rows": rows,
            "blocks_per_row": cols,
            "whole_zero_rows": st["whole_zero_rows"],
            "whole_zero_cols": st["whole_zero_cols"],
            "whole_zero_row_scales": st["whole_zero_row_scales"],
            "whole_zero_col_scales": st["whole_zero_col_scales"],
            "structured_zero_scales": st["structured_zero_scales"],
            "partial_zero_rows": st["partial_zero_rows"],
            "partial_zero_blocks": st["partial_zero_blocks"],
            "whole_zero_row_hash": st["whole_zero_row_hash"],
            "whole_zero_col_hash": st["whole_zero_col_hash"],
            "classification": classification,
        }

    if len(shape) == 3 and shape[0] >= 1 and shape[1] >= 1 and shape[2] >= 2:
        n_exp, rows, cols = int(shape[0]), int(shape[1]), int(shape[2])
        slice_bytes = rows * cols * ew
        w_rows = w_cols = w_row_scales = w_col_scales = struct_scales = p_rows = p_blocks = 0
        experts_with_zeros = 0
        for e in range(n_exp):
            sub = buf[e * slice_bytes : (e + 1) * slice_bytes]
            st = _analyze_2d_slice(
                sub, dtype, rows, cols, nvfp4_unsigned_scale=nvfp4_unsigned_scale, row_chunk=row_chunk
            )
            if st["total_zeros"] > 0:
                experts_with_zeros += 1
            w_rows += st["whole_zero_rows"]
            w_cols += st["whole_zero_cols"]
            w_row_scales += st["whole_zero_row_scales"]
            w_col_scales += st["whole_zero_col_scales"]
            struct_scales += st["structured_zero_scales"]
            p_rows += st["partial_zero_rows"]
            p_blocks += st["partial_zero_blocks"]
        classification = _classify_tensor_zeros(struct_scales, p_blocks)
        return {
            "shape": [n_exp, rows, cols],
            "structure": "3d_batched_experts",
            "experts_total": n_exp,
            "experts_with_zeros": experts_with_zeros,
            "total_rows": n_exp * rows,
            "blocks_per_row": cols,
            "whole_zero_rows": w_rows,
            "whole_zero_cols": w_cols,
            "whole_zero_row_scales": w_row_scales,
            "whole_zero_col_scales": w_col_scales,
            "structured_zero_scales": struct_scales,
            "partial_zero_rows": p_rows,
            "partial_zero_blocks": p_blocks,
            "classification": classification,
        }

    return {"shape": list(shape), "structure": "unstructured_1d_or_scalar"}


def _classify_tensor_zeros(structured_scales: int, partial_blocks: int) -> str:
    if structured_scales > 0 and partial_blocks == 0:
        return "whole_row_or_col_dead_neurons"
    if structured_scales == 0 and partial_blocks > 0:
        return "partial_block_zeros_suspicious"
    if structured_scales > 0 and partial_blocks > 0:
        return "mixed_structured_and_partial_zeros"
    return "none"


def _parse_moe_tensor_name(name: str) -> tuple[int, int, str] | None:
    m = _MOE_EXPERT_RE.search(name)
    if not m:
        return None
    return int(m.group(1)), int(m.group(2)), m.group(3)


def _find_contiguous_shift_runs(pairs: list[tuple[int, int]]) -> list[dict[str, Any]]:
    """Compress sorted matching layer pairs [(8,20), (9,21), ..., (18,30)] into shift runs."""
    by_shift: dict[int, list[int]] = {}
    for a, b in pairs:
        if b > a:
            by_shift.setdefault(b - a, []).append(a)
    runs: list[dict[str, Any]] = []
    for shift, starts in sorted(by_shift.items()):
        uniq = sorted(set(starts))
        i = 0
        while i < len(uniq):
            j = i
            while j + 1 < len(uniq) and uniq[j + 1] == uniq[j] + 1:
                j += 1
            length = j - i + 1
            if length >= 2:
                runs.append(
                    {
                        "source_layers": [uniq[i], uniq[j]],
                        "target_layers": [uniq[i] + shift, uniq[j] + shift],
                        "layer_shift": shift,
                        "length": length,
                    }
                )
            i = j + 1
    runs.sort(key=lambda r: (-r["length"], r["layer_shift"], r["source_layers"][0]))
    return runs


def build_zero_scale_forensics(
    zero_scale_detail: dict[str, dict[str, Any]],
) -> dict[str, Any] | None:
    """Aggregate per-tensor row/col sparsity, MoE (layer, expert) pairing, and cross-layer fingerprints."""
    if not zero_scale_detail:
        return None

    total_zero_scales = 0
    structured_zero_scales = 0
    whole_zero_row_scales = 0
    whole_zero_col_scales = 0
    whole_zero_rows = 0
    whole_zero_cols = 0
    partial_zero_blocks = 0
    partial_zero_rows = 0
    unstructured_zero_scales = 0

    tensors_structured_only = 0
    tensors_mixed = 0
    tensors_partial_only = 0
    tensors_unstructured = 0

    # MoE grouping: (layer, expert) -> proj -> info
    moe_groups: dict[tuple[int, int], dict[str, dict[str, Any]]] = {}

    for t_name, d in zero_scale_detail.items():
        z = int(d.get("zero", 0))
        total_zero_scales += z
        struct_kind = d.get("structure")
        if struct_kind in ("2d_matrix", "3d_batched_experts"):
            sz = int(d.get("structured_zero_scales", 0))
            wrs = int(d.get("whole_zero_row_scales", 0))
            wcs = int(d.get("whole_zero_col_scales", 0))
            wr = int(d.get("whole_zero_rows", 0))
            wc = int(d.get("whole_zero_cols", 0))
            pb = int(d.get("partial_zero_blocks", 0))
            pr = int(d.get("partial_zero_rows", 0))

            structured_zero_scales += sz
            whole_zero_row_scales += wrs
            whole_zero_col_scales += wcs
            whole_zero_rows += wr
            whole_zero_cols += wc
            partial_zero_blocks += pb
            partial_zero_rows += pr

            cls = d.get("classification")
            if cls == "whole_row_or_col_dead_neurons":
                tensors_structured_only += 1
            elif cls == "partial_block_zeros_suspicious":
                tensors_partial_only += 1
            elif cls == "mixed_structured_and_partial_zeros":
                tensors_mixed += 1
            else:
                tensors_unstructured += 1

            parsed = _parse_moe_tensor_name(t_name)
            if parsed is not None:
                layer_idx, expert_idx, proj = parsed
                moe_groups.setdefault((layer_idx, expert_idx), {})[proj] = {
                    "tensor": t_name,
                    "zero_scales": z,
                    "size": int(d.get("size", 0)),
                    "whole_zero_rows": wr,
                    "whole_zero_cols": wc,
                    "total_rows": int(d.get("total_rows", 0)),
                    "blocks_per_row": int(d.get("blocks_per_row", 0)),
                    "partial_zero_blocks": pb,
                    "whole_zero_row_hash": d.get("whole_zero_row_hash"),
                }
        else:
            unstructured_zero_scales += z
            tensors_unstructured += 1

    structured_denom = structured_zero_scales + partial_zero_blocks
    structured_share = (structured_zero_scales / structured_denom) if structured_denom > 0 else 0.0
    partial_share = (partial_zero_blocks / structured_denom) if structured_denom > 0 else 0.0

    if structured_denom == 0:
        diagnosis = "UNSTRUCTURED_ZEROS"
    elif partial_zero_blocks == 0:
        diagnosis = "STRUCTURED_DEAD_NEURONS"
    elif structured_zero_scales == 0:
        diagnosis = "SUSPICIOUS_PARTIAL_UNDERFLOW"
    else:
        diagnosis = "MIXED_DEAD_NEURONS_AND_PARTIAL_ZEROS"

    # MoE forensic breakdown: symmetric gate_proj/up_proj (or w1/w3) pairs & cross-layer fingerprints
    moe_summary: dict[str, Any] | None = None
    if moe_groups:
        symmetric_pairs_count_match = 0
        symmetric_pairs_exact_index_match = 0
        asymmetric_gate_up_pairs = 0
        expert_records: list[dict[str, Any]] = []
        layer_stats: dict[int, dict[str, Any]] = {}
        layer_count_sigs: dict[int, list[tuple[int, str, int]]] = {}
        layer_hash_sigs: dict[int, list[tuple[int, str, int, str | None]]] = {}

        for (layer_idx, expert_idx), projs in sorted(moe_groups.items()):
            # Check gate_proj/up_proj or w1/w3 symmetry
            pair_a, pair_b = None, None
            if "gate_proj" in projs and "up_proj" in projs:
                pair_a, pair_b = projs["gate_proj"], projs["up_proj"]
            elif "w1" in projs and "w3" in projs:
                pair_a, pair_b = projs["w1"], projs["w3"]

            is_sym_count = False
            is_sym_exact = False
            if pair_a is not None and pair_b is not None:
                if pair_a["whole_zero_rows"] > 0 and pair_a["whole_zero_rows"] == pair_b["whole_zero_rows"]:
                    symmetric_pairs_count_match += 1
                    is_sym_count = True
                    if (
                        pair_a["whole_zero_row_hash"] is not None
                        and pair_a["whole_zero_row_hash"] == pair_b["whole_zero_row_hash"]
                    ):
                        symmetric_pairs_exact_index_match += 1
                        is_sym_exact = True
                elif pair_a["whole_zero_rows"] != pair_b["whole_zero_rows"]:
                    asymmetric_gate_up_pairs += 1

            # Pick primary intermediate projection (gate_proj/w1/up_proj/w3) for expert dead-neuron fraction
            primary = projs.get("gate_proj") or projs.get("w1") or projs.get("up_proj") or projs.get("w3")
            total_exp_zeros = sum(p["zero_scales"] for p in projs.values())
            total_exp_partial = sum(p["partial_zero_blocks"] for p in projs.values())

            l_entry = layer_stats.setdefault(
                layer_idx,
                {
                    "layer": layer_idx,
                    "affected_experts": 0,
                    "zero_scales": 0,
                    "partial_zero_blocks": 0,
                    "gate_dead_rows": 0,
                    "gate_total_rows": 0,
                    "top_expert": None,
                    "top_expert_dead_rows": -1,
                },
            )
            l_entry["affected_experts"] += 1
            l_entry["zero_scales"] += total_exp_zeros
            l_entry["partial_zero_blocks"] += total_exp_partial

            if primary is not None and primary["total_rows"] > 0:
                dead_r = primary["whole_zero_rows"]
                tot_r = primary["total_rows"]
                l_entry["gate_dead_rows"] += dead_r
                l_entry["gate_total_rows"] += tot_r
                if dead_r > l_entry["top_expert_dead_rows"]:
                    l_entry["top_expert_dead_rows"] = dead_r
                    l_entry["top_expert"] = {
                        "expert": expert_idx,
                        "whole_zero_rows": dead_r,
                        "total_rows": tot_r,
                        "dead_row_fraction": round(dead_r / tot_r, 6),
                        "symmetric_gate_up": is_sym_count,
                        "exact_row_index_match": is_sym_exact,
                    }
                expert_records.append(
                    {
                        "layer": layer_idx,
                        "expert": expert_idx,
                        "whole_zero_rows": dead_r,
                        "total_rows": tot_r,
                        "dead_row_fraction": round(dead_r / tot_r, 6),
                        "down_proj_whole_zero_cols": (
                            projs["down_proj"]["whole_zero_cols"]
                            if "down_proj" in projs
                            else (projs["w2"]["whole_zero_cols"] if "w2" in projs else 0)
                        ),
                        "zero_scales": total_exp_zeros,
                        "partial_zero_blocks": total_exp_partial,
                        "symmetric_gate_up": is_sym_count,
                        "exact_row_index_match": is_sym_exact,
                        "projections": sorted(projs.keys()),
                    }
                )

            for proj_name, p_info in sorted(projs.items()):
                if p_info["whole_zero_rows"] > 0:
                    layer_count_sigs.setdefault(layer_idx, []).append(
                        (expert_idx, proj_name, p_info["whole_zero_rows"])
                    )
                    layer_hash_sigs.setdefault(layer_idx, []).append(
                        (expert_idx, proj_name, p_info["whole_zero_rows"], p_info["whole_zero_row_hash"])
                    )

        # Cross-layer identical dead-row fingerprints (count profile & exact row-index profile)
        count_groups_map: dict[tuple[tuple[int, str, int], ...], list[int]] = {}
        for l_idx, sig in sorted(layer_count_sigs.items()):
            count_groups_map.setdefault(tuple(sorted(sig)), []).append(l_idx)
        identical_count_groups: list[dict[str, Any]] = []
        matching_pairs: list[tuple[int, int]] = []
        for sig_key, layers_list in sorted(count_groups_map.items(), key=lambda kv: kv[1][0]):
            if len(layers_list) >= 2:
                fp_hash = hashlib.sha256(repr(sig_key).encode("ascii")).hexdigest()[:16]
                identical_count_groups.append(
                    {
                        "layers": layers_list,
                        "expert_proj_entries": len(sig_key),
                        "fingerprint": fp_hash,
                    }
                )
                for i in range(len(layers_list)):
                    for j in range(i + 1, len(layers_list)):
                        matching_pairs.append((layers_list[i], layers_list[j]))

        exact_hash_groups_map: dict[tuple[tuple[int, str, int, str | None], ...], list[int]] = {}
        for l_idx, sig in sorted(layer_hash_sigs.items()):
            exact_hash_groups_map.setdefault(tuple(sorted(sig)), []).append(l_idx)
        identical_exact_index_groups = [
            {"layers": layers_list, "expert_proj_entries": len(sig_key)}
            for sig_key, layers_list in sorted(exact_hash_groups_map.items(), key=lambda kv: kv[1][0])
            if len(layers_list) >= 2
        ]

        shift_runs = _find_contiguous_shift_runs(matching_pairs)

        per_layer_list: list[dict[str, Any]] = []
        for l_idx in sorted(layer_stats):
            le = layer_stats[l_idx]
            gtot = le["gate_total_rows"]
            per_layer_list.append(
                {
                    "layer": l_idx,
                    "affected_experts": le["affected_experts"],
                    "zero_scales": le["zero_scales"],
                    "partial_zero_blocks": le["partial_zero_blocks"],
                    "dead_rows": le["gate_dead_rows"],
                    "observed_rows": gtot,
                    "dead_row_fraction": round(le["gate_dead_rows"] / gtot, 6) if gtot > 0 else None,
                    "top_expert": le["top_expert"],
                }
            )

        expert_records.sort(key=lambda r: (-r["whole_zero_rows"], -r["zero_scales"], r["layer"], r["expert"]))

        moe_summary = {
            "layers_affected": len(layer_stats),
            "layer_expert_pairs_affected": len(moe_groups),
            "symmetric_gate_up_pairs": symmetric_pairs_count_match,
            "symmetric_gate_up_exact_index_pairs": symmetric_pairs_exact_index_match,
            "asymmetric_gate_up_pairs": asymmetric_gate_up_pairs,
            "identical_cross_layer_groups": identical_count_groups,
            "identical_cross_layer_exact_index_groups": identical_exact_index_groups,
            "cross_layer_shift_runs": shift_runs,
            "per_layer": per_layer_list,
            "top_experts": expert_records[:25],
        }

    return {
        "diagnosis": diagnosis,
        "total_zero_scales": total_zero_scales,
        "structured_zero_scales": structured_zero_scales,
        "whole_zero_row_scales": whole_zero_row_scales,
        "whole_zero_col_scales": whole_zero_col_scales,
        "whole_zero_rows": whole_zero_rows,
        "whole_zero_cols": whole_zero_cols,
        "partial_zero_blocks": partial_zero_blocks,
        "partial_zero_rows": partial_zero_rows,
        "unstructured_zero_scales": unstructured_zero_scales,
        "structured_zero_share": round(structured_share, 6),
        "partial_zero_block_share": round(partial_share, 6),
        "tensors_structured_only": tensors_structured_only,
        "tensors_mixed": tensors_mixed,
        "tensors_partial_only": tensors_partial_only,
        "tensors_unstructured": tensors_unstructured,
        "moe_summary": moe_summary,
    }
