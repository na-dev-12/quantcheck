"""Optional Runtime Memory Budget & Accounting Audit (llama.cpp allocation logs)."""

from __future__ import annotations

from collections import defaultdict
from decimal import Decimal
from pathlib import Path
import re
from typing import Any, Collection

BUFFER_RE = re.compile(r":\s+(\S+)\s+(\w+) buffer size\s*=\s*([0-9.]+) MiB([^\n]*)")
DEVICE_SELF_RE = re.compile(
    r"\|\s+-\s+(\S+)\s+\([^)]+\)\s+\|\s+(\d+)\s+=\s+(\d+)\s+\+\s+\((\d+)\s+=\s+(\d+)\s+\+\s+(\d+)\s+\+\s+(\d+)\)\s+\+\s+(\d+)"
)
STANDARD_GPU_CATEGORIES: frozenset[str] = frozenset({"model", "KV", "RS", "compute"})


def parse_llamacpp_buffers(
    log_text: str,
    *,
    gpu_prefix: str = "CUDA0",
    budget_mib: float | None = None,
    standard_gpu_categories: Collection[str] = STANDARD_GPU_CATEGORIES,
    max_self_accounting_mismatch_mib: float = 2.0,
) -> dict[str, Any]:
    """Parse llama.cpp GPU allocations, report auxiliary categories as INFO, and fail only on budget/accounting errors."""
    by_pair: dict[tuple[str, str], list[Decimal]] = defaultdict(list)
    for target, category, val, _note in BUFFER_RE.findall(log_text):
        by_pair[(target, category)].append(Decimal(val))

    if not by_pair:
        raise ValueError("No llama.cpp buffer size lines found in log")

    gpu_by_cat: dict[str, Decimal] = {}
    gpu_counts: dict[str, int] = {}
    other_by_pair: dict[str, Decimal] = {}
    for (target, category), vals in sorted(by_pair.items()):
        total = sum(vals, Decimal("0"))
        if target == gpu_prefix:
            gpu_by_cat[category] = total
            gpu_counts[category] = len(vals)
        else:
            other_by_pair[f"{target}:{category}"] = total

    gpu_named_total = sum(gpu_by_cat.values(), Decimal("0"))
    standard_set = set(standard_gpu_categories)
    aux_gpu = {
        cat: float(val) for cat, val in sorted(gpu_by_cat.items()) if cat not in standard_set
    }
    aux_mib = sum((gpu_by_cat[c] for c in aux_gpu), Decimal("0"))

    self_report: dict[str, int] | None = None
    accounting_mismatch: float | None = None
    m = DEVICE_SELF_RE.search(log_text)
    if m:
        self_report = {
            "device": m.group(1),
            "total_mib": int(m.group(2)),
            "free_mib": int(m.group(3)),
            "self_attributed_mib": int(m.group(4)),
            "unaccounted_mib": int(m.group(8)),
        }
        accounting_mismatch = abs(float(gpu_named_total) - float(self_report["self_attributed_mib"]))

    reasons: list[str] = []
    info_notes: list[str] = []
    status = "PASS"

    if budget_mib is not None and float(gpu_named_total) > budget_mib:
        status = "FAIL"
        reasons.append(
            f"{gpu_prefix} named total {float(gpu_named_total):.2f} MiB exceeds budget {budget_mib:.2f} MiB"
        )
    if accounting_mismatch is not None and accounting_mismatch > max_self_accounting_mismatch_mib:
        status = "FAIL"
        reasons.append(
            f"{gpu_prefix} parsed buffer sum ({float(gpu_named_total):.2f} MiB) disagrees with "
            f"self-attributed VRAM ({self_report['self_attributed_mib']} MiB) by {accounting_mismatch:.2f} MiB"
        )
    if aux_gpu:
        detail = ", ".join(f"{k}=+{v:.2f} MiB ({gpu_counts[k]} buffer(s))" for k, v in aux_gpu.items())
        info_notes.append(f"auxiliary {gpu_prefix} buffer(s) accounted: {detail}")

    return {
        "gate": "memory",
        "kind": "runtime_diagnostic",
        "status": status,
        "reasons": reasons,
        "info_notes": info_notes,
        "summary": {
            "gpu_prefix": gpu_prefix,
            "gpu_named_total_mib": float(gpu_named_total),
            "budget_mib": budget_mib,
            "gpu_categories_mib": {k: float(v) for k, v in sorted(gpu_by_cat.items())},
            "gpu_category_counts": gpu_counts,
            "auxiliary_gpu_categories_mib": aux_gpu,
            "auxiliary_gpu_total_mib": float(aux_mib),
            "accounting_mismatch_mib": round(accounting_mismatch, 4) if accounting_mismatch is not None else None,
            "other_buffers_mib": {k: float(v) for k, v in sorted(other_by_pair.items())},
            "device_self_report": self_report,
        },
    }


def compare_llamacpp_memory_logs(
    baseline_log: str,
    candidate_log: str,
    *,
    gpu_prefix: str = "CUDA0",
    budget_mib: float | None = None,
) -> dict[str, Any]:
    base = parse_llamacpp_buffers(baseline_log, gpu_prefix=gpu_prefix)
    cand = parse_llamacpp_buffers(candidate_log, gpu_prefix=gpu_prefix, budget_mib=budget_mib)
    all_cats = sorted(
        set(base["summary"]["gpu_categories_mib"]) | set(cand["summary"]["gpu_categories_mib"])
    )
    cat_deltas = {
        c: round(
            cand["summary"]["gpu_categories_mib"].get(c, 0.0)
            - base["summary"]["gpu_categories_mib"].get(c, 0.0),
            4,
        )
        for c in all_cats
    }
    net_delta = round(
        cand["summary"]["gpu_named_total_mib"] - base["summary"]["gpu_named_total_mib"], 4
    )
    kv_delta = cat_deltas.get("KV", 0.0)
    non_kv_offset = round(net_delta - kv_delta, 4)
    cand["comparison"] = {
        "baseline_gpu_named_total_mib": base["summary"]["gpu_named_total_mib"],
        "candidate_gpu_named_total_mib": cand["summary"]["gpu_named_total_mib"],
        "net_gpu_delta_mib": net_delta,
        "kv_delta_mib": kv_delta,
        "non_kv_offset_mib": non_kv_offset,
        "category_deltas_mib": cat_deltas,
    }
    return cand


def audit_memory_files(
    log_path: str | Path,
    *,
    baseline_path: str | Path | None = None,
    gpu_prefix: str = "CUDA0",
    budget_mib: float | None = None,
) -> dict[str, Any]:
    cand_text = Path(log_path).read_text(encoding="utf-8")
    if baseline_path is not None:
        base_text = Path(baseline_path).read_text(encoding="utf-8")
        out = compare_llamacpp_memory_logs(
            base_text, cand_text, gpu_prefix=gpu_prefix, budget_mib=budget_mib
        )
        out["baseline_source"] = str(baseline_path)
    else:
        out = parse_llamacpp_buffers(cand_text, gpu_prefix=gpu_prefix, budget_mib=budget_mib)
    out["source"] = str(log_path)
    return out
