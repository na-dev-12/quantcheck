"""Multi-target Hub and local checkpoint sweep runner (`quantcheck sweep`)."""

from __future__ import annotations

import platform
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from . import __version__
from .gate import _combine_statuses, _md_code, _md_escape
from .weights import audit_weights


def load_targets_file(path: str | Path) -> list[str]:
    """Load target paths or hf:// URIs from a newline-delimited file (ignoring blank lines and # comments)."""
    p = Path(path)
    targets: list[str] = []
    for raw_line in p.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        targets.append(line)
    if not targets:
        raise ValueError(f"No targets found in targets file: {path}")
    return targets


def _fmt_bytes(n: int | None) -> str:
    if n is None:
        return "—"
    if n >= 1_000_000_000:
        return f"{n / 1_000_000_000:.2f} GB"
    if n >= 1_000_000:
        return f"{n / 1_000_000:.1f} MB"
    if n >= 1_000:
        return f"{n / 1_000:.1f} KB"
    return f"{n} B"


def _fmt_skip_pct(
    bytes_dl: int | None,
    total_bytes: int | None,
    frac: float | None = None,
    *,
    decimals: int = 2,
) -> str | None:
    """Format clamped [0, 100]% byte-skip percentage, using '>99.99%' when <100% with bytes_dl > 0 rounds up."""
    if frac is None:
        if bytes_dl is None or not total_bytes or total_bytes <= 0:
            return None
        frac = bytes_dl / total_bytes
    skip = max(0.0, min(100.0, (1.0 - frac) * 100.0))
    rendered = f"{skip:.{decimals}f}%"
    full = f"{100.0:.{decimals}f}%"
    downloaded_nonzero = (bytes_dl is not None and bytes_dl > 0) or frac > 0.0
    if downloaded_nonzero and rendered == full:
        cap = 100.0 - (10.0 ** (-decimals))
        return f">{cap:.{decimals}f}%"
    return rendered


def run_sweep(
    targets: Sequence[str],
    *,
    workers: int = 4,
    fail_on_zero_scales: bool = False,
    token: str | None = None,
) -> dict[str, Any]:
    """Run Gate 1 weight integrity audits across multiple local or remote targets with bounded parallelism."""
    clean_targets = [str(t).strip() for t in targets if str(t).strip()]
    if not clean_targets:
        raise ValueError("sweep requires at least one target")
    if workers < 1:
        raise ValueError(f"workers must be >= 1, got {workers}")

    t0 = time.perf_counter()
    target_pool_workers = min(workers, len(clean_targets))
    if len(clean_targets) <= workers:
        per_target_workers = max(1, workers // target_pool_workers)
    else:
        per_target_workers = 2 if workers >= 4 else 1

    def _audit_one(target: str) -> dict[str, Any]:
        ts = time.perf_counter()
        try:
            report = audit_weights(
                target,
                fail_on_zero_scales=fail_on_zero_scales,
                token=token,
                workers=per_target_workers,
            )
            elapsed = round(time.perf_counter() - ts, 3)
            return {
                "target": target,
                "status": report["status"],
                "format": report.get("format"),
                "elapsed_sec": elapsed,
                "report": report,
            }
        except Exception as exc:
            elapsed = round(time.perf_counter() - ts, 3)
            err_msg = f"{type(exc).__name__}: {exc}"
            return {
                "target": target,
                "status": "ERROR",
                "format": "error",
                "elapsed_sec": elapsed,
                "error": err_msg,
                "report": {
                    "gate": "weights",
                    "format": "error",
                    "status": "ERROR",
                    "target": target,
                    "error": err_msg,
                    "reasons": [err_msg],
                    "summary": {},
                },
            }

    if target_pool_workers > 1:
        with ThreadPoolExecutor(max_workers=target_pool_workers) as pool:
            results = list(pool.map(_audit_one, clean_targets))
    else:
        results = [_audit_one(t) for t in clean_targets]

    status_counts: dict[str, int] = {}
    statuses: list[str] = []
    total_shards = 0
    total_tensors = 0
    total_scanned_tensors = 0
    total_scale_elements = 0
    total_file_bytes = 0
    total_bytes_downloaded = 0
    total_http_range_requests = 0
    total_nonfinite = 0
    total_invalid_scales = 0
    total_zero_scales = 0
    total_subnormal_scales = 0
    total_contract_issues = 0
    remote_targets = 0
    remote_total_file_bytes = 0
    remote_bytes_downloaded = 0
    remote_known_file_bytes = 0
    remote_known_bytes_downloaded = 0

    for item in results:
        st = item["status"]
        statuses.append(st)
        status_counts[st] = status_counts.get(st, 0) + 1
        rep = item.get("report") or {}
        s = rep.get("summary") or {}
        total_shards += int(s.get("shards") or 0)
        total_tensors += int(s.get("tensor_count") or 0)
        scanned_t = s.get("scanned_tensors")
        total_scanned_tensors += int(scanned_t) if scanned_t is not None else int(s.get("tensor_count") or 0)
        total_scale_elements += int(s.get("scale_elements") or 0)
        total_http_range_requests += int(s.get("http_range_requests") or 0)
        total_nonfinite += int(s.get("nonfinite_total") or 0)
        total_invalid_scales += int(s.get("invalid_scales") or 0)
        total_zero_scales += int(s.get("zero_scales") or 0)
        total_subnormal_scales += int(s.get("subnormal_scales") or 0)
        total_contract_issues += int(s.get("config_contract_issues") or 0)

        fb = s.get("total_file_bytes") if "total_file_bytes" in s else s.get("file_bytes")
        bd = s.get("bytes_downloaded")
        if isinstance(fb, int):
            total_file_bytes += fb
        if rep.get("format") in ("safetensors_remote", "gguf_remote"):
            remote_targets += 1
            if isinstance(bd, int):
                total_bytes_downloaded += bd
                remote_bytes_downloaded += bd
            if isinstance(fb, int) and fb > 0:
                remote_total_file_bytes += fb
                remote_known_file_bytes += fb
                if isinstance(bd, int):
                    remote_known_bytes_downloaded += bd
        elif isinstance(fb, int):
            total_bytes_downloaded += fb

    overall_status = _combine_statuses(
        statuses,
        require_all_executed=False,
        executed_count=len(statuses),
        total_count=len(statuses),
    )

    if remote_targets > 0 and remote_known_file_bytes > 0:
        dl_frac: float | None = remote_known_bytes_downloaded / remote_known_file_bytes
        bytes_skipped = max(0, remote_known_file_bytes - remote_known_bytes_downloaded)
        bytes_skipped_pct: float | None = max(0.0, min(100.0, 100.0 * (1.0 - dl_frac)))
    elif remote_targets == 0 and total_file_bytes > 0:
        dl_frac = total_bytes_downloaded / total_file_bytes
        bytes_skipped = max(0, total_file_bytes - total_bytes_downloaded)
        bytes_skipped_pct = max(0.0, min(100.0, 100.0 * (1.0 - dl_frac)))
    else:
        dl_frac = None
        bytes_skipped = 0
        bytes_skipped_pct = None

    return {
        "gate": "sweep",
        "tool": "quantcheck",
        "version": __version__,
        "status": overall_status,
        "overall_status": overall_status,
        "elapsed_sec": round(time.perf_counter() - t0, 3),
        "workers": workers,
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "machine": platform.machine(),
            "numpy": np.__version__,
        },
        "summary": {
            "total_targets": len(results),
            "remote_targets": remote_targets,
            "status_counts": status_counts,
            "total_shards": total_shards,
            "total_tensors": total_tensors,
            "total_scanned_tensors": total_scanned_tensors,
            "total_scale_elements": total_scale_elements,
            "total_file_bytes": total_file_bytes,
            "total_bytes_downloaded": total_bytes_downloaded,
            "remote_total_file_bytes": remote_total_file_bytes,
            "remote_bytes_downloaded": remote_bytes_downloaded,
            "remote_known_bytes_downloaded": remote_known_bytes_downloaded,
            "downloaded_fraction": dl_frac,
            "bytes_skipped": bytes_skipped,
            "bytes_skipped_pct": bytes_skipped_pct,
            "total_http_range_requests": total_http_range_requests,
            "total_nonfinite": total_nonfinite,
            "total_invalid_scales": total_invalid_scales,
            "total_zero_scales": total_zero_scales,
            "total_subnormal_scales": total_subnormal_scales,
            "total_contract_issues": total_contract_issues,
        },
        "results": results,
    }


def render_sweep_markdown(report: dict[str, Any]) -> str:
    """Render a compact Markdown summary table for a multi-target sweep."""
    s = report.get("summary") or {}
    lines = [
        f"## quantcheck Hub Sweep — `{_md_code(report.get('overall_status', report.get('status', 'ERROR')))}`",
        "",
        f"- **Targets:** {s.get('total_targets', 0)} ({s.get('total_shards', 0)} shard(s), {s.get('total_tensors', 0):,} tensors, {report.get('elapsed_sec', 0):.2f}s)",
    ]
    if s.get("remote_targets", 0) > 0 and s.get("remote_total_file_bytes", 0) > 0:
        known_bd = s.get("remote_known_bytes_downloaded", s.get("remote_bytes_downloaded"))
        skip_label = _fmt_skip_pct(known_bd, s.get("remote_total_file_bytes"), s.get("downloaded_fraction"))
        if skip_label is None:
            raw_pct = max(0.0, min(100.0, float(s.get("bytes_skipped_pct") or 0.0)))
            skip_label = f"{raw_pct:.2f}%"
        lines.append(
            f"- **Remote HTTP 206 Transfer:** {_fmt_bytes(known_bd)} read of "
            f"{_fmt_bytes(s['remote_total_file_bytes'])} total ({skip_label} skipped across "
            f"{s.get('total_http_range_requests', 0):,} Range requests)"
        )
    lines += [
        f"- **Totals:** {s.get('total_nonfinite', 0):,} nonfinite, {s.get('total_invalid_scales', 0):,} invalid scales, "
        f"{s.get('total_zero_scales', 0):,} zero scales, {s.get('total_subnormal_scales', 0):,} subnormal scales",
        "",
        "| Target | Status | Format | Shards | Tensors | Transferred / Total | Findings | Elapsed |",
        "|---|---|---|---:|---:|---|---|---:|",
    ]
    for item in report.get("results", []):
        rep = item.get("report") or {}
        rs = rep.get("summary") or {}
        status = str(item.get("status") or "ERROR")
        fmt = rep.get("format") or item.get("format") or "—"
        shards = rs.get("shards", 0)
        tensors = rs.get("tensor_count", 0)
        if fmt in ("safetensors_remote", "gguf_remote"):
            fb = rs.get("total_file_bytes")
            bd = rs.get("bytes_downloaded")
            frac = rs.get("downloaded_fraction")
            skip_pct_s = _fmt_skip_pct(bd, fb, frac)
            skip_s = f" ({skip_pct_s} skipped)" if skip_pct_s is not None else ""
            xfer = f"{_fmt_bytes(bd)} / {_fmt_bytes(fb)}{skip_s}"
        else:
            xfer = _fmt_bytes(rs.get("file_bytes"))
        findings: list[str] = []
        if item.get("error"):
            findings.append(str(item["error"]))
        else:
            nf = int(rs.get("nonfinite_total") or 0)
            inv = int(rs.get("invalid_scales") or 0)
            zs = int(rs.get("zero_scales") or 0)
            sub = int(rs.get("subnormal_scales") or 0)
            outl = int(rs.get("outlier_scales") or 0) + int(rs.get("outlier_biases") or 0)
            nz = int(rs.get("nonzero_constant_groups") or 0)
            unk = int(rs.get("unknown_tensor_count") or 0)
            cci = int(rs.get("config_contract_issues") or 0)
            zsf = rep.get("zero_scale_forensics")
            if nf:
                findings.append(f"{nf:,} nonfinite")
            if inv:
                findings.append(f"{inv:,} invalid UE4M3")
            if cci:
                findings.append(f"{cci:,} contract issue(s)")
            if zs:
                if isinstance(zsf, dict) and zsf.get("diagnosis"):
                    findings.append(
                        f"{zs:,} zero scales ({zsf['whole_zero_rows']:,} whole rows, "
                        f"{zsf['partial_zero_blocks']:,} partial)"
                    )
                else:
                    findings.append(f"{zs:,} zero scales")
            if sub:
                findings.append(f"{sub:,} subnormal scales")
            if outl:
                findings.append(f"{outl:,} absurd scales or biases")
            if nz:
                findings.append(f"{nz:,} dead 4-bit groups")
            if unk:
                findings.append(f"{unk:,} unscanned GGUF tensor(s)")
            if rs.get("tie_word_embeddings") is True and rs.get("has_lm_head_tensor"):
                findings.append("tied lm_head present")
            if rep.get("layout_errors"):
                findings.append(f"{len(rep['layout_errors'])} layout err")
            if not findings:
                if status in ("PASS", "PASS_PARTIAL"):
                    if fmt == "gguf_remote":
                        cb = int(rs.get("checked_quant_blocks") or 0)
                        tb = int(rs.get("total_quant_blocks") or 0)
                        findings.append(f"clean ({cb:,}/{tb:,} quant blocks)")
                    else:
                        findings.append("clean")
                else:
                    fallback = rep.get("reasons") or [status.lower()]
                    findings.append("; ".join(str(r) for r in fallback))
        lines.append(
            f"| `{_md_code(item['target'])}` | `{_md_code(status)}` | `{_md_code(fmt)}` | "
            f"{shards} | {tensors:,} | {_md_escape(xfer)} | {_md_escape('; '.join(findings))} | {item.get('elapsed_sec', 0):.2f}s |"
        )
    return "\n".join(lines) + "\n"
