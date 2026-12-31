"""Unified pre-release gate separating Artifact Integrity Gates, Deployment Checks, and Runtime Advisories."""

from __future__ import annotations

import importlib.util
import platform
import re
import time
from pathlib import Path
from typing import Any

import numpy as np

from . import __version__
from .batch import audit_batch_mlx
from .chat import audit_chat_mlx, audit_chat_trace, load_prompts_tsv
from .fingerprint import audit_fingerprint
from .kl import audit_kl_mlx, prompt_suite_sha256
from .memory import audit_memory_files
from .order import audit_order_mlx, audit_order_trace
from .probes import DEFAULT_CHAT_PROBES, DEFAULT_MCQ_PROBES
from .weights import audit_weights

ARTIFACT_GATE_NAMES: tuple[str, ...] = ("weights", "kl", "order", "chat")
KNOWN_GATE_STATUSES: frozenset[str] = frozenset(
    {"PASS", "PASS_PARTIAL", "WARN", "FAIL", "ERROR", "UNSUPPORTED", "ADVISORY"}
)


def _mlx_runtime_available() -> bool:
    return importlib.util.find_spec("mlx") is not None and importlib.util.find_spec("mlx_lm") is not None


def _error_payload(gate: str, exc: Exception, *, kind: str = "artifact_gate") -> dict[str, Any]:
    return {
        "gate": gate,
        "kind": kind,
        "status": "ERROR",
        "error": f"{type(exc).__name__}: {exc}",
        "reasons": [f"execution error ({type(exc).__name__}): {exc}"],
    }


def _combine_statuses(statuses: list[str], *, require_all_executed: bool, executed_count: int, total_count: int) -> str:
    if any(s not in KNOWN_GATE_STATUSES for s in statuses):
        return "ERROR"
    if "FAIL" in statuses:
        return "FAIL"
    if "ERROR" in statuses or "UNSUPPORTED" in statuses:
        return "ERROR"
    if "WARN" in statuses:
        return "WARN"
    if "PASS_PARTIAL" in statuses or (require_all_executed and executed_count < total_count):
        return "PASS_PARTIAL"
    return "PASS"


def run_release_gate(
    model_dir: str | Path,
    *,
    ref_model_dir: str | Path | None = None,
    mode: str = "fast",
    live_mlx: bool = True,
    token: str | None = None,
    order_trace: str | Path | None = None,
    ref_order_trace: str | Path | None = None,
    chat_trace: str | Path | None = None,
    chat_prompts_tsv: str | Path | None = None,
    compare_weights_to: str | Path | None = None,
    memory_log: str | Path | None = None,
    memory_baseline_log: str | Path | None = None,
    gpu_prefix: str = "CUDA0",
    budget_mib: float | None = None,
    batch_size: int = 8,
    max_chat_tokens: int = 16,
    kl_continuation_tokens: int = 16,
    assistant_prefix: str = "",
    chat_limit: int | None = None,
    mcq_limit: int | None = None,
    run_mlx_tiebreak_probe: bool = True,
    workers: int = 4,
) -> dict[str, Any]:
    """Run Artifact Integrity Gates, optional Deployment Memory Check, and Runtime Diagnostics."""
    t0 = time.perf_counter()
    target_str = str(model_dir)
    is_remote = target_str.startswith(("hf://", "http://", "https://"))
    if not live_mlx and is_remote:
        raise ValueError("Offline gate mode refuses remote hf:// or http(s):// targets")
    if budget_mib is not None and memory_log is None:
        raise ValueError("budget_mib requires memory_log")

    model_path = Path(target_str)
    mlx_available = _mlx_runtime_available()
    artifact_gates: dict[str, dict[str, Any]] = {}
    runtime_diagnostics: dict[str, dict[str, Any]] = {}
    deployment_checks: dict[str, dict[str, Any]] = {}
    extra_advisories: list[str] = []
    coverage: dict[str, dict[str, Any]] = {
        name: {"state": "pending", "status": None} for name in ARTIFACT_GATE_NAMES
    }

    # Gate 1: Weight Integrity (always runs first; short-circuits everything on FAIL/ERROR/UNSUPPORTED)
    t_g = time.perf_counter()
    try:
        artifact_gates["weights"] = audit_weights(model_dir, token=token, workers=workers)
    except Exception as exc:
        artifact_gates["weights"] = _error_payload("weights", exc)
    artifact_gates["weights"]["elapsed_sec"] = round(time.perf_counter() - t_g, 3)
    w_status = artifact_gates["weights"]["status"]
    coverage["weights"] = {
        "state": "error" if w_status == "ERROR" else "executed",
        "status": w_status,
        "format": artifact_gates["weights"].get("format"),
    }

    weights_short_circuited = w_status in ("FAIL", "ERROR", "UNSUPPORTED")
    weights_fmt = artifact_gates["weights"].get("format")

    if weights_short_circuited:
        for skipped in ("kl", "order", "chat"):
            coverage[skipped] = {"state": "short_circuited_weights_fail", "status": None}
    else:
        can_run_local_mlx = live_mlx and mlx_available and weights_fmt == "safetensors"
        if live_mlx and weights_fmt == "safetensors" and not mlx_available:
            extra_advisories.append(
                "gate: mlx / mlx-lm not installed; skipped live MLX behavioral gates "
                "(install the [mlx] extra from git+https://github.com/na-dev-12/quantcheck.git on Apple Silicon or supply offline traces)"
            )
        elif live_mlx and weights_fmt != "safetensors":
            extra_advisories.append(
                f"gate: skipped local MLX behavioral gates for {weights_fmt} target; "
                "run `quantcheck chat/order --openai-url ...` against a live server or pass offline traces"
            )

        # Gate 2: Token-level forward KL vs reference on greedy reference continuations
        if can_run_local_mlx and ref_model_dir is not None:
            t_g = time.perf_counter()
            try:
                kl_probes = load_prompts_tsv(chat_prompts_tsv) if chat_prompts_tsv else list(DEFAULT_CHAT_PROBES)
                if chat_limit is not None:
                    kl_probes = kl_probes[:chat_limit]
                artifact_gates["kl"] = audit_kl_mlx(
                    ref_model_dir,
                    model_path,
                    probes=kl_probes,
                    continuation_tokens=kl_continuation_tokens,
                )
            except Exception as exc:
                artifact_gates["kl"] = _error_payload("kl", exc)
            artifact_gates["kl"]["elapsed_sec"] = round(time.perf_counter() - t_g, 3)
            coverage["kl"] = {
                "state": "error" if artifact_gates["kl"]["status"] == "ERROR" else "executed",
                "status": artifact_gates["kl"]["status"],
            }
        else:
            if not live_mlx:
                reason_state = "skipped_offline"
            elif ref_model_dir is None:
                reason_state = "skipped_no_ref"
            elif weights_fmt != "safetensors":
                reason_state = "skipped_non_local_safetensors"
            else:
                reason_state = "skipped_mlx_unavailable"
            coverage["kl"] = {"state": reason_state, "status": None}

        # Gate 3: Paired Order-Invariance & Prompt-Validity Check
        t_g = time.perf_counter()
        if order_trace is not None:
            try:
                artifact_gates["order"] = audit_order_trace(
                    order_trace, ref_trace_path=ref_order_trace, mode=mode, limit=mcq_limit
                )
            except Exception as exc:
                artifact_gates["order"] = _error_payload("order", exc)
        elif can_run_local_mlx:
            try:
                probes = DEFAULT_MCQ_PROBES[:mcq_limit] if mcq_limit is not None else DEFAULT_MCQ_PROBES
                artifact_gates["order"] = audit_order_mlx(
                    model_path,
                    ref_model_dir=ref_model_dir,
                    probes=probes,
                    assistant_prefix=assistant_prefix,
                    mode=mode,
                )
            except Exception as exc:
                artifact_gates["order"] = _error_payload("order", exc)
        else:
            if not live_mlx:
                reason_state = "skipped_offline"
            elif weights_fmt != "safetensors":
                reason_state = "skipped_non_local_safetensors"
            else:
                reason_state = "skipped_mlx_unavailable"
            coverage["order"] = {"state": reason_state, "status": None}

        if "order" in artifact_gates:
            artifact_gates["order"]["elapsed_sec"] = round(time.perf_counter() - t_g, 3)
            order_state = (
                "error"
                if artifact_gates["order"]["status"] == "ERROR"
                else ("executed_unbound_trace" if order_trace is not None else "executed")
            )
            coverage["order"] = {
                "state": order_state,
                "status": artifact_gates["order"]["status"],
            }
            if order_state == "executed_unbound_trace":
                extra_advisories.append(
                    "order: evaluated from external trace not cryptographically bound to target checkpoint; verdict capped at PASS_PARTIAL"
                )

        # Gate 4: Chat-Mode Control-Token Leakage, EOS & Repetition-Loop Gate
        t_g = time.perf_counter()
        if chat_trace is not None:
            try:
                artifact_gates["chat"] = audit_chat_trace(chat_trace, limit=chat_limit)
            except Exception as exc:
                artifact_gates["chat"] = _error_payload("chat", exc)
        elif can_run_local_mlx:
            try:
                c_probes = (
                    load_prompts_tsv(chat_prompts_tsv) if chat_prompts_tsv else list(DEFAULT_CHAT_PROBES)
                )
                if chat_limit is not None:
                    c_probes = c_probes[:chat_limit]
                artifact_gates["chat"] = audit_chat_mlx(
                    model_path, probes=c_probes, max_tokens=max_chat_tokens, enable_thinking=False
                )
            except Exception as exc:
                artifact_gates["chat"] = _error_payload("chat", exc)
        else:
            if not live_mlx:
                reason_state = "skipped_offline"
            elif weights_fmt != "safetensors":
                reason_state = "skipped_non_local_safetensors"
            else:
                reason_state = "skipped_mlx_unavailable"
            coverage["chat"] = {"state": reason_state, "status": None}

        if "chat" in artifact_gates:
            artifact_gates["chat"]["elapsed_sec"] = round(time.perf_counter() - t_g, 3)
            chat_state = (
                "error"
                if artifact_gates["chat"]["status"] == "ERROR"
                else ("executed_unbound_trace" if chat_trace is not None else "executed")
            )
            coverage["chat"] = {
                "state": chat_state,
                "status": artifact_gates["chat"]["status"],
            }
            if chat_state == "executed_unbound_trace":
                extra_advisories.append(
                    "chat: evaluated from external trace not cryptographically bound to target checkpoint; verdict capped at PASS_PARTIAL"
                )

        # Runtime Diagnostic A: Batch-vs-Single Determinism (non-blocking advisory; exception-safe)
        if can_run_local_mlx:
            t_g = time.perf_counter()
            try:
                b_probes = DEFAULT_MCQ_PROBES[: min(16, mcq_limit or 16)]
                runtime_diagnostics["batch"] = audit_batch_mlx(
                    model_path,
                    ref_model_dir=ref_model_dir,
                    probes=b_probes,
                    batch_size=batch_size,
                    assistant_prefix=assistant_prefix,
                )
            except Exception as exc:
                runtime_diagnostics["batch"] = _error_payload("runtime_batch", exc, kind="runtime_diagnostic")
            runtime_diagnostics["batch"]["elapsed_sec"] = round(time.perf_counter() - t_g, 3)

        # Runtime Diagnostic B: Provenance Fingerprint & CPU/GPU Tie-Break Probe (never runs after weights FAIL)
        if not is_remote and weights_fmt == "safetensors":
            t_g = time.perf_counter()
            try:
                runtime_diagnostics["fingerprint"] = audit_fingerprint(
                    model_path,
                    compare_to=compare_weights_to,
                    run_mlx_probe=(can_run_local_mlx and run_mlx_tiebreak_probe),
                )
            except Exception as exc:
                runtime_diagnostics["fingerprint"] = _error_payload("fingerprint", exc, kind="runtime_diagnostic")
            runtime_diagnostics["fingerprint"]["elapsed_sec"] = round(time.perf_counter() - t_g, 3)
        elif compare_weights_to is not None:
            extra_advisories.append(
                f"fingerprint: skipped --compare for {weights_fmt or 'non-safetensors'} target "
                "(multi-shard decoded-weight diff currently supports local safetensors checkpoints)"
            )

        # Optional Deployment Check: llama.cpp VRAM Budget & Accounting Audit (kept separate from checkpoint_verdict)
        if memory_log is not None:
            t_g = time.perf_counter()
            try:
                deployment_checks["memory"] = audit_memory_files(
                    memory_log,
                    baseline_path=memory_baseline_log,
                    gpu_prefix=gpu_prefix,
                    budget_mib=budget_mib,
                )
            except Exception as exc:
                deployment_checks["memory"] = _error_payload("memory", exc, kind="deployment_check")
            deployment_checks["memory"]["elapsed_sec"] = round(time.perf_counter() - t_g, 3)

    # Checkpoint verdict strictly reflects Artifact Integrity Gates + verified provenance completeness
    executed_live_artifact_gates = [
        name for name in ARTIFACT_GATE_NAMES if coverage[name]["state"] in ("executed", "error")
    ]
    executed_any_artifact_gates = [
        name
        for name in ARTIFACT_GATE_NAMES
        if coverage[name]["state"] in ("executed", "executed_unbound_trace", "error")
    ]
    art_statuses = [artifact_gates[name]["status"] for name in executed_any_artifact_gates]
    # Unbound external traces cannot grant full PASS (they lack cryptographic binding to target weights)
    checkpoint_verdict = _combine_statuses(
        art_statuses,
        require_all_executed=True,
        executed_count=len(executed_live_artifact_gates),
        total_count=len(ARTIFACT_GATE_NAMES),
    )

    deployment_verdict: str | None = None
    deployment_failures: list[str] = []
    if deployment_checks:
        dep_statuses = [g["status"] for g in deployment_checks.values()]
        deployment_verdict = _combine_statuses(
            dep_statuses,
            require_all_executed=False,
            executed_count=len(dep_statuses),
            total_count=len(dep_statuses),
        )
        for name, g in deployment_checks.items():
            if g["status"] in ("FAIL", "ERROR"):
                for reason in g.get("reasons", []):
                    deployment_failures.append(f"{name}: {reason}")
            for note in g.get("info_notes", []):
                extra_advisories.append(f"{name}: {note}")

    combined_statuses = [checkpoint_verdict] + ([deployment_verdict] if deployment_verdict is not None else [])
    overall_status = _combine_statuses(
        combined_statuses,
        require_all_executed=False,
        executed_count=len(combined_statuses),
        total_count=len(combined_statuses),
    )

    blocking = [
        f"{name}: {reason}"
        for name, g in artifact_gates.items()
        if g["status"] in ("FAIL", "ERROR", "UNSUPPORTED")
        for reason in g.get("reasons", [])
    ]
    warnings = [
        f"{name}: {reason}"
        for name, g in artifact_gates.items()
        if g["status"] == "WARN"
        for reason in g.get("reasons", [])
    ]
    advisories = extra_advisories + [
        f"{name}: {reason}"
        for name, g in runtime_diagnostics.items()
        for reason in (g.get("reasons", []) + g.get("info_notes", []))
    ]

    all_gates = {**artifact_gates, **deployment_checks, **runtime_diagnostics}
    return {
        "tool": "quantcheck",
        "version": __version__,
        "mode": mode,
        "live_mlx": live_mlx,
        "target": target_str,
        "ref_target": str(ref_model_dir) if ref_model_dir is not None else None,
        "overall_status": overall_status,
        "checkpoint_verdict": checkpoint_verdict,
        "deployment_verdict": deployment_verdict,
        "elapsed_sec": round(time.perf_counter() - t0, 3),
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "machine": platform.machine(),
            "numpy": np.__version__,
            "mlx_available": mlx_available,
        },
        "coverage": coverage,
        "default_prompt_suite_sha256": prompt_suite_sha256(DEFAULT_CHAT_PROBES),
        "blocking_failures": blocking,
        "deployment_failures": deployment_failures,
        "warnings": warnings,
        "runtime_advisories": advisories,
        "artifact_gates": artifact_gates,
        "deployment_checks": deployment_checks,
        "runtime_diagnostics": runtime_diagnostics,
        "gates": all_gates,
    }


_HTML_TAG_START_RE = re.compile(r"<(?=[!/a-zA-Z?])")


def _md_escape(text: str) -> str:
    cleaned = str(text).replace("\r", " ").replace("\n", " ").replace("|", "\\|").replace("`", "\u2019")
    return _HTML_TAG_START_RE.sub("&lt;", cleaned)


def _md_code(text: str) -> str:
    cleaned = str(text).replace("\r", " ").replace("\n", " ").replace("`", "\u2019")
    return _HTML_TAG_START_RE.sub("&lt;", cleaned)


def _md_bullet(text: str) -> str:
    cleaned = str(text).replace("\r", " ").replace("\n", " ").replace("```", "'''")
    return _HTML_TAG_START_RE.sub("&lt;", cleaned)


def render_markdown_scorecard(report: dict[str, Any]) -> str:
    """Render a compact Markdown scorecard with separated Artifact Gates, Deployment Checks, and Advisories."""
    target_label = Path(report["target"]).name if not str(report["target"]).startswith(("hf://", "http://", "https://")) else report["target"]
    lines = [
        f"## quantcheck Pre-Release Gate — `{_md_code(target_label)}`",
        "",
        f"- **Overall Status:** `{_md_code(report['overall_status'])}` (`checkpoint_verdict={_md_code(report['checkpoint_verdict'])}`, `mode={_md_code(report['mode'])}`, {report['elapsed_sec']}s)",
    ]
    if report.get("deployment_verdict") is not None:
        lines.append(f"- **Deployment Verdict:** `{_md_code(report['deployment_verdict'])}`")
    if report.get("ref_target"):
        lines.append(f"- **Reference Model:** `{_md_code(Path(report['ref_target']).name)}`")
    w = report["artifact_gates"].get("weights", {})
    if w.get("shards"):
        s0 = w["shards"][0]
        fbytes = s0.get("file_bytes")
        bytes_s = f"{fbytes:,} bytes" if isinstance(fbytes, int) else "size unknown"
        if s0.get("file_sha256"):
            digest_s = f"SHA-256 `{_md_code(s0['file_sha256'][:16])}...`"
        elif s0.get("header_sha256"):
            digest_s = f"header SHA-256 `{_md_code(s0['header_sha256'][:16])}...`"
        else:
            digest_s = "digest unavailable"
        shard_cnt_s = f" ({len(w['shards'])} shards)" if len(w["shards"]) > 1 else ""
        lines.append(
            f"- **Primary shard:** `{_md_code(s0['file'])}` ({bytes_s}, {digest_s}){shard_cnt_s}"
        )

    lines += [
        "",
        "### Artifact Integrity Gates (Release-Blocking)",
        "",
        "| Gate | Status | Key Measurement | Elapsed |",
        "|---|---|---|---:|",
    ]
    cov = report.get("coverage") or {}
    for name in ARTIFACT_GATE_NAMES:
        if name not in report["artifact_gates"]:
            state = cov.get(name, {}).get("state", "skipped")
            lines.append(f"| `{name}` | `SKIPPED` | {_md_escape(state)} | — |")
            continue
        g = report["artifact_gates"][name]
        s = g.get("summary", {})
        if g.get("status") == "ERROR":
            meas = g.get("error") or "; ".join(g.get("reasons", []))
        elif name == "weights":
            wfmt = g.get("format")
            inv_s = f", {s['invalid_scales']:,} invalid scales" if s.get("invalid_scales", 0) else ""
            cc_s = f", {s['config_contract_issues']:,} contract issue(s)" if s.get("config_contract_issues", 0) else ""
            if wfmt == "safetensors_remote":
                frac = s.get("downloaded_fraction")
                frac_s = f", {frac:.2%} shard bytes read" if frac is not None else ""
                n_sh = s.get("shards", 1)
                sh_s = f", {n_sh} shards" if n_sh > 1 else ""
                meas = (
                    f"{s['nonfinite_total']:,} nonfinite{inv_s}{cc_s}, {s['zero_scales']:,} zero scales "
                    f"(partial: {s['scanned_tensors']}/{s['tensor_count']} tensors scanned{sh_s}{frac_s})"
                )
            elif wfmt == "gguf_remote":
                frac = s.get("downloaded_fraction")
                frac_s = f", {frac:.2%} file bytes read" if frac is not None else ""
                meas = (
                    f"{s['nonfinite_total']:,} nonfinite{inv_s}, {s['zero_scales']:,} zero scales, "
                    f"{s['checked_quant_blocks']:,}/{s.get('total_quant_blocks', s['checked_quant_blocks']):,} quant blocks "
                    f"({s['tensor_count']} tensors{frac_s})"
                )
            elif wfmt == "gguf":
                meas = (
                    f"{s['nonfinite_total']:,} nonfinite{inv_s}, {s['zero_scales']:,} zero scales, "
                    f"{s['checked_quant_blocks']:,} quant blocks ({s['tensor_count']} tensors)"
                )
            else:
                meas = (
                    f"{s['nonfinite_total']:,} nonfinite{inv_s}{cc_s}, {s['zero_scales']:,} zero scales, "
                    f"{s.get('nonzero_constant_groups', 0):,} nonzero dead groups ({s['tensor_count']} tensors)"
                )
        elif name == "kl":
            mean_v = s.get("mean_forward_kl_nats")
            ci = s.get("mean_kl_ci95")
            if mean_v is None:
                meas = f"{s['nonfinite_positions']}/{s['positions']} nonfinite positions"
            else:
                ci_str = f"[{ci[0]:.4f}, {ci[1]:.4f}]" if ci is not None else "(CI unavailable: <2 clusters)"
                meas = (
                    f"mean token D_KL={mean_v:.4f} nats {ci_str}, "
                    f"p95={s['p95_forward_kl_nats']:.4f}, top-1 agree {s['top1_agreement_count']}/{s['positions']} ({s['top1_agreement_rate']:.1%})"
                )
        elif name == "order":
            mass_str = ""
            if s.get("median_unrestricted_letter_mass") is not None:
                mass_str = f", med mass {s['median_unrestricted_letter_mass']:.2%} ({g['prompt_validity']})"
            ref_str = ""
            if g.get("vs_reference"):
                vr = g["vs_reference"]
                ref_str = f", Δboth {vr['delta_both_correct_rate']:+.1%} vs ref (p={vr['mcnemar_both_p']:.2g})"
            meas = (
                f"both {s['both_correct']:,}/{s['questions']:,} ({s['both_correct_rate']:.1%}), "
                f"A/A {s['picked_A_twice_4way']:,}/{s['four_way_questions']:,} ({s['picked_A_twice_rate']:.1%}){mass_str}{ref_str}"
            )
        elif name == "chat":
            meas = (
                f"leading tags {s['leading_marker_leaks']}/{s['prompts']}, "
                f"any-window {s['any_marker_leaks']}/{s['prompts']}, "
                f"loops {s['repetition_loops']}/{s['prompts']}, stop {s['finished_by_stop']}/{s['prompts']}"
            )
        else:
            meas = ""
        lines.append(f"| `{name}` | `{g['status']}` | {_md_escape(meas)} | {g.get('elapsed_sec', 0):.2f}s |")

    if report.get("deployment_checks"):
        lines += [
            "",
            "### Deployment Checks (Opt-In Budget / Accounting)",
            "",
            "| Check | Status | Key Measurement | Elapsed |",
            "|---|---|---|---:|",
        ]
        for name, g in report["deployment_checks"].items():
            s = g.get("summary", {})
            if g.get("status") == "ERROR":
                meas = g.get("error") or "; ".join(g.get("reasons", []))
            else:
                meas = (
                    f"GPU named {s['gpu_named_total_mib']:.2f} MiB, "
                    f"aux +{s['auxiliary_gpu_total_mib']:.2f} MiB"
                )
            lines.append(f"| `{name}` | `{g['status']}` | {_md_escape(meas)} | {g.get('elapsed_sec', 0):.2f}s |")

    if report["runtime_diagnostics"]:
        lines += [
            "",
            "### Runtime & Provenance Diagnostics (Non-Blocking Advisories)",
            "",
            "| Diagnostic | Status | Key Measurement | Elapsed |",
            "|---|---|---|---:|",
        ]
        for name, g in report["runtime_diagnostics"].items():
            s = g.get("summary", {})
            if g.get("status") == "ERROR":
                meas = g.get("error") or "; ".join(g.get("reasons", []))
            elif name == "batch":
                ref_c = g.get("reference_control")
                ref_s = f", BF16 ref max Δ={ref_c['ref_max_abs_logit_diff']:.3g}" if ref_c else ""
                meas = (
                    f"flips {s['total_winner_flips']}/{s['prompts']} "
                    f"(strict>{s['margin_eps']}: {s['strict_margin_flips']}, near-tie: {s['near_tie_flips']}), "
                    f"max abs Δlogit={s['max_abs_logit_diff']:.4g}{ref_s}"
                )
            elif name == "fingerprint":
                probe = g.get("mlx_tiebreak_probe")
                meas = (
                    f"CPU vs GPU tie-break diverges={probe['cpu_vs_gpu_diverges']} (MLX {probe['mlx_version']})"
                    if probe
                    else f"{len(g.get('shards', []))} shard(s) hashed"
                )
                if g.get("diff"):
                    diff = g["diff"]["summary"]
                    meas += (
                        f", quantized positions={diff['positions']:,}, changed codes={diff['changed_codes']:,}, "
                        f"changed values={diff['changed_decoded_f32']:,} "
                        f"(same code={diff['changed_value_same_code']:,}), "
                        f"other tensors changed bytewise={diff['changed_float_tensors']:,}"
                    )
            else:
                meas = ""
            lines.append(f"| `{name}` | `{g['status']}` | {_md_escape(meas)} | {g.get('elapsed_sec', 0):.2f}s |")

    if report["blocking_failures"]:
        lines += ["", "### Blocking Failures"]
        for b in report["blocking_failures"]:
            lines.append(f"- {_md_bullet(b)}")
    if report.get("deployment_failures"):
        lines += ["", "### Deployment Failures"]
        for d in report["deployment_failures"]:
            lines.append(f"- {_md_bullet(d)}")
    if report["warnings"]:
        lines += ["", "### Artifact Warnings"]
        for w_msg in report["warnings"]:
            lines.append(f"- {_md_bullet(w_msg)}")
    if report["runtime_advisories"]:
        lines += ["", "### Runtime Advisories"]
        for a_msg in report["runtime_advisories"]:
            lines.append(f"- {_md_bullet(a_msg)}")
    return "\n".join(lines) + "\n"
