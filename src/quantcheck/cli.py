"""Command-line interface for quantcheck."""

from __future__ import annotations

import argparse
import http.client
import json
import math
import sys
import urllib.error
from pathlib import Path
from typing import Sequence

from . import __version__
from .backends import OpenAICompatBackend
from .batch import audit_batch_mlx, run_kernel_microprobes_mlx
from .chat import audit_chat_mlx, audit_chat_openai_api, audit_chat_trace, load_prompts_tsv
from .demo import run_demo, summary_lines
from .fingerprint import audit_fingerprint
from .gate import render_markdown_scorecard, run_release_gate
from .html_report import render_html_report
from .kl import audit_kl_mlx
from .memory import audit_memory_files
from .order import audit_order_mlx, audit_order_openai_api, audit_order_trace
from .probes import DEFAULT_CHAT_PROBES, DEFAULT_MCQ_PROBES
from .sweep import load_targets_file, render_sweep_markdown, run_sweep
from .weights import audit_weights

_FAIL_STATUSES = frozenset({"FAIL", "ERROR", "UNSUPPORTED"})
_STRICT_FAIL_STATUSES = frozenset({"WARN", "PASS_PARTIAL"})
_OK_STATUSES = frozenset({"PASS", "ADVISORY"})


def _positive_int(raw: str) -> int:
    try:
        v = int(raw)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"expected integer, got {raw!r}") from exc
    if v < 1:
        raise argparse.ArgumentTypeError(f"must be >= 1, got {v}")
    return v


def _finite_nonneg_float(raw: str) -> float:
    try:
        v = float(raw)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"expected float, got {raw!r}") from exc
    if not math.isfinite(v) or v < 0.0:
        raise argparse.ArgumentTypeError(f"must be a finite number >= 0, got {raw!r}")
    return v


def _finite_pos_float(raw: str) -> float:
    v = _finite_nonneg_float(raw)
    if v <= 0.0:
        raise argparse.ArgumentTypeError(f"must be > 0, got {raw!r}")
    return v


def _prob_float(raw: str) -> float:
    v = _finite_nonneg_float(raw)
    if v > 1.0:
        raise argparse.ArgumentTypeError(f"must be in [0, 1], got {raw!r}")
    return v


def _exit_code(status: str, strict: bool = False) -> int:
    """Fail-closed exit code mapping across known statuses."""
    if status in _FAIL_STATUSES:
        return 2
    if status in _STRICT_FAIL_STATUSES:
        return 2 if strict else 0
    if status in _OK_STATUSES:
        return 0
    sys.stderr.write(f"quantcheck: unrecognized gate status {status!r}; failing closed (exit 2)\n")
    return 2


def _validate_out_paths(
    json_out: str | None,
    md_out: str | None = None,
    html_out: str | None = None,
) -> None:
    pairs = [
        ("--json-out", json_out),
        ("--md-out", md_out),
        ("--html-out", html_out),
    ]
    resolved: list[tuple[str, Path, str]] = []
    for flag, raw in pairs:
        if raw:
            p = Path(raw).resolve()
            for prev_flag, prev_p, _prev_raw in resolved:
                if p == prev_p:
                    raise ValueError(f"{prev_flag} and {flag} must not point to the same file: {raw}")
            resolved.append((flag, p, raw))


def _emit(
    payload: dict,
    json_out: str | None,
    *,
    render_markdown: bool = False,
    md_out: str | None = None,
    html_out: str | None = None,
    markdown_renderer: object | None = None,
) -> None:
    _validate_out_paths(json_out, md_out, html_out)
    text = json.dumps(payload, indent=2, allow_nan=False)
    # Write the JSON first so a Markdown or HTML rendering error can never suppress machine output
    if json_out:
        Path(json_out).write_text(text + "\n", encoding="utf-8")

    markdown: str | None = None
    if render_markdown or md_out:
        renderer = markdown_renderer if callable(markdown_renderer) else render_markdown_scorecard
        markdown = renderer(payload)
        if md_out:
            Path(md_out).write_text(markdown, encoding="utf-8")

    if html_out:
        html_doc = render_html_report(payload)
        Path(html_out).write_text(html_doc, encoding="utf-8")

    if markdown is not None:
        sys.stdout.write(markdown)
    else:
        sys.stdout.write(text + "\n")


def _emit_files(payload: dict, json_out: str | None, *, html_out: str | None = None) -> None:
    """Write the JSON and HTML files, if asked for, and print nothing."""
    _validate_out_paths(json_out, None, html_out)
    if json_out:
        Path(json_out).write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    if html_out:
        Path(html_out).write_text(render_html_report(payload), encoding="utf-8")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="quantcheck",
        description=(
            "Check quantized model files for broken numbers before you upload or run them: "
            "NaN, Inf, zero and absurd scales in safetensors and GGUF, local or on the Hugging Face Hub. "
            "Start with `quantcheck demo`."
        ),
    )
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)

    # weights (safetensors, GGUF, or single-file / multi-shard remote hf:// / http(s)://)
    pw = sub.add_parser("weights", help="Gate 1: Scan local safetensors, GGUF v2/v3, or remote single/multi-shard hf:// URIs via HTTP 206 Range.")
    pw.add_argument("target", help="Checkpoint dir, .safetensors file, .gguf file, or hf://org/repo[@rev][/file] URI.")
    pw.add_argument("--tensor-hashes", action="store_true", help="Compute SHA-256 for every local safetensors tensor.")
    pw.add_argument("--fail-on-zero-scales", action="store_true", help="Fail instead of warn on exact-zero scales.")
    pw.add_argument("--token", default=None, help="Optional HF Bearer token (defaults to HF_TOKEN env var).")
    pw.add_argument("--workers", type=_positive_int, default=4, help="Bounded worker threads for remote HTTP 206 Range scans (default 4).")
    pw.add_argument("--json-out")
    pw.add_argument("--html-out", help="Optional path to write a self-contained interactive HTML report.")
    pw.add_argument("--strict", action="store_true", help="Exit 2 on WARN or PASS_PARTIAL in addition to FAIL/ERROR.")
    pw.add_argument("--summary", action="store_true", help="Print a short verdict instead of the full JSON (use --json-out to keep the JSON).")

    # demo
    sub.add_parser("demo", help="Scan three tiny built-in checkpoints (clean, NaN scales, one flipped bit). No downloads.")

    # sweep
    ps = sub.add_parser("sweep", help="Multi-target Hub or local checkpoint integrity sweep with optional HTML/Markdown dashboards.")
    ps.add_argument("targets", nargs="*", help="One or more checkpoint paths or hf://org/repo[@rev][/file] URIs.")
    ps.add_argument("--targets-file", help="Optional newline-delimited file of target paths/URIs (# comments ignored).")
    ps.add_argument("--workers", type=_positive_int, default=4, help="Bounded worker threads for parallel scanning (default 4).")
    ps.add_argument("--fail-on-zero-scales", action="store_true", help="Fail instead of warn on exact-zero scales.")
    ps.add_argument("--token", default=None, help="Optional HF Bearer token (defaults to HF_TOKEN env var).")
    ps.add_argument("--json-out")
    ps.add_argument("--md-out")
    ps.add_argument("--html-out", help="Optional path to write a self-contained interactive HTML dashboard.")
    ps.add_argument("--strict", action="store_true", help="Exit 2 on WARN or PASS_PARTIAL in addition to FAIL/ERROR.")

    # kl
    pkl = sub.add_parser("kl", help="Gate 2: Token-level forward KL divergence on greedy reference continuations.")
    pkl.add_argument("--ref", required=True, help="Reference MLX model directory (e.g. BF16 parent).")
    pkl.add_argument("--model", required=True, help="Candidate MLX model directory.")
    pkl.add_argument("--prompts-tsv", help="Optional TSV prompt file.")
    pkl.add_argument("--limit", type=_positive_int, default=None, help="Optional max prompt count.")
    pkl.add_argument("--continuation-tokens", type=_positive_int, default=16, help="Greedy reference continuation cap (1 = opening token only).")
    pkl.add_argument("--max-mean-kl", type=_finite_nonneg_float, default=None, help="Override heuristic fail threshold.")
    pkl.add_argument("--json-out")
    pkl.add_argument("--strict", action="store_true")

    # order
    po = sub.add_parser("order", help="Gate 3: Paired order-invariance, prompt validity, Wilson CIs, and ref deltas.")
    grp_o = po.add_mutually_exclusive_group(required=True)
    grp_o.add_argument("--model", help="Local MLX model directory (or model ID with --openai-url).")
    grp_o.add_argument("--trace", help="Offline paired JSONL logit trace.")
    po.add_argument("--ref", help="Optional reference model dir or trace for BF16-relative regression deltas.")
    po.add_argument("--openai-url", help="Optional OpenAI-compatible base URL (llama-server/vLLM/SGLang/Ollama).")
    po.add_argument("--prefix", default="", help="Optional assistant prefix for live MCQ probe.")
    po.add_argument("--mode", choices=("fast", "release"), default="fast")
    po.add_argument("--limit", type=_positive_int, default=None)
    po.add_argument("--max-a-twice", type=_prob_float, default=0.40)
    po.add_argument("--min-both-right", type=_prob_float, default=0.25)
    po.add_argument("--json-out")
    po.add_argument("--strict", action="store_true")

    # chat
    pc = sub.add_parser("chat", help="Gate 4: Dynamic control-token leakage, EOS health, and repetition loops.")
    grp_c = pc.add_mutually_exclusive_group(required=True)
    grp_c.add_argument("--model", help="Local MLX model directory (or model ID with --openai-url).")
    grp_c.add_argument("--trace", help="Offline saved generation JSON list.")
    pc.add_argument("--openai-url", help="Optional OpenAI-compatible base URL (llama-server/vLLM/SGLang/Ollama).")
    pc.add_argument("--prompts-tsv", help="Optional TSV file (family<TAB>prompt<TAB>ref).")
    pc.add_argument("--limit", type=_positive_int, default=None)
    pc.add_argument("--max-tokens", type=_positive_int, default=16)
    pc.add_argument("--temperature", type=_finite_nonneg_float, default=0.0)
    pc.add_argument("--seed", type=int, default=42)
    pc.add_argument("--json-out")
    pc.add_argument("--strict", action="store_true")

    # runtime (alias: batch)
    for cname in ("runtime", "batch"):
        pb = sub.add_parser(cname, help="Runtime Determinism Diagnostic: B=1 vs batched drift + BF16 control + kernel probes.")
        pb.add_argument("--model", help="Local MLX model directory (omit with --microprobes-only).")
        pb.add_argument("--ref", help="Optional BF16 reference model directory for excess-drift control.")
        pb.add_argument("--microprobes-only", action="store_true")
        pb.add_argument("--batch-size", type=_positive_int, default=8)
        pb.add_argument("--limit", type=_positive_int, default=16)
        pb.add_argument("--prefix", default="")
        pb.add_argument("--margin-eps", type=_finite_nonneg_float, default=0.25)
        pb.add_argument("--json-out")
        pb.add_argument("--strict", action="store_true")

    # fingerprint
    pf = sub.add_parser("fingerprint", help="Provenance receipt, CPU/GPU affine tie-break probe, and decoded-weight diff.")
    pf.add_argument("target")
    pf.add_argument("--compare")
    pf.add_argument("--mlx-probe", action="store_true")
    pf.add_argument("--json-out")
    pf.add_argument("--html-out", help="Optional path to write a self-contained interactive HTML report.")
    pf.add_argument("--strict", action="store_true")

    # memory
    pm = sub.add_parser("memory", help="Optional llama.cpp VRAM budget & accounting audit.")
    pm.add_argument("log")
    pm.add_argument("--baseline")
    pm.add_argument("--gpu-prefix", default="CUDA0")
    pm.add_argument("--budget-mib", type=_finite_pos_float, default=None)
    pm.add_argument("--json-out")
    pm.add_argument("--strict", action="store_true")

    # gate
    pg = sub.add_parser("gate", help="Unified pre-release gate separating Artifact Integrity, Deployment Checks, and Runtime Advisories.")
    pg.add_argument("model", help="Checkpoint dir, .gguf, or hf://org/repo[@rev][/file] URI.")
    pg.add_argument("--ref", help="Optional reference model dir (e.g. BF16 parent) for KL + ref-relative deltas + batch control.")
    pg.add_argument("--mode", choices=("fast", "release"), default="fast")
    pg.add_argument("--offline", action="store_true", help="Disable live MLX inference and refuse remote network I/O.")
    pg.add_argument("--token", default=None, help="Optional HF Bearer token for remote weight scans.")
    pg.add_argument("--workers", type=_positive_int, default=4, help="Bounded worker threads for remote HTTP 206 Range scans (default 4).")
    pg.add_argument("--order-trace")
    pg.add_argument("--ref-order-trace")
    pg.add_argument("--chat-trace")
    pg.add_argument("--prompts-tsv")
    pg.add_argument("--compare")
    pg.add_argument("--memory-log")
    pg.add_argument("--memory-baseline")
    pg.add_argument("--gpu-prefix", default="CUDA0")
    pg.add_argument("--budget-mib", type=_finite_pos_float, default=None)
    pg.add_argument("--batch-size", type=_positive_int, default=8)
    pg.add_argument("--max-chat-tokens", type=_positive_int, default=16)
    pg.add_argument("--kl-continuation-tokens", type=_positive_int, default=16)
    pg.add_argument("--chat-limit", type=_positive_int, default=None)
    pg.add_argument("--mcq-limit", type=_positive_int, default=None)
    pg.add_argument("--prefix", default="")
    pg.add_argument("--json-out")
    pg.add_argument("--md-out")
    pg.add_argument("--html-out", help="Optional path to write a self-contained interactive HTML report.")
    pg.add_argument("--strict", action="store_true", help="Exit 2 on WARN or PASS_PARTIAL in addition to FAIL/ERROR.")

    return p


def _handle_missing_mlx(exc: ModuleNotFoundError) -> int:
    sys.stderr.write(
        f"quantcheck: live MLX backend requires `mlx` and `mlx-lm` ({exc}). "
        'Install on Apple Silicon with `pip install "quantcheck[mlx] @ git+https://github.com/na-dev-12/quantcheck.git"`, '
        "or use offline traces / `--openai-url`.\n"
    )
    return 2


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        if args.cmd == "weights":
            if args.tensor_hashes and str(args.target).startswith(("hf://", "http://", "https://")):
                parser.error("--tensor-hashes is not supported on partial-download remote targets")
            _validate_out_paths(args.json_out, None, args.html_out)
            try:
                res = audit_weights(
                    args.target,
                    per_tensor_hashes=args.tensor_hashes,
                    fail_on_zero_scales=args.fail_on_zero_scales,
                    token=args.token,
                    workers=args.workers,
                )
            except (OSError, RuntimeError, ValueError, http.client.HTTPException, urllib.error.URLError) as exc:
                # A file that cannot be parsed is a result (ERROR, exit 2), not a usage mistake.
                err_msg = f"{type(exc).__name__}: {exc}"
                res = {
                    "gate": "weights",
                    "format": "error",
                    "status": "ERROR",
                    "target": str(args.target),
                    "error": err_msg,
                    "reasons": [err_msg],
                    "summary": {},
                }
            if args.summary:
                _emit_files(res, args.json_out, html_out=args.html_out)
                sys.stdout.write("\n".join(summary_lines(res, str(args.target))) + "\n")
            else:
                _emit(res, args.json_out, html_out=args.html_out)
            return _exit_code(res["status"], args.strict)

        if args.cmd == "demo":
            return run_demo(sys.stdout)

        if args.cmd == "sweep":
            _validate_out_paths(args.json_out, args.md_out, args.html_out)
            sweep_targets = list(args.targets or [])
            if args.targets_file:
                sweep_targets.extend(load_targets_file(args.targets_file))
            if not sweep_targets:
                parser.error("sweep requires at least one positional target or --targets-file")
            res = run_sweep(
                sweep_targets,
                workers=args.workers,
                fail_on_zero_scales=args.fail_on_zero_scales,
                token=args.token,
            )
            _emit(
                res,
                args.json_out,
                render_markdown=bool(args.md_out),
                md_out=args.md_out,
                html_out=args.html_out,
                markdown_renderer=render_sweep_markdown,
            )
            return _exit_code(res["overall_status"], args.strict)

        if args.cmd == "kl":
            probes = load_prompts_tsv(args.prompts_tsv) if args.prompts_tsv else list(DEFAULT_CHAT_PROBES)
            if args.limit is not None:
                probes = probes[: args.limit]
            res = audit_kl_mlx(
                args.ref,
                args.model,
                probes=probes,
                continuation_tokens=args.continuation_tokens,
                max_mean_kl=args.max_mean_kl,
            )
            _emit(res, args.json_out)
            return _exit_code(res["status"], args.strict)

        if args.cmd == "order":
            if args.trace and args.openai_url:
                parser.error("--trace cannot be combined with --openai-url")
            if args.openai_url and args.ref:
                parser.error("--ref is not supported with --openai-url; compare offline traces or local MLX checkpoints")
            if args.trace:
                res = audit_order_trace(
                    args.trace,
                    ref_trace_path=args.ref,
                    mode=args.mode,
                    limit=args.limit,
                    max_first_slot_twice_rate=args.max_a_twice,
                    min_both_correct_rate=args.min_both_right,
                )
            elif args.openai_url:
                probes = DEFAULT_MCQ_PROBES[: args.limit] if args.limit is not None else DEFAULT_MCQ_PROBES
                backend = OpenAICompatBackend(args.openai_url, args.model)
                res = audit_order_openai_api(
                    backend,
                    probes=probes,
                    assistant_prefix=args.prefix,
                    mode=args.mode,
                    max_first_slot_twice_rate=args.max_a_twice,
                    min_both_correct_rate=args.min_both_right,
                )
            else:
                probes = DEFAULT_MCQ_PROBES[: args.limit] if args.limit is not None else DEFAULT_MCQ_PROBES
                res = audit_order_mlx(
                    args.model,
                    ref_model_dir=args.ref,
                    probes=probes,
                    assistant_prefix=args.prefix,
                    mode=args.mode,
                    max_first_slot_twice_rate=args.max_a_twice,
                    min_both_correct_rate=args.min_both_right,
                )
            _emit(res, args.json_out)
            return _exit_code(res["status"], args.strict)

        if args.cmd == "chat":
            if args.trace and args.openai_url:
                parser.error("--trace cannot be combined with --openai-url")
            if args.trace:
                res = audit_chat_trace(args.trace, limit=args.limit)
            elif args.openai_url:
                probes = load_prompts_tsv(args.prompts_tsv) if args.prompts_tsv else list(DEFAULT_CHAT_PROBES)
                if args.limit is not None:
                    probes = probes[: args.limit]
                backend = OpenAICompatBackend(args.openai_url, args.model)
                res = audit_chat_openai_api(
                    backend, probes=probes, max_tokens=args.max_tokens, temperature=args.temperature, seed=args.seed
                )
            else:
                probes = load_prompts_tsv(args.prompts_tsv) if args.prompts_tsv else list(DEFAULT_CHAT_PROBES)
                if args.limit is not None:
                    probes = probes[: args.limit]
                res = audit_chat_mlx(
                    args.model,
                    probes=probes,
                    max_tokens=args.max_tokens,
                    temperature=args.temperature,
                    seed=args.seed,
                )
            _emit(res, args.json_out)
            return _exit_code(res["status"], args.strict)

        if args.cmd in ("runtime", "batch"):
            if args.microprobes_only:
                res = {"gate": "runtime_microprobes", "status": "PASS", "kernel_microprobes": run_kernel_microprobes_mlx()}
            else:
                if not args.model:
                    parser.error(f"{args.cmd} requires --model or --microprobes-only")
                res = audit_batch_mlx(
                    args.model,
                    ref_model_dir=args.ref,
                    probes=DEFAULT_MCQ_PROBES[: args.limit],
                    batch_size=args.batch_size,
                    assistant_prefix=args.prefix,
                    margin_eps=args.margin_eps,
                )
            _emit(res, args.json_out)
            return _exit_code(res["status"], args.strict)

        if args.cmd == "fingerprint":
            _validate_out_paths(args.json_out, None, args.html_out)
            res = audit_fingerprint(args.target, compare_to=args.compare, run_mlx_probe=args.mlx_probe)
            _emit(res, args.json_out, html_out=args.html_out)
            return _exit_code(res["status"], args.strict)

        if args.cmd == "memory":
            res = audit_memory_files(
                args.log, baseline_path=args.baseline, gpu_prefix=args.gpu_prefix, budget_mib=args.budget_mib
            )
            _emit(res, args.json_out)
            return _exit_code(res["status"], args.strict)

        if args.cmd == "gate":
            if args.offline and str(args.model).startswith(("hf://", "http://", "https://")):
                parser.error("--offline refuses remote hf:// or http(s):// targets")
            if args.offline and args.ref:
                parser.error("--ref requires live MLX (omit --offline); for offline order comparison use --ref-order-trace")
            if args.budget_mib is not None and not args.memory_log:
                parser.error("--budget-mib requires --memory-log")
            _validate_out_paths(args.json_out, args.md_out, args.html_out)
            res = run_release_gate(
                args.model,
                ref_model_dir=args.ref,
                mode=args.mode,
                live_mlx=(not args.offline),
                token=args.token,
                order_trace=args.order_trace,
                ref_order_trace=args.ref_order_trace,
                chat_trace=args.chat_trace,
                chat_prompts_tsv=args.prompts_tsv,
                compare_weights_to=args.compare,
                memory_log=args.memory_log,
                memory_baseline_log=args.memory_baseline,
                gpu_prefix=args.gpu_prefix,
                budget_mib=args.budget_mib,
                batch_size=args.batch_size,
                max_chat_tokens=args.max_chat_tokens,
                kl_continuation_tokens=args.kl_continuation_tokens,
                assistant_prefix=args.prefix,
                chat_limit=args.chat_limit,
                mcq_limit=args.mcq_limit,
                workers=args.workers,
            )
            _emit(res, args.json_out, render_markdown=True, md_out=args.md_out, html_out=args.html_out)
            return _exit_code(res["overall_status"], args.strict)

        parser.error(f"Unknown command: {args.cmd}")
        return 1
    except ModuleNotFoundError as exc:
        if exc.name and exc.name.split(".")[0] in ("mlx", "mlx_lm"):
            return _handle_missing_mlx(exc)
        raise
    except ValueError as exc:
        parser.error(str(exc))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
