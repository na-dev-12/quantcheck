"""Runtime Determinism Diagnostic: batch-vs-single drift, margin-filtered flips, BF16 control, and kernel probes."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import numpy as np

from .order import _apply_chat_template_safe, _format_mcq_prompt, _pick_winner
from .probes import DEFAULT_MCQ_PROBES, McqProbe
from .stats import wilson_ci95


def _top2_margin(vec: Sequence[float]) -> float:
    s = sorted((float(x) for x in vec), reverse=True)
    return (s[0] - s[1]) if len(s) >= 2 else float("inf")


def summarize_batch_drift(
    single_logits: Sequence[Sequence[float]],
    batched_logits: Sequence[Sequence[float]],
    *,
    margin_eps: float = 0.25,
    max_strict_margin_flip_rate: float = 0.05,
    max_abs_logit_diff_warn: float = 0.125,
    fail_on_runtime_drift: bool = False,
) -> dict[str, Any]:
    """Compare B=1 vs batched logit vectors, separating high-margin flips from near-tie kernel noise.

    Because B=1 (GEMV) vs B=N (GEMM) reduction order is a runtime kernel property rather than
    a corrupt weight file, raw drift defaults to `ADVISORY` rather than blocking checkpoint upload.
    """
    if len(single_logits) != len(batched_logits) or len(single_logits) == 0:
        raise ValueError("single_logits and batched_logits must be non-empty and equal length")

    n = len(single_logits)
    any_score_diff = 0
    total_flips = 0
    unique_winner_flips = 0
    tie_assisted_flips = 0
    strict_margin_flips = 0
    near_tie_flips = 0
    max_abs_diff = 0.0
    mean_diffs: list[float] = []
    flip_examples: list[dict[str, Any]] = []

    for idx, (s_vec, b_vec) in enumerate(zip(single_logits, batched_logits)):
        s_arr = np.asarray(s_vec, dtype=np.float64)
        b_arr = np.asarray(b_vec, dtype=np.float64)
        if s_arr.shape != b_arr.shape:
            raise ValueError(f"Row {idx}: shape mismatch {s_arr.shape} vs {b_arr.shape}")
        diffs = np.abs(s_arr - b_arr)
        row_max = float(np.max(diffs))
        if row_max > 0.0:
            any_score_diff += 1
        if row_max > max_abs_diff:
            max_abs_diff = row_max
        mean_diffs.append(float(np.mean(diffs)))

        sw, stie = _pick_winner(s_vec, "first")
        bw, btie = _pick_winner(b_vec, "first")
        s_margin = _top2_margin(s_vec)
        b_margin = _top2_margin(b_vec)
        min_margin = min(s_margin, b_margin)

        if sw != bw:
            total_flips += 1
            if (not stie) and (not btie):
                unique_winner_flips += 1
            else:
                tie_assisted_flips += 1
            if min_margin > margin_eps:
                strict_margin_flips += 1
            else:
                near_tie_flips += 1
            if len(flip_examples) < 8:
                flip_examples.append(
                    {
                        "index": idx,
                        "single_winner": sw,
                        "batched_winner": bw,
                        "single_tie": stie,
                        "batched_tie": btie,
                        "min_top2_margin": min_margin,
                        "max_abs_diff": row_max,
                        "single_logits": [float(x) for x in s_vec],
                        "batched_logits": [float(x) for x in b_vec],
                    }
                )

    total_flip_rate = total_flips / n
    strict_flip_rate = strict_margin_flips / n
    strict_ci = wilson_ci95(strict_margin_flips, n)
    total_ci = wilson_ci95(total_flips, n)

    reasons: list[str] = []
    status = "PASS"
    if strict_ci[0] > max_strict_margin_flip_rate and fail_on_runtime_drift:
        status = "FAIL"
        reasons.append(
            f"high-margin (>{margin_eps} logit) batch-vs-single flips: {strict_margin_flips}/{n} "
            f"({strict_flip_rate:.1%}, 95% Wilson CI [{strict_ci[0]:.1%}, {strict_ci[1]:.1%}])"
        )
    elif total_flips > 0 or max_abs_diff > max_abs_logit_diff_warn:
        status = "ADVISORY"
        reasons.append(
            f"runtime kernel batch drift (non-blocking): {any_score_diff}/{n} rows shifted, "
            f"max_abs_diff={max_abs_diff:.4g}, flips={total_flips}/{n} "
            f"(strict_margin={strict_margin_flips}, near_tie={near_tie_flips}, tie_assisted={tie_assisted_flips})"
        )

    return {
        "gate": "runtime_batch",
        "kind": "runtime_diagnostic",
        "status": status,
        "reasons": reasons,
        "summary": {
            "prompts": n,
            "margin_eps": margin_eps,
            "rows_with_score_diff": any_score_diff,
            "rows_with_score_diff_rate": any_score_diff / n,
            "total_winner_flips": total_flips,
            "total_flip_rate": total_flip_rate,
            "total_flip_ci95": [round(total_ci[0], 6), round(total_ci[1], 6)],
            "unique_winner_flips": unique_winner_flips,
            "tie_assisted_flips": tie_assisted_flips,
            "strict_margin_flips": strict_margin_flips,
            "strict_margin_flip_rate": strict_flip_rate,
            "strict_margin_flip_ci95": [round(strict_ci[0], 6), round(strict_ci[1], 6)],
            "near_tie_flips": near_tie_flips,
            "max_abs_logit_diff": max_abs_diff,
            "mean_abs_logit_diff": float(np.mean(mean_diffs)),
        },
        "flip_examples": flip_examples,
    }


def run_kernel_microprobes_mlx() -> dict[str, Any]:
    """Run zero-weight quantized_matmul micro-probes for 512-offset cancellation and row-count drift."""
    import mlx.core as mx

    w_cancel = mx.zeros((1, 128), dtype=mx.uint32)
    s_cancel = mx.full((1, 16), 129.0 / 16384.0, dtype=mx.bfloat16)
    b_cancel = mx.full((1, 16), -129.0 / 2048.0, dtype=mx.bfloat16)

    cancellation: dict[str, dict[str, float]] = {}
    for rows in (1, 7, 8):
        row_out: dict[str, float] = {}
        for offset in (511, 512, 513):
            x_np = np.zeros((rows, 1024), dtype=np.float32)
            x_np[:, 0] = -3.0 / 64.0
            x_np[:, offset] = 3.0 / 64.0
            x_mx = mx.array(x_np, dtype=mx.bfloat16)
            y = mx.quantized_matmul(
                x_mx, w_cancel, s_cancel, b_cancel, transpose=True, group_size=64, bits=4, mode="affine"
            )
            mx.eval(y)
            row_out[str(offset)] = float(y[0, 0].item())
        cancellation[f"rows_{rows}"] = row_out

    rng = np.random.default_rng(42)
    w_src = mx.array(rng.standard_normal((256, 1024)).astype(np.float32), dtype=mx.bfloat16)
    wq, sq, bq = mx.quantize(w_src, group_size=64, bits=4, mode="affine")
    x1 = mx.array(rng.standard_normal((1, 1024)).astype(np.float32), dtype=mx.bfloat16)
    mx.eval(wq, sq, bq, x1)

    outputs: dict[int, np.ndarray] = {}
    for rows in (1, 3, 4, 7, 8, 16):
        xr = mx.repeat(x1, rows, axis=0)
        yr = mx.quantized_matmul(xr, wq, sq, bq, transpose=True, group_size=64, bits=4, mode="affine")
        mx.eval(yr)
        outputs[rows] = np.asarray(yr[0].astype(mx.float32))

    rowcount_vs_1 = {}
    for rows in (3, 4, 7, 8, 16):
        diff = np.abs(outputs[rows] - outputs[1])
        rowcount_vs_1[f"rows_{rows}_vs_1"] = {
            "changed_coords": int(np.count_nonzero(diff > 0)),
            "total_coords": int(diff.size),
            "max_abs_diff": float(np.max(diff)),
        }
    diff_7_8 = np.abs(outputs[8] - outputs[7])
    rowcount_vs_1["rows_8_vs_7"] = {
        "changed_coords": int(np.count_nonzero(diff_7_8 > 0)),
        "total_coords": int(diff_7_8.size),
        "max_abs_diff": float(np.max(diff_7_8)),
    }

    return {
        "device": str(mx.default_device()),
        "mlx_version": mx.__version__,
        "cancellation_512_witness": cancellation,
        "rowcount_projection_drift": rowcount_vs_1,
    }


def _run_batch_pass_mlx(
    model_dir: str | Path,
    probes: Sequence[McqProbe],
    batch_size: int,
    assistant_prefix: str,
    instruction: str,
    enable_thinking: bool,
) -> tuple[list[list[float]], list[list[float]], dict[str, Any]]:
    import mlx.core as mx
    from mlx_lm import load as mlx_load

    model, tokenizer = mlx_load(str(Path(model_dir)))
    letter_ids = [int(tokenizer.encode(ch, add_special_tokens=False)[0]) for ch in "ABCD"]
    prefix_ids = tokenizer.encode(assistant_prefix, add_special_tokens=False) if assistant_prefix else []
    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        pad_id = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 0

    prompt_token_lists: list[list[int]] = []
    for q in probes:
        text = _format_mcq_prompt(q.question, q.choices, instruction)
        toks = _apply_chat_template_safe(tokenizer, text, enable_thinking=enable_thinking) + prefix_ids
        prompt_token_lists.append(toks)

    single_logits: list[list[float]] = []
    for toks in prompt_token_lists:
        x = mx.array([toks], dtype=mx.int32)
        out = model(x)[0, -1, :].astype(mx.float32)
        mx.eval(out)
        single_logits.append([float(out[i].item()) for i in letter_ids])

    batched_logits: list[list[float]] = []
    for start in range(0, len(prompt_token_lists), batch_size):
        chunk = prompt_token_lists[start : start + batch_size]
        max_len = max(len(t) for t in chunk)
        padded = [t + [int(pad_id)] * (max_len - len(t)) for t in chunk]
        x = mx.array(padded, dtype=mx.int32)
        out = model(x).astype(mx.float32)
        mx.eval(out)
        for row_idx, toks in enumerate(chunk):
            vec = out[row_idx, len(toks) - 1, :]
            batched_logits.append([float(vec[i].item()) for i in letter_ids])

    # Disentangle causal-mask right-padding vs pure batch-size accumulation on prompt 0
    toks0 = prompt_token_lists[0]
    x1_0 = mx.array([toks0], dtype=mx.int32)
    x1_pad = mx.array([toks0 + [int(pad_id)] * 8], dtype=mx.int32)
    xb_same = mx.array([toks0] * batch_size, dtype=mx.int32)
    y1_0 = model(x1_0)[0, -1, :].astype(mx.float32)
    y1_pad = model(x1_pad)[0, len(toks0) - 1, :].astype(mx.float32)
    yb_same = model(xb_same)[0, -1, :].astype(mx.float32)
    mx.eval(y1_0, y1_pad, yb_same)
    a0, ap, ab = np.asarray(y1_0), np.asarray(y1_pad), np.asarray(yb_same)
    pad_diff = np.abs(a0 - ap)
    same_diff = np.abs(a0 - ab)
    controls = {
        "b1_unpadded_vs_b1_right_padded_8": {
            "vocab_size": int(a0.size),
            "changed_logits": int(np.count_nonzero(pad_diff > 0)),
            "max_abs_diff": float(np.max(pad_diff)),
        },
        f"b1_vs_b{batch_size}_identical_unpadded": {
            "vocab_size": int(a0.size),
            "changed_logits": int(np.count_nonzero(same_diff > 0)),
            "max_abs_diff": float(np.max(same_diff)),
            "top1_single": int(np.argmax(a0)),
            "top1_batched": int(np.argmax(ab)),
        },
    }
    del model
    return single_logits, batched_logits, controls


def audit_batch_mlx(
    model_dir: str | Path,
    *,
    ref_model_dir: str | Path | None = None,
    probes: Sequence[McqProbe] = DEFAULT_MCQ_PROBES[:16],
    batch_size: int = 8,
    assistant_prefix: str = "",
    instruction: str = "Answer with only the letter of the correct choice.",
    enable_thinking: bool = False,
    margin_eps: float = 0.25,
) -> dict[str, Any]:
    single_logits, batched_logits, controls = _run_batch_pass_mlx(
        model_dir, probes, batch_size, assistant_prefix, instruction, enable_thinking
    )
    res = summarize_batch_drift(single_logits, batched_logits, margin_eps=margin_eps)
    res["source"] = str(model_dir)
    res["mode"] = "mlx_live"
    res["batch_size"] = batch_size
    res["controls"] = controls

    if ref_model_dir is not None:
        r_single, r_batched, r_ctrl = _run_batch_pass_mlx(
            ref_model_dir, probes, batch_size, assistant_prefix, instruction, enable_thinking
        )
        r_sum = summarize_batch_drift(r_single, r_batched, margin_eps=margin_eps)
        res["reference_control"] = {
            "ref_source": str(ref_model_dir),
            "ref_max_abs_logit_diff": r_sum["summary"]["max_abs_logit_diff"],
            "ref_total_winner_flips": r_sum["summary"]["total_winner_flips"],
            "ref_strict_margin_flips": r_sum["summary"]["strict_margin_flips"],
            "excess_max_abs_logit_diff": round(
                res["summary"]["max_abs_logit_diff"] - r_sum["summary"]["max_abs_logit_diff"], 6
            ),
            "excess_strict_margin_flips": res["summary"]["strict_margin_flips"] - r_sum["summary"]["strict_margin_flips"],
            "ref_b1_vs_b_identical_max_abs": r_ctrl[f"b1_vs_b{batch_size}_identical_unpadded"]["max_abs_diff"],
        }

    res["kernel_microprobes"] = run_kernel_microprobes_mlx()
    return res
