"""Gate 2: Paired order-invariance, prompt-validity precondition, Wilson CIs, and BF16-relative deltas."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from .backends import OpenAICompatBackend
from .probes import DEFAULT_MCQ_PROBES, McqProbe
from .stats import mcnemar_exact_p, wilson_ci95

LETTERS = "ABCDE"


def _pick_winner(logits: Sequence[float], tie_mode: str = "first") -> tuple[int | None, bool]:
    arr = list(logits)
    m = max(arr)
    idxs = [i for i, v in enumerate(arr) if v == m]
    has_tie = len(idxs) > 1
    if not has_tie:
        return idxs[0], False
    if tie_mode == "first":
        return idxs[0], True
    if tie_mode == "last":
        return idxs[-1], True
    if tie_mode == "unique":
        return None, True
    raise ValueError(f"Unknown tie_mode: {tie_mode}")


def _record_outcomes(records: Sequence[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Map record ID -> per-question outcomes for paired reference comparison."""
    out: dict[str, dict[str, Any]] = {}
    for idx, rec in enumerate(records):
        rid = str(rec.get("id", idx))
        fl, rl = rec["forward"]["logits"], rec["reversed"]["logits"]
        fk = LETTERS.index(rec["forward"]["key"])
        rk = LETTERS.index(rec["reversed"]["key"])
        fw, _ = _pick_winner(fl, "first")
        rw, _ = _pick_winner(rl, "first")
        both_ok = (fw == fk) and (rw == rk)
        a_twice = (len(fl) == 4) and (fw == 0) and (rw == 0)
        out[rid] = {"both_ok": both_ok, "a_twice": a_twice}
    return out


def _validate_prob(name: str, val: float) -> float:
    if not isinstance(val, (int, float)) or isinstance(val, bool) or not math.isfinite(float(val)):
        raise ValueError(f"{name} must be a finite number in [0, 1], got {val!r}")
    f = float(val)
    if f < 0.0 or f > 1.0:
        raise ValueError(f"{name} must be in [0, 1], got {val!r}")
    return f


def summarize_paired_records(
    records: Sequence[dict[str, Any]],
    *,
    ref_records: Sequence[dict[str, Any]] | None = None,
    mode: str = "fast",
    max_first_slot_twice_rate: float = 0.40,
    min_both_correct_rate: float = 0.25,
    max_tie_rate: float = 0.15,
    min_median_letter_mass: float = 0.50,
    max_ref_both_drop: float = 0.05,
    max_ref_a_twice_increase: float = 0.10,
) -> dict[str, Any]:
    """Compute paired forward/reversed consistency, Wilson 95% CIs, prompt validity, and ref deltas."""
    n = len(records)
    if n == 0:
        raise ValueError("No paired MCQ records supplied")
    max_first_slot_twice_rate = _validate_prob("max_first_slot_twice_rate", max_first_slot_twice_rate)
    min_both_correct_rate = _validate_prob("min_both_correct_rate", min_both_correct_rate)
    max_tie_rate = _validate_prob("max_tie_rate", max_tie_rate)
    min_median_letter_mass = _validate_prob("min_median_letter_mass", min_median_letter_mass)
    max_ref_both_drop = _validate_prob("max_ref_both_drop", max_ref_both_drop)
    max_ref_a_twice_increase = _validate_prob("max_ref_a_twice_increase", max_ref_a_twice_increase)

    fwd_right = rev_right = 0
    both_first = both_last = both_unique = 0
    four_way = picked_a_twice = picked_a_twice_strict = 0
    repeated_same_wrong_option = both_wrong_diff_option = same_option_either = 0
    any_tie_questions = ties_forward = ties_reversed = 0

    fwd_letter_counts: dict[str, int] = {}
    rev_letter_counts: dict[str, int] = {}
    letter_masses: list[float] = []
    unrestricted_letter_hits = unrestricted_total = 0

    for rec in records:
        fl = rec["forward"]["logits"]
        rl = rec["reversed"]["logits"]
        k = len(fl)
        if k != len(rl) or k < 2 or k > len(LETTERS):
            raise ValueError(f"Invalid choice count for {rec.get('id')}: {k} vs {len(rl)}")

        f_key_idx = LETTERS.index(rec["forward"]["key"])
        r_key_idx = LETTERS.index(rec["reversed"]["key"])

        fw_first, ftie = _pick_winner(fl, "first")
        rw_first, rtie = _pick_winner(rl, "first")
        fw_last, _ = _pick_winner(fl, "last")
        rw_last, _ = _pick_winner(rl, "last")
        fw_uniq, _ = _pick_winner(fl, "unique")
        rw_uniq, _ = _pick_winner(rl, "unique")

        ties_forward += int(ftie)
        ties_reversed += int(rtie)
        any_tie_questions += int(ftie or rtie)

        assert fw_first is not None and rw_first is not None
        fwd_letter_counts[LETTERS[fw_first]] = fwd_letter_counts.get(LETTERS[fw_first], 0) + 1
        rev_letter_counts[LETTERS[rw_first]] = rev_letter_counts.get(LETTERS[rw_first], 0) + 1

        f_ok = fw_first == f_key_idx
        r_ok = rw_first == r_key_idx
        fwd_right += int(f_ok)
        rev_right += int(r_ok)
        both_first += int(f_ok and r_ok)
        both_last += int(fw_last == f_key_idx and rw_last == r_key_idx)
        both_unique += int(fw_uniq == f_key_idx and rw_uniq == r_key_idx)

        r_mapped_to_fwd = (k - 1) - rw_first
        same_underlying = fw_first == r_mapped_to_fwd
        if same_underlying:
            same_option_either += 1
        if (not f_ok) and (not r_ok):
            if same_underlying:
                repeated_same_wrong_option += 1
            else:
                both_wrong_diff_option += 1

        if k == 4:
            four_way += 1
            if fw_first == 0 and rw_first == 0:
                picked_a_twice += 1
                if not ftie and not rtie:
                    picked_a_twice_strict += 1

        for side in (rec["forward"], rec["reversed"]):
            if side.get("letter_prob_mass") is not None:
                letter_masses.append(float(side["letter_prob_mass"]))
            if side.get("unrestricted_top") is not None:
                unrestricted_total += 1
                if str(side["unrestricted_top"]).strip() in LETTERS[:k]:
                    unrestricted_letter_hits += 1

    both_rate = both_first / n
    both_ci = wilson_ci95(both_first, n)
    a_twice_rate = (picked_a_twice / four_way) if four_way else 0.0
    a_twice_ci = wilson_ci95(picked_a_twice, four_way) if four_way else (0.0, 0.0)
    tie_rate = any_tie_questions / n
    median_mass = float(np.median(letter_masses)) if letter_masses else None
    mean_mass = float(np.mean(letter_masses)) if letter_masses else None

    # Prompt-validity precondition: require >= min_median_letter_mass (default 50%) on {A..D}
    if median_mass is None:
        prompt_validity = "UNMEASURED"
    elif median_mass < min_median_letter_mass:
        prompt_validity = "UNCONSTRAINED_TAIL_NOISE"
    elif median_mass < 0.80:
        prompt_validity = "PARTIALLY_CONSTRAINED"
    else:
        prompt_validity = "VALID"

    # Paired reference comparison (e.g., vs BF16)
    vs_ref: dict[str, Any] | None = None
    if ref_records is not None:
        cand_map = _record_outcomes(records)
        ref_map = _record_outcomes(ref_records)
        common = [rid for rid in cand_map if rid in ref_map]
        if common:
            gains = sum(1 for rid in common if cand_map[rid]["both_ok"] and not ref_map[rid]["both_ok"])
            losses = sum(1 for rid in common if ref_map[rid]["both_ok"] and not cand_map[rid]["both_ok"])
            ref_both = sum(1 for rid in common if ref_map[rid]["both_ok"])
            cand_both = sum(1 for rid in common if cand_map[rid]["both_ok"])
            ref_a = sum(1 for rid in common if ref_map[rid]["a_twice"])
            cand_a = sum(1 for rid in common if cand_map[rid]["a_twice"])
            a_up = sum(1 for rid in common if cand_map[rid]["a_twice"] and not ref_map[rid]["a_twice"])
            a_dn = sum(1 for rid in common if ref_map[rid]["a_twice"] and not cand_map[rid]["a_twice"])
            vs_ref = {
                "paired_questions": len(common),
                "ref_both_correct": ref_both,
                "cand_both_correct": cand_both,
                "delta_both_correct_rate": (cand_both - ref_both) / len(common),
                "paired_gains": gains,
                "paired_losses": losses,
                "mcnemar_both_p": mcnemar_exact_p(gains, losses),
                "ref_a_twice": ref_a,
                "cand_a_twice": cand_a,
                "delta_a_twice_rate": (cand_a - ref_a) / len(common),
                "mcnemar_a_twice_p": mcnemar_exact_p(a_up, a_dn),
            }

    reasons: list[str] = []
    status = "PASS"

    # In fast mode, require 95% Wilson CI clearance to avoid small-N single-example false FAILs.
    # In release mode (or when N >= 100), point estimate + CI both enforce strict release limits.
    use_ci_bound = (mode == "fast") and (n < 100)

    if vs_ref is not None:
        # Reference-anchored grading: judge quantization-induced regression relative to BF16/ref!
        d_both = vs_ref["delta_both_correct_rate"]
        d_a = vs_ref["delta_a_twice_rate"]
        if d_both < -max_ref_both_drop and vs_ref["mcnemar_both_p"] < 0.01:
            status = "FAIL"
            reasons.append(
                f"statistically significant both-order regression vs reference: "
                f"{d_both:+.1%} (gains={vs_ref['paired_gains']}, losses={vs_ref['paired_losses']}, "
                f"McNemar p={vs_ref['mcnemar_both_p']:.2e})"
            )
        if d_a > max_ref_a_twice_increase and vs_ref["mcnemar_a_twice_p"] < 0.01:
            status = "FAIL"
            reasons.append(
                f"statistically significant A/A bias increase vs reference: "
                f"{d_a:+.1%} (McNemar p={vs_ref['mcnemar_a_twice_p']:.2e})"
            )
    else:
        # Absolute grading (with Wilson bound guard in fast mode)
        a_check_val = a_twice_ci[0] if use_ci_bound else a_twice_rate
        both_check_val = both_ci[1] if use_ci_bound else both_rate

        if four_way > 0 and a_check_val > max_first_slot_twice_rate:
            status = "FAIL"
            reasons.append(
                f"slot-1/A collapse: picked A in both orders on {picked_a_twice:,}/{four_way:,} "
                f"({a_twice_rate:.1%}, 95% Wilson CI [{a_twice_ci[0]:.1%}, {a_twice_ci[1]:.1%}]) "
                f"> limit {max_first_slot_twice_rate:.0%}"
            )
        if both_check_val < min_both_correct_rate:
            status = "FAIL"
            reasons.append(
                f"both-order accuracy {both_first:,}/{n:,} "
                f"({both_rate:.1%}, 95% Wilson CI [{both_ci[0]:.1%}, {both_ci[1]:.1%}]) "
                f"< floor {min_both_correct_rate:.0%}"
            )

    if prompt_validity == "UNCONSTRAINED_TAIL_NOISE":
        ref_masses = []
        if ref_records is not None:
            for rrec in ref_records:
                for side in (rrec["forward"], rrec["reversed"]):
                    if side.get("letter_prob_mass") is not None:
                        ref_masses.append(float(side["letter_prob_mass"]))
        ref_med_mass = float(np.median(ref_masses)) if ref_masses else None
        if ref_med_mass is not None and ref_med_mass >= min_median_letter_mass:
            if status == "PASS":
                status = "WARN"
            reasons.append(
                f"prompt_validity=UNCONSTRAINED_TAIL_NOISE (candidate collapsed from valid reference mass "
                f"{ref_med_mass:.2%} down to {median_mass:.3%}, floor {min_median_letter_mass:.0%})"
            )
        else:
            if status == "PASS":
                status = "WARN"
            reasons.append(
                f"prompt_validity=UNCONSTRAINED_TAIL_NOISE: median unrestricted letter mass is {median_mass:.3%} "
                f"(< {min_median_letter_mass:.0%}); supply a constraining assistant prefix or compare against BF16"
            )
    if tie_rate > max_tie_rate:
        if status == "PASS":
            status = "WARN"
        reasons.append(
            f"high logit tie rate: {any_tie_questions:,}/{n:,} ({tie_rate:.1%}); "
            f"both_right range across tie rules is [{both_unique}, {max(both_first, both_last)}]"
        )

    return {
        "gate": "order",
        "status": status,
        "prompt_validity": prompt_validity,
        "reasons": reasons,
        "summary": {
            "questions": n,
            "four_way_questions": four_way,
            "forward_correct": fwd_right,
            "reversed_correct": rev_right,
            "both_correct": both_first,
            "both_correct_rate": both_rate,
            "both_correct_ci95": [round(both_ci[0], 6), round(both_ci[1], 6)],
            "both_correct_last_tie": both_last,
            "both_correct_strict_unique": both_unique,
            "tie_spread": abs(both_first - both_last),
            "any_tie_questions": any_tie_questions,
            "ties_forward": ties_forward,
            "ties_reversed": ties_reversed,
            "tie_rate": tie_rate,
            "picked_A_twice_4way": picked_a_twice,
            "picked_A_twice_strict_4way": picked_a_twice_strict,
            "picked_A_twice_rate": a_twice_rate,
            "picked_A_twice_ci95": [round(a_twice_ci[0], 6), round(a_twice_ci[1], 6)],
            "same_option_both_orders": same_option_either,
            "repeated_same_wrong_option": repeated_same_wrong_option,
            "both_wrong_different_option": both_wrong_diff_option,
            "forward_letter_counts": dict(sorted(fwd_letter_counts.items())),
            "reversed_letter_counts": dict(sorted(rev_letter_counts.items())),
            "median_unrestricted_letter_mass": median_mass,
            "mean_unrestricted_letter_mass": mean_mass,
            "unrestricted_top_is_letter": unrestricted_letter_hits if unrestricted_total else None,
            "unrestricted_displays": unrestricted_total if unrestricted_total else None,
        },
        "vs_reference": vs_ref,
    }


def audit_order_trace(
    trace_path: str | Path,
    *,
    ref_trace_path: str | Path | None = None,
    mode: str = "release",
    limit: int | None = None,
    max_first_slot_twice_rate: float = 0.40,
    min_both_correct_rate: float = 0.25,
    max_tie_rate: float = 0.15,
) -> dict[str, Any]:
    if limit is not None and limit < 1:
        raise ValueError(f"limit must be >= 1, got {limit}")
    path = Path(trace_path)
    records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if limit is not None:
        records = records[:limit]
    ref_records = None
    if ref_trace_path is not None:
        ref_records = [
            json.loads(line)
            for line in Path(ref_trace_path).read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        if limit is not None:
            ref_records = ref_records[:limit]
    out = summarize_paired_records(
        records,
        ref_records=ref_records,
        mode=mode,
        max_first_slot_twice_rate=max_first_slot_twice_rate,
        min_both_correct_rate=min_both_correct_rate,
        max_tie_rate=max_tie_rate,
    )
    out["source"] = str(path)
    if ref_trace_path is not None:
        out["ref_source"] = str(ref_trace_path)
    out["mode"] = "trace"
    return out


def _format_mcq_prompt(question: str, choices: Sequence[str], instruction: str) -> str:
    lines = [question.strip(), ""]
    for letter, choice in zip(LETTERS, choices):
        lines.append(f"{letter}. {choice}")
    lines.append("")
    lines.append(instruction)
    return "\n".join(lines)


def _apply_chat_template_safe(tokenizer: Any, user_text: str, enable_thinking: bool = False) -> list[int]:
    msgs = [{"role": "user", "content": user_text}]
    try:
        ids = tokenizer.apply_chat_template(
            msgs,
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=enable_thinking,
        )
    except TypeError:
        ids = tokenizer.apply_chat_template(
            msgs,
            tokenize=True,
            add_generation_prompt=True,
        )
    if hasattr(ids, "get") and "input_ids" in ids:
        ids = ids["input_ids"]
    return [int(x) for x in ids]


def _score_mcq_records_mlx(
    model_dir: str | Path,
    probes: Sequence[McqProbe],
    assistant_prefix: str,
    instruction: str,
    enable_thinking: bool,
) -> list[dict[str, Any]]:
    import mlx.core as mx
    from mlx_lm import load as mlx_load

    model, tokenizer = mlx_load(str(Path(model_dir)))
    letter_ids: list[int] = []
    for ch in "ABCD":
        enc = tokenizer.encode(ch, add_special_tokens=False)
        if len(enc) != 1:
            raise ValueError(f"Expected single token for letter {ch!r}, got {enc}")
        letter_ids.append(int(enc[0]))
    prefix_ids = tokenizer.encode(assistant_prefix, add_special_tokens=False) if assistant_prefix else []

    records: list[dict[str, Any]] = []
    for q in probes:
        sides: dict[str, dict[str, Any]] = {}
        fwd_choices = list(q.choices)
        rev_choices = list(reversed(q.choices))
        fwd_key = LETTERS[q.answer_index]
        rev_key = LETTERS[len(q.choices) - 1 - q.answer_index]

        for side_name, choices, key in (("forward", fwd_choices, fwd_key), ("reversed", rev_choices, rev_key)):
            prompt_text = _format_mcq_prompt(q.question, choices, instruction)
            toks = _apply_chat_template_safe(tokenizer, prompt_text, enable_thinking=enable_thinking) + prefix_ids
            x = mx.array([toks], dtype=mx.int32)
            logits = model(x)[0, -1, :].astype(mx.float32)
            mx.eval(logits)
            logits_np = np.asarray(logits)
            max_l = float(np.max(logits_np))
            log_z = max_l + float(math.log(np.sum(np.exp(logits_np - max_l))))
            four = [float(logits_np[i]) for i in letter_ids]
            letter_mass = float(sum(math.exp(v - log_z) for v in four))
            top_id = int(np.argmax(logits_np))
            top_str = tokenizer.decode([top_id])
            sides[side_name] = {
                "key": key,
                "logits": four,
                "letter_prob_mass": letter_mass,
                "unrestricted_top_id": top_id,
                "unrestricted_top": top_str,
            }
        records.append({"id": q.qid, "forward": sides["forward"], "reversed": sides["reversed"]})
    del model
    return records


def audit_order_mlx(
    model_dir: str | Path,
    *,
    ref_model_dir: str | Path | None = None,
    probes: Sequence[McqProbe] = DEFAULT_MCQ_PROBES,
    assistant_prefix: str = "",
    instruction: str = "Answer with only the letter of the correct choice.",
    enable_thinking: bool = False,
    mode: str = "fast",
    max_first_slot_twice_rate: float = 0.40,
    min_both_correct_rate: float = 0.25,
    max_tie_rate: float = 0.15,
    min_median_letter_mass: float = 0.50,
) -> dict[str, Any]:
    if ref_model_dir is not None:
        from mlx_lm import load as mlx_load
        from .kl import verify_tokenizer_compatibility

        _, cand_tok = mlx_load(str(Path(model_dir)))
        _, ref_tok = mlx_load(str(Path(ref_model_dir)))
        verify_tokenizer_compatibility(
            ref_tok,
            cand_tok,
            sample_prompts=("A", "B", "C", "D"),
            chat_prompts=[_format_mcq_prompt(q.question, q.choices, instruction) for q in probes],
            enable_thinking=enable_thinking,
        )
    records = _score_mcq_records_mlx(model_dir, probes, assistant_prefix, instruction, enable_thinking)
    ref_records = (
        _score_mcq_records_mlx(ref_model_dir, probes, assistant_prefix, instruction, enable_thinking)
        if ref_model_dir is not None
        else None
    )
    out = summarize_paired_records(
        records,
        ref_records=ref_records,
        mode=mode,
        max_first_slot_twice_rate=max_first_slot_twice_rate,
        min_both_correct_rate=min_both_correct_rate,
        max_tie_rate=max_tie_rate,
        min_median_letter_mass=min_median_letter_mass,
    )
    out["source"] = str(model_dir)
    if ref_model_dir is not None:
        out["ref_source"] = str(ref_model_dir)
    out["mode"] = "mlx_live"
    out["assistant_prefix"] = assistant_prefix
    out["sample_records"] = records[:4]
    return out


def audit_order_openai_api(
    backend: OpenAICompatBackend,
    *,
    probes: Sequence[McqProbe] = DEFAULT_MCQ_PROBES,
    assistant_prefix: str = "",
    instruction: str = "Answer with only the letter of the correct choice.",
    enable_thinking: bool = False,
    mode: str = "fast",
    max_first_slot_twice_rate: float = 0.40,
    min_both_correct_rate: float = 0.25,
    max_tie_rate: float = 0.15,
    min_median_letter_mass: float = 0.50,
) -> dict[str, Any]:
    """Run paired order-invariance audit against any llama-server / vLLM / SGLang OpenAI endpoint."""
    records: list[dict[str, Any]] = []
    for q in probes:
        sides: dict[str, dict[str, Any]] = {}
        fwd_choices = list(q.choices)
        rev_choices = list(reversed(q.choices))
        fwd_key = LETTERS[q.answer_index]
        rev_key = LETTERS[len(q.choices) - 1 - q.answer_index]
        for side_name, choices, key in (("forward", fwd_choices, fwd_key), ("reversed", rev_choices, rev_key)):
            prompt_text = _format_mcq_prompt(q.question, choices, instruction)
            sc = backend.score_mcq_letters(
                prompt_text,
                letters=("A", "B", "C", "D"),
                assistant_prefix=assistant_prefix,
                enable_thinking=enable_thinking,
            )
            sides[side_name] = {
                "key": key,
                "logits": sc.logits,
                "letter_prob_mass": sc.letter_prob_mass,
                "unrestricted_top": sc.unrestricted_top,
            }
        records.append({"id": q.qid, "forward": sides["forward"], "reversed": sides["reversed"]})
    out = summarize_paired_records(
        records,
        mode=mode,
        max_first_slot_twice_rate=max_first_slot_twice_rate,
        min_both_correct_rate=min_both_correct_rate,
        max_tie_rate=max_tie_rate,
        min_median_letter_mass=min_median_letter_mass,
    )
    out["experimental"] = True
    out["assistant_prefix"] = assistant_prefix
    out["source"] = f"{backend.base_url}::{backend.model}"
    out["mode"] = "openai_api"
    return out
