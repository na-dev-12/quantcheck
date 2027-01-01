"""Gate 2: Token-level forward KL divergence on greedy reference continuations with prompt-clustered bootstrap."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from .order import _apply_chat_template_safe
from .probes import ChatProbe, DEFAULT_CHAT_PROBES


def _validate_finite_float(name: str, val: float, *, min_val: float | None = None, max_val: float | None = None) -> float:
    if not isinstance(val, (int, float)) or isinstance(val, bool) or not math.isfinite(float(val)):
        raise ValueError(f"{name} must be a finite number, got {val!r}")
    f = float(val)
    if min_val is not None and f < min_val:
        raise ValueError(f"{name} must be >= {min_val}, got {val!r}")
    if max_val is not None and f > max_val:
        raise ValueError(f"{name} must be <= {max_val}, got {val!r}")
    return f


def prompt_suite_sha256(probes: Sequence[ChatProbe]) -> str:
    h = hashlib.sha256()
    for p in probes:
        h.update(f"{p.family}\t{p.prompt}\t{p.reference}\n".encode("utf-8"))
    return h.hexdigest()


def _vocab_fingerprint(tokenizer: Any) -> tuple[str, int]:
    """Hash complete deterministic vocabulary (token -> id) mapping."""
    get_vocab = getattr(tokenizer, "get_vocab", None)
    if not callable(get_vocab):
        raise ValueError("Tokenizer does not expose get_vocab(); cannot verify full vocabulary compatibility")
    vocab = get_vocab()
    if not isinstance(vocab, dict) or not vocab:
        raise ValueError("Tokenizer returned empty or invalid vocabulary mapping")
    h = hashlib.sha256()
    for tok, tid in sorted(vocab.items(), key=lambda kv: (int(kv[1]), str(kv[0]))):
        h.update(f"{int(tid)}\t{tok}\n".encode("utf-8", errors="surrogatepass"))
    return h.hexdigest(), len(vocab)


def verify_tokenizer_compatibility(
    ref_tokenizer: Any,
    cand_tokenizer: Any,
    *,
    sample_prompts: Sequence[str] = ("What is 29 plus 54?", "A", "B", "C", "D"),
    chat_prompts: Sequence[str] | None = None,
    enable_thinking: bool = False,
    expected_ref_chat_ids: Sequence[Sequence[int]] | None = None,
) -> dict[str, Any]:
    """Verify full vocabulary ID mapping, special-token roles, and rendered chat IDs match."""
    ref_vocab_hash, ref_vocab_len = _vocab_fingerprint(ref_tokenizer)
    cand_vocab_hash, cand_vocab_len = _vocab_fingerprint(cand_tokenizer)
    if ref_vocab_len != cand_vocab_len:
        raise ValueError(
            f"Incompatible tokenizers between reference and candidate: vocab_size {ref_vocab_len} != {cand_vocab_len}"
        )
    if ref_vocab_hash != cand_vocab_hash:
        raise ValueError(
            "Incompatible vocabulary ID mappings between reference and candidate tokenizers "
            f"(ref={ref_vocab_hash[:12]}, cand={cand_vocab_hash[:12]})"
        )

    for role_attr in ("bos_token_id", "eos_token_id", "pad_token_id", "unk_token_id"):
        r_val = getattr(ref_tokenizer, role_attr, None)
        c_val = getattr(cand_tokenizer, role_attr, None)
        if r_val != c_val:
            raise ValueError(
                f"Incompatible special-token role {role_attr}: reference={r_val!r} != candidate={c_val!r}"
            )

    for text in sample_prompts:
        r_ids = list(ref_tokenizer.encode(text, add_special_tokens=False))
        c_ids = list(cand_tokenizer.encode(text, add_special_tokens=False))
        if r_ids != c_ids:
            raise ValueError(
                f"Incompatible tokenizers on {text!r}: reference IDs {r_ids} != candidate IDs {c_ids}"
            )

    ref_tpl = str(getattr(ref_tokenizer, "chat_template", "") or "")
    cand_tpl = str(getattr(cand_tokenizer, "chat_template", "") or "")
    ref_tpl_hash = hashlib.sha256(ref_tpl.encode("utf-8")).hexdigest()
    cand_tpl_hash = hashlib.sha256(cand_tpl.encode("utf-8")).hexdigest()
    tpl_exact_match = ref_tpl_hash == cand_tpl_hash

    prompts_to_render = list(chat_prompts) if chat_prompts is not None else list(sample_prompts[:1])
    if not prompts_to_render:
        raise ValueError("Cannot verify chat-template rendering compatibility without prompts")
    if expected_ref_chat_ids is not None and len(expected_ref_chat_ids) != len(prompts_to_render):
        raise ValueError("expected_ref_chat_ids length must match chat_prompts length")
    if not (
        callable(getattr(ref_tokenizer, "apply_chat_template", None))
        and callable(getattr(cand_tokenizer, "apply_chat_template", None))
    ):
        raise ValueError(
            "Both reference and candidate tokenizers must expose apply_chat_template() to verify prompt compatibility"
        )

    for idx, p_text in enumerate(prompts_to_render):
        r_chat = (
            [int(t) for t in expected_ref_chat_ids[idx]]
            if expected_ref_chat_ids is not None
            else _apply_chat_template_safe(ref_tokenizer, p_text, enable_thinking=enable_thinking)
        )
        c_chat = _apply_chat_template_safe(cand_tokenizer, p_text, enable_thinking=enable_thinking)
        if r_chat != c_chat:
            raise ValueError(
                f"Incompatible rendered chat-template token IDs on prompt {idx} "
                f"(enable_thinking={enable_thinking}, ref len={len(r_chat)}, cand len={len(c_chat)})"
            )

    ref_added = getattr(ref_tokenizer, "added_tokens_decoder", None) or {}
    cand_added = getattr(cand_tokenizer, "added_tokens_decoder", None) or {}
    ref_added_map = {int(k): getattr(v, "content", str(v)) for k, v in ref_added.items()}
    cand_added_map = {int(k): getattr(v, "content", str(v)) for k, v in cand_added.items()}
    if ref_added_map != cand_added_map:
        raise ValueError("Incompatible added/special token IDs between reference and candidate tokenizers")

    return {
        "vocab_size": ref_vocab_len,
        "vocab_sha256": ref_vocab_hash,
        "ref_chat_template_sha256": ref_tpl_hash,
        "cand_chat_template_sha256": cand_tpl_hash,
        "chat_template_exact_match": tpl_exact_match,
        "enable_thinking": enable_thinking,
        "rendered_prompt_ids_match": True,
        "rendered_prompts_checked": len(prompts_to_render),
        "added_special_tokens": len(ref_added_map),
        "compatible": True,
    }


def forward_kl_from_logits(ref_logits: np.ndarray, cand_logits: np.ndarray) -> float:
    """Compute exact forward D_KL(P_ref || Q_cand) in nats using float64 log-softmax."""
    r = np.asarray(ref_logits, dtype=np.float64)
    c = np.asarray(cand_logits, dtype=np.float64)
    if r.shape != c.shape:
        raise ValueError(f"Logit shape mismatch: {r.shape} vs {c.shape}")
    r_shift = r - np.max(r)
    c_shift = c - np.max(c)
    log_p = r_shift - np.log(np.sum(np.exp(r_shift)))
    log_q = c_shift - np.log(np.sum(np.exp(c_shift)))
    p = np.exp(log_p)
    terms = np.where(p > 0.0, p * (log_p - log_q), 0.0)
    kl = float(np.sum(terms))
    return max(0.0, kl)


def scale_aware_kl_thresholds(model_dir: str | Path) -> tuple[float, float, str]:
    """Select heuristic (warn_mean_kl, fail_mean_kl, scale_tier) from config.json dimensions.

    NOTE: Only sub_2b tolerances were empirically checked on Qwen3-0.6B; larger tiers are
    unvalidated heuristic defaults and can be overridden via explicit --max-mean-kl.
    """
    cfg_path = Path(model_dir) / "config.json"
    if not cfg_path.is_file():
        return (0.20, 0.75, "unknown_scale_heuristic")
    try:
        raw_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        cfg = raw_cfg.get("text_config") if isinstance(raw_cfg.get("text_config"), dict) else raw_cfg
        h = cfg.get("hidden_size") or cfg.get("n_embd") or cfg.get("d_model")
        layers = cfg.get("num_hidden_layers") or cfg.get("n_layer")
        if not isinstance(h, int) or not isinstance(layers, int) or h <= 0 or layers <= 0:
            return (0.20, 0.75, "unknown_scale_heuristic")
        n_experts = (
            cfg.get("num_experts")
            or cfg.get("num_local_experts")
            or cfg.get("n_routed_experts")
            or 1
        )
        if not isinstance(n_experts, int) or n_experts < 1:
            n_experts = 1
        inter = cfg.get("intermediate_size") or cfg.get("moe_intermediate_size") or (4 * h)
        if not isinstance(inter, int) or inter <= 0:
            inter = 4 * h
        # Rough total-parameter proxy (attention ~4*h^2 + MLP ~3*h*inter*experts per layer)
        approx_params = layers * (4 * h * h + 3 * h * inter * n_experts)
        if approx_params <= 2_500_000_000 and h <= 1536 and layers <= 32 and n_experts == 1:
            return (0.35, 1.00, "sub_2b")
        if approx_params <= 15_000_000_000 and h <= 5120 and layers <= 48:
            return (0.15, 0.45, "mid_2b_14b_heuristic")
        return (0.08, 0.25, "large_14b_plus_heuristic")
    except Exception:
        return (0.20, 0.75, "unknown_scale_heuristic")


def _bootstrap_mean_ci(
    kl_arr: np.ndarray,
    *,
    prompt_lengths: Sequence[int] | None,
    n_boot: int,
    seed: int,
) -> tuple[list[float] | None, dict[str, Any]]:
    """Compute 95% bootstrap CI using prompt clusters when prompt boundaries are provided."""
    n = int(kl_arr.size)
    rng = np.random.default_rng(seed)

    if prompt_lengths is not None:
        lens = np.asarray(list(prompt_lengths), dtype=np.int64)
        if int(lens.sum()) != n:
            raise ValueError(f"sum(prompt_lengths)={int(lens.sum())} != positions={n}")
        m = int(lens.size)
        if m < 2:
            return None, {
                "sampling_unit": "prompt_cluster",
                "clusters": m,
                "replicates": 0,
                "seed": seed,
                "skipped_reason": "insufficient_clusters",
            }
        # Precompute per-prompt KL sum and token count for fast vectorized ratio bootstrap
        sums = np.empty(m, dtype=np.float64)
        pos = 0
        for i, L in enumerate(lens):
            sums[i] = float(np.sum(kl_arr[pos : pos + L]))
            pos += int(L)
        idx = rng.integers(0, m, size=(n_boot, m))
        boot_means = sums[idx].sum(axis=1) / lens[idx].sum(axis=1)
        ci = [float(np.percentile(boot_means, 2.5)), float(np.percentile(boot_means, 97.5))]
        return ci, {
            "sampling_unit": "prompt_cluster",
            "clusters": m,
            "replicates": n_boot,
            "seed": seed,
        }

    if n < 2:
        return None, {
            "sampling_unit": "position",
            "clusters": n,
            "replicates": 0,
            "seed": seed,
            "skipped_reason": "insufficient_clusters",
        }
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = kl_arr[idx].mean(axis=1)
    ci = [float(np.percentile(boot_means, 2.5)), float(np.percentile(boot_means, 97.5))]
    return ci, {
        "sampling_unit": "position",
        "clusters": n,
        "replicates": n_boot,
        "seed": seed,
    }


def summarize_kl_vectors(
    ref_matrix: Sequence[np.ndarray],
    cand_matrix: Sequence[np.ndarray],
    *,
    prompt_lengths: Sequence[int] | None = None,
    warn_mean_kl: float = 0.35,
    max_mean_kl: float = 1.00,
    max_p95_kl: float = 3.50,
    min_top1_agreement: float = 0.60,
    scale_tier: str = "custom",
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Summarize exact token-level forward KL divergence and top-1/top-5 agreement.

    Never emits IEEE Infinity or NaN into the returned dictionary so the JSON output stays
    strictly RFC 8259 compliant (`allow_nan=False`).
    """
    if len(ref_matrix) != len(cand_matrix) or len(ref_matrix) == 0:
        raise ValueError("ref_matrix and cand_matrix must be non-empty and equal length")
    warn_mean_kl = _validate_finite_float("warn_mean_kl", warn_mean_kl, min_val=0.0)
    max_mean_kl = _validate_finite_float("max_mean_kl", max_mean_kl, min_val=0.0)
    max_p95_kl = _validate_finite_float("max_p95_kl", max_p95_kl, min_val=0.0)
    min_top1_agreement = _validate_finite_float("min_top1_agreement", min_top1_agreement, min_val=0.0, max_val=1.0)
    if n_boot < 100:
        raise ValueError(f"n_boot must be >= 100, got {n_boot}")

    finite_kls: list[float] = []
    all_kls_finite = True
    top1_hits = 0
    top5_overlaps: list[float] = []
    nonfinite_ref_positions = 0
    nonfinite_cand_positions = 0
    nonfinite_positions = 0

    for r_vec, c_vec in zip(ref_matrix, cand_matrix):
        r = np.asarray(r_vec, dtype=np.float64)
        c = np.asarray(c_vec, dtype=np.float64)
        r_ok = bool(np.all(np.isfinite(r)))
        c_ok = bool(np.all(np.isfinite(c)))
        if not (r_ok and c_ok):
            all_kls_finite = False
            nonfinite_positions += 1
            if not r_ok:
                nonfinite_ref_positions += 1
            if not c_ok:
                nonfinite_cand_positions += 1
            top5_overlaps.append(0.0)
            continue
        finite_kls.append(forward_kl_from_logits(r, c))
        if int(np.argmax(r)) == int(np.argmax(c)):
            top1_hits += 1
        k5 = min(5, r.size)
        # Deterministic tie handling: sort indices by (-logit, token_id)
        r_top5 = set(np.argsort(-r, kind="mergesort")[:k5].tolist())
        c_top5 = set(np.argsort(-c, kind="mergesort")[:k5].tolist())
        top5_overlaps.append(len(r_top5 & c_top5) / k5)

    n = len(ref_matrix)
    top1_rate = top1_hits / n
    top5_mean = float(np.mean(top5_overlaps))

    mean_kl: float | None
    ci_95: list[float] | None
    median_kl: float | None
    p95_kl: float | None
    max_kl: float | None
    boot_meta: dict[str, Any]

    if all_kls_finite:
        kl_arr = np.asarray(finite_kls, dtype=np.float64)
        mean_kl = float(np.mean(kl_arr))
        median_kl = float(np.median(kl_arr))
        p95_kl = float(np.percentile(kl_arr, 95))
        max_kl = float(np.max(kl_arr))
        ci_95, boot_meta = _bootstrap_mean_ci(
            kl_arr, prompt_lengths=prompt_lengths, n_boot=n_boot, seed=seed
        )
    else:
        mean_kl = None
        ci_95 = None
        max_kl = None
        if finite_kls:
            f_arr = np.asarray(finite_kls, dtype=np.float64)
            median_kl = float(np.median(f_arr))
            p95_kl = float(np.percentile(f_arr, 95))
        else:
            median_kl = None
            p95_kl = None
        boot_meta = {
            "sampling_unit": "prompt_cluster" if prompt_lengths is not None else "position",
            "clusters": len(prompt_lengths) if prompt_lengths is not None else n,
            "replicates": 0,
            "seed": seed,
            "skipped_reason": "nonfinite_logits",
        }

    reasons: list[str] = []
    status = "PASS"
    if nonfinite_positions > 0:
        status = "FAIL"
        reasons.append(
            f"{nonfinite_positions}/{n} positions had nonfinite logits "
            f"(ref_nonfinite={nonfinite_ref_positions}, cand_nonfinite={nonfinite_cand_positions})"
        )
    else:
        assert mean_kl is not None and p95_kl is not None
        ci_note = f"95% CI [{ci_95[0]:.4f}, {ci_95[1]:.4f}]" if ci_95 is not None else "CI unavailable: <2 clusters"
        if mean_kl > max_mean_kl:
            status = "FAIL"
            reasons.append(
                f"mean token-level forward KL {mean_kl:.4f} nats "
                f"({ci_note}, tier={scale_tier}) > fail limit {max_mean_kl}"
            )
        elif mean_kl > warn_mean_kl:
            status = "WARN"
            reasons.append(
                f"mean token-level forward KL {mean_kl:.4f} nats "
                f"({ci_note}, tier={scale_tier}) > warn threshold {warn_mean_kl}"
            )
        elif p95_kl > max_p95_kl:
            status = "WARN"
            reasons.append(f"p95 token-level forward KL {p95_kl:.4f} nats > warn threshold {max_p95_kl}")
        if top1_rate < min_top1_agreement and status == "PASS":
            status = "WARN"
            reasons.append(f"top-1 token agreement {top1_hits}/{n} ({top1_rate:.1%}) < {min_top1_agreement:.0%}")

    return {
        "gate": "kl",
        "metric": "mean_token_forward_kl_on_greedy_ref_continuations",
        "status": status,
        "scale_tier": scale_tier,
        "threshold_calibration": "heuristic_calibrated_on_0.6b_only",
        "thresholds": {
            "warn_mean_kl": warn_mean_kl,
            "fail_mean_kl": max_mean_kl,
            "max_p95_kl": max_p95_kl,
            "min_top1_agreement": min_top1_agreement,
        },
        "bootstrap": boot_meta,
        "reasons": reasons,
        "summary": {
            "positions": n,
            "finite_positions": len(finite_kls),
            "nonfinite_positions": nonfinite_positions,
            "nonfinite_ref_positions": nonfinite_ref_positions,
            "nonfinite_cand_positions": nonfinite_cand_positions,
            "mean_forward_kl_nats": mean_kl,
            "mean_kl_ci95": ci_95,
            "median_forward_kl_nats": median_kl,
            "p95_forward_kl_nats": p95_kl,
            "max_forward_kl_nats": max_kl,
            "top1_agreement_count": top1_hits,
            "top1_agreement_rate": top1_rate,
            "top5_overlap_mean": top5_mean,
        },
    }


def _collect_logits_from_loaded_model(
    model: Any,
    prompt_cont_pairs: Sequence[tuple[list[int], list[int]]],
) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray], list[int], list[int]]:
    """Score loaded model on teacher-forced greedy reference continuations.

    Returns (all_vecs, opening_vecs, subsequent_vecs, all_prompt_lengths, subsequent_prompt_lengths).
    """
    import mlx.core as mx

    all_vecs: list[np.ndarray] = []
    opening_vecs: list[np.ndarray] = []
    sub_vecs: list[np.ndarray] = []
    all_lens: list[int] = []
    sub_lens: list[int] = []

    for prompt_ids, cont_ids in prompt_cont_pairs:
        seq = prompt_ids + (cont_ids[:-1] if len(cont_ids) > 1 else [])
        start_pos = len(prompt_ids) - 1
        n_targets = max(1, len(cont_ids))
        x = mx.array([seq], dtype=mx.int32)
        logits = model(x)[0, start_pos : start_pos + n_targets, :].astype(mx.float32)
        mx.eval(logits)
        arr = np.asarray(logits).copy()
        opening_vecs.append(arr[0])
        all_lens.append(arr.shape[0])
        for row_i in range(arr.shape[0]):
            all_vecs.append(arr[row_i])
        if arr.shape[0] > 1:
            sub_lens.append(arr.shape[0] - 1)
            for row_i in range(1, arr.shape[0]):
                sub_vecs.append(arr[row_i])
    return all_vecs, opening_vecs, sub_vecs, all_lens, sub_lens


def audit_kl_mlx(
    ref_model_dir: str | Path,
    cand_model_dir: str | Path,
    *,
    probes: Sequence[ChatProbe] = DEFAULT_CHAT_PROBES,
    continuation_tokens: int = 16,
    enable_thinking: bool = False,
    warn_mean_kl: float | None = None,
    max_mean_kl: float | None = None,
    max_p95_kl: float = 3.50,
    min_top1_agreement: float = 0.60,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute token-level forward D_KL(P_ref || Q_cand) on greedy reference continuations."""
    if not probes:
        raise ValueError("probes must be non-empty")
    if continuation_tokens < 1:
        raise ValueError(f"continuation_tokens must be >= 1, got {continuation_tokens}")

    from mlx_lm import load as mlx_load, stream_generate
    from mlx_lm.sample_utils import greedy_sampler

    auto_warn, auto_fail, tier = scale_aware_kl_thresholds(ref_model_dir)
    w_lim = auto_warn if warn_mean_kl is None else _validate_finite_float("warn_mean_kl", warn_mean_kl, min_val=0.0)
    f_lim = auto_fail if max_mean_kl is None else _validate_finite_float("max_mean_kl", max_mean_kl, min_val=0.0)
    if warn_mean_kl is None and max_mean_kl is not None and w_lim > f_lim:
        w_lim = f_lim

    # Load reference once: generate greedy continuations + collect reference logits
    ref_model, ref_tok = mlx_load(str(Path(ref_model_dir)))
    pairs: list[tuple[list[int], list[int]]] = []
    for p in probes:
        prompt_ids = _apply_chat_template_safe(ref_tok, p.prompt, enable_thinking=enable_thinking)
        if continuation_tokens == 1:
            pairs.append((prompt_ids, []))
        else:
            chunks = list(
                stream_generate(ref_model, ref_tok, prompt_ids, max_tokens=continuation_tokens, sampler=greedy_sampler)
            )
            cont_ids = [int(c.token) for c in chunks]
            pairs.append((prompt_ids, cont_ids))
    ref_all, ref_open, ref_sub, all_lens, sub_lens = _collect_logits_from_loaded_model(ref_model, pairs)
    del ref_model

    # Load candidate + verify full vocab & exact evaluated prompt-suite rendering compatibility
    cand_model, cand_tok = mlx_load(str(Path(cand_model_dir)))
    tok_compat = verify_tokenizer_compatibility(
        ref_tok,
        cand_tok,
        sample_prompts=[p.prompt for p in probes[:2]] + ["A", "B", "C", "D"],
        chat_prompts=[p.prompt for p in probes],
        enable_thinking=enable_thinking,
        expected_ref_chat_ids=[prompt_ids for prompt_ids, _ in pairs],
    )
    cand_all, cand_open, cand_sub, _, _ = _collect_logits_from_loaded_model(cand_model, pairs)
    del cand_model

    res = summarize_kl_vectors(
        ref_all,
        cand_all,
        prompt_lengths=all_lens,
        warn_mean_kl=w_lim,
        max_mean_kl=f_lim,
        max_p95_kl=max_p95_kl,
        min_top1_agreement=min_top1_agreement,
        scale_tier=tier,
        n_boot=n_boot,
        seed=seed,
    )
    open_res = summarize_kl_vectors(
        ref_open,
        cand_open,
        prompt_lengths=[1] * len(ref_open),
        warn_mean_kl=w_lim,
        max_mean_kl=f_lim,
        scale_tier=tier,
        n_boot=n_boot,
        seed=seed,
    )
    sub_summary = None
    if ref_sub:
        sub_res = summarize_kl_vectors(
            ref_sub,
            cand_sub,
            prompt_lengths=sub_lens,
            warn_mean_kl=w_lim,
            max_mean_kl=f_lim,
            scale_tier=tier,
            n_boot=n_boot,
            seed=seed,
        )
        sub_summary = sub_res["summary"]

    res["opening_token_summary"] = open_res["summary"]
    res["subsequent_tokens_summary"] = sub_summary
    res["prompts"] = len(probes)
    res["prompt_suite_sha256"] = prompt_suite_sha256(probes)
    res["continuation_tokens_cap"] = continuation_tokens
    res["tokenizer_compatibility"] = tok_compat
    res["ref_source"] = str(ref_model_dir)
    res["cand_source"] = str(cand_model_dir)
    res["mode"] = "mlx_live_multitoken"
    return res
