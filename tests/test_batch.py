"""Tests for Runtime Determinism Diagnostic (batch): margin-filtered flips & non-blocking advisories."""

from __future__ import annotations

import pytest

from quantcheck.batch import run_kernel_microprobes_mlx, summarize_batch_drift


def test_identical_batch_and_single_passes() -> None:
    vecs = [[10.0, 8.0, 7.0, 6.0], [5.0, 11.0, 4.0, 3.0]]
    res = summarize_batch_drift(vecs, vecs)
    assert res["status"] == "PASS"
    assert res["summary"]["total_winner_flips"] == 0
    assert res["summary"]["strict_margin_flips"] == 0


def test_tie_assisted_flip_is_nonblocking_advisory() -> None:
    # Even 1/16 tie-assisted flip must NEVER block checkpoint upload (ADVISORY, strict_margin=0)
    single = [[10.0, 10.0, 5.0, 4.0]] + [[10.0, 5.0, 4.0, 3.0]] * 15
    batched = [[9.9375, 10.0, 5.0, 4.0]] + [[10.0, 5.0, 4.0, 3.0]] * 15
    res = summarize_batch_drift(single, batched, margin_eps=0.25)
    assert res["status"] == "ADVISORY"
    assert res["summary"]["total_winner_flips"] == 1
    assert res["summary"]["tie_assisted_flips"] == 1
    assert res["summary"]["strict_margin_flips"] == 0
    assert res["summary"]["near_tie_flips"] == 1


def test_high_margin_strict_flips_classified_and_can_fail_when_opted_in() -> None:
    single = [[10.0, 8.0, 5.0, 4.0]] * 20
    batched = [[7.0, 11.0, 5.0, 4.0]] * 20
    res_adv = summarize_batch_drift(single, batched, margin_eps=0.25, fail_on_runtime_drift=False)
    assert res_adv["status"] == "ADVISORY"
    assert res_adv["summary"]["strict_margin_flips"] == 20

    res_fail = summarize_batch_drift(single, batched, margin_eps=0.25, fail_on_runtime_drift=True)
    assert res_fail["status"] == "FAIL"


def test_mlx_kernel_microprobes_run() -> None:
    mlx = pytest.importorskip("mlx.core")
    assert mlx is not None
    out = run_kernel_microprobes_mlx()
    assert set(out["cancellation_512_witness"].keys()) == {"rows_1", "rows_7", "rows_8"}
    assert "rows_8_vs_7" in out["rowcount_projection_drift"]
