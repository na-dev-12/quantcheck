"""Tests for Gate 2 (order): Wilson CIs, prompt validity precondition, tie bounds, and BF16-relative deltas."""

from __future__ import annotations

from quantcheck.order import summarize_paired_records


def test_planted_a_twice_collapse_fails() -> None:
    records = []
    keys = [("A", "D"), ("B", "C"), ("C", "B"), ("D", "A")] * 4
    for i, (fk, rk) in enumerate(keys):
        records.append(
            {
                "id": f"q{i}",
                "forward": {"key": fk, "logits": [22.0, 15.0, 14.0, 13.0]},
                "reversed": {"key": rk, "logits": [21.5, 15.0, 14.0, 13.0]},
            }
        )
    res = summarize_paired_records(records, mode="fast")
    assert res["status"] == "FAIL"
    assert res["summary"]["picked_A_twice_4way"] == 16
    assert res["summary"]["picked_A_twice_ci95"][0] > 0.75
    assert res["summary"]["both_correct"] == 0


def test_bf16_relative_mcnemar_catches_regression_and_passes_faithful_quant() -> None:
    # 30 questions: ref gets 25 right, good_cand gets 25 right, bad_cand collapses to 10 right
    ref, good, bad = [], [], []
    for i in range(30):
        ok_f = [9.0, 1.0, 1.0, 1.0]
        ok_r = [1.0, 1.0, 1.0, 9.0]
        wrong = [1.0, 9.0, 1.0, 1.0]
        r_ok = i < 25
        ref.append({"id": f"q{i}", "forward": {"key": "A", "logits": ok_f if r_ok else wrong}, "reversed": {"key": "D", "logits": ok_r if r_ok else wrong}})
        good.append({"id": f"q{i}", "forward": {"key": "A", "logits": ok_f if r_ok else wrong}, "reversed": {"key": "D", "logits": ok_r if r_ok else wrong}})
        b_ok = i < 10
        bad.append({"id": f"q{i}", "forward": {"key": "A", "logits": ok_f if b_ok else wrong}, "reversed": {"key": "D", "logits": ok_r if b_ok else wrong}})

    res_good = summarize_paired_records(good, ref_records=ref)
    assert res_good["status"] == "PASS"
    assert res_good["vs_reference"]["mcnemar_both_p"] == 1.0

    res_bad = summarize_paired_records(bad, ref_records=ref)
    assert res_bad["status"] == "FAIL"
    assert res_bad["vs_reference"]["paired_losses"] == 15
    assert res_bad["vs_reference"]["mcnemar_both_p"] < 0.001


def test_prompt_validity_flags_unconstrained_tail_noise() -> None:
    # Default floor is 50% median letter mass, so even BF16's 17.97% unprefixed mass flags WARN
    records = [
        {
            "id": "m1",
            "forward": {"key": "B", "logits": [1.0, 5.0, 2.0, 3.0], "letter_prob_mass": 0.1797, "unrestricted_top": "The"},
            "reversed": {"key": "C", "logits": [1.0, 2.0, 5.0, 3.0], "letter_prob_mass": 0.1797, "unrestricted_top": "The"},
        }
    ]
    res = summarize_paired_records(records)
    assert res["prompt_validity"] == "UNCONSTRAINED_TAIL_NOISE"
    assert res["status"] == "WARN"


def test_tie_dependent_fake_repair_exposed() -> None:
    records = [
        {"id": "t1", "forward": {"key": "A", "logits": [10.0, 10.0, 5.0, 5.0]}, "reversed": {"key": "D", "logits": [5.0, 5.0, 10.0, 10.0]}},
        {"id": "t2", "forward": {"key": "A", "logits": [10.0, 10.0, 5.0, 5.0]}, "reversed": {"key": "A", "logits": [10.0, 10.0, 5.0, 5.0]}},
    ]
    res = summarize_paired_records(records, max_first_slot_twice_rate=0.9, min_both_correct_rate=0.1, max_tie_rate=0.15)
    assert res["status"] == "WARN"
    assert res["summary"]["both_correct"] == 1
    assert res["summary"]["both_correct_last_tie"] == 0
    assert res["summary"]["both_correct_strict_unique"] == 0
    assert res["summary"]["tie_spread"] == 1
