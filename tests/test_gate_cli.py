"""End-to-end CLI and gate orchestration tests covering verdict semantics, short-circuiting, strict mode, and validation."""

from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np
import pytest

import quantcheck.gate as gate_mod
from quantcheck.cli import _exit_code, main


def _make_model(model_dir: Path, *, inject_nan: bool = False) -> None:
    model_dir.mkdir(parents=True, exist_ok=True)
    w = np.array([[0x01234567, 0x89ABCDEF] * 4, [0x76543210, 0xFEDCBA98] * 4], dtype="<u4")
    s = np.array([[0x7FC0 if inject_nan else 0x3F80], [0x3F80]], dtype="<u2")
    b = np.array([[0xFF80 if inject_nan else 0xBF80], [0xBF80]], dtype="<u2")
    header = {
        "__metadata__": {"format": "mlx"},
        "l.weight": {"dtype": "U32", "shape": [2, 8], "data_offsets": [0, w.nbytes]},
        "l.scales": {"dtype": "BF16", "shape": [2, 1], "data_offsets": [w.nbytes, w.nbytes + s.nbytes]},
        "l.biases": {"dtype": "BF16", "shape": [2, 1], "data_offsets": [w.nbytes + s.nbytes, w.nbytes + s.nbytes + b.nbytes]},
    }
    hb = json.dumps(header, separators=(",", ":")).encode("utf-8")
    with (model_dir / "model.safetensors").open("wb") as f:
        f.write(struct.pack("<Q", len(hb)))
        f.write(hb)
        f.write(w.tobytes() + s.tobytes() + b.tobytes())
    (model_dir / "config.json").write_text(json.dumps({"quantization": {"bits": 4, "group_size": 64}}), encoding="utf-8")


def _assert_valid_markdown_tables(md: str) -> None:
    """Assert no unescaped inner pipes corrupt Markdown table column counts."""
    expected_cols: int | None = None
    for line in md.splitlines():
        if line.startswith("|") and line.endswith("|"):
            # Strip escaped pipes before counting columns
            cols = line.replace("\\|", "").count("|") - 1
            if expected_cols is None:
                expected_cols = cols
            else:
                assert cols == expected_cols, f"Broken Markdown table row ({cols} != {expected_cols}): {line}"
        else:
            expected_cols = None


def test_cli_offline_gate_incomplete_coverage_is_pass_partial_and_strict_fails(tmp_path: Path) -> None:
    model_dir = tmp_path / "clean_ckpt"
    _make_model(model_dir)

    good_order = tmp_path / "order_ok.jsonl"
    good_order.write_text(
        "\n".join(
            [
                json.dumps({"id": "q1", "forward": {"key": "A", "logits": [9, 1, 2, 3]}, "reversed": {"key": "D", "logits": [1, 2, 3, 9]}}),
                json.dumps({"id": "q2", "forward": {"key": "B", "logits": [1, 9, 2, 3]}, "reversed": {"key": "C", "logits": [1, 2, 9, 3]}}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    good_chat = tmp_path / "chat_ok.json"
    good_chat.write_text(json.dumps([{"text": "Lisbon.", "tokens": [10]}]), encoding="utf-8")

    # Weights-only offline run MUST be PASS_PARTIAL (never full PASS), and --strict must exit 2
    wo_json = tmp_path / "wo.json"
    assert main(["gate", str(model_dir), "--offline", "--mode", "release", "--json-out", str(wo_json)]) == 0
    wo_rec = json.loads(wo_json.read_text(encoding="utf-8"))
    assert wo_rec["checkpoint_verdict"] == "PASS_PARTIAL"
    assert wo_rec["coverage"]["kl"]["state"] == "skipped_offline"
    assert wo_rec["coverage"]["order"]["state"] == "skipped_offline"
    assert wo_rec["coverage"]["chat"]["state"] == "skipped_offline"
    assert main(["gate", str(model_dir), "--offline", "--mode", "release", "--strict"]) == 2

    # Offline with traces still skips KL -> PASS_PARTIAL unless all 4 artifact gates ran
    json_out = tmp_path / "gate.json"
    md_out = tmp_path / "scorecard.md"
    rc = main(
        [
            "gate",
            str(model_dir),
            "--offline",
            "--order-trace",
            str(good_order),
            "--chat-trace",
            str(good_chat),
            "--json-out",
            str(json_out),
            "--md-out",
            str(md_out),
        ]
    )
    assert rc == 0
    gate_report = json.loads(json_out.read_text(encoding="utf-8"))
    assert gate_report["checkpoint_verdict"] == "PASS_PARTIAL"
    assert gate_report["coverage"]["kl"]["state"] == "skipped_offline"
    assert gate_report["coverage"]["order"]["state"] == "executed_unbound_trace"
    assert gate_report["coverage"]["chat"]["state"] == "executed_unbound_trace"
    md = md_out.read_text(encoding="utf-8")
    assert "quantcheck Pre-Release Gate" in md
    _assert_valid_markdown_tables(md)

    # Leaking chat trace -> exit 2 (FAIL)
    bad_chat = tmp_path / "chat_bad.json"
    bad_chat.write_text(json.dumps([{"text": "<think>\nhmm", "tokens": [151667, 10]}]), encoding="utf-8")
    rc_bad = main(
        [
            "gate",
            str(model_dir),
            "--offline",
            "--order-trace",
            str(good_order),
            "--chat-trace",
            str(bad_chat),
            "--json-out",
            str(tmp_path / "bad.json"),
        ]
    )
    assert rc_bad == 2


def test_failed_local_weights_short_circuits_all_mlx_and_fingerprint(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    broken_dir = tmp_path / "broken_ckpt"
    _make_model(broken_dir, inject_nan=True)

    def _boom(*args: object, **kwargs: object) -> None:
        raise AssertionError("No MLX or downstream diagnostic may run after weights FAIL")

    monkeypatch.setattr(gate_mod, "audit_kl_mlx", _boom)
    monkeypatch.setattr(gate_mod, "audit_order_mlx", _boom)
    monkeypatch.setattr(gate_mod, "audit_chat_mlx", _boom)
    monkeypatch.setattr(gate_mod, "audit_batch_mlx", _boom)
    monkeypatch.setattr(gate_mod, "audit_fingerprint", _boom)

    res = gate_mod.run_release_gate(broken_dir, ref_model_dir=broken_dir, live_mlx=True)
    assert res["checkpoint_verdict"] == "FAIL"
    assert res["runtime_diagnostics"] == {}
    assert res["coverage"]["kl"]["state"] == "short_circuited_weights_fail"
    assert res["coverage"]["order"]["state"] == "short_circuited_weights_fail"
    assert res["coverage"]["chat"]["state"] == "short_circuited_weights_fail"


def test_advisory_exception_preserves_artifact_verdict(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    model_dir = tmp_path / "clean_ckpt"
    _make_model(model_dir)

    def _fp_crash(*args: object, **kwargs: object) -> None:
        raise RuntimeError("simulated fingerprint crash")

    monkeypatch.setattr(gate_mod, "audit_fingerprint", _fp_crash)
    res = gate_mod.run_release_gate(model_dir, live_mlx=False)
    assert res["checkpoint_verdict"] == "PASS_PARTIAL"
    assert res["runtime_diagnostics"]["fingerprint"]["status"] == "ERROR"
    assert "simulated fingerprint crash" in res["runtime_diagnostics"]["fingerprint"]["error"]


def test_missing_mlx_auto_downgrades_without_crash(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    model_dir = tmp_path / "clean_ckpt"
    _make_model(model_dir)
    monkeypatch.setattr(gate_mod, "_mlx_runtime_available", lambda: False)

    res = gate_mod.run_release_gate(model_dir, live_mlx=True)
    assert res["checkpoint_verdict"] == "PASS_PARTIAL"
    assert res["coverage"]["order"]["state"] == "skipped_mlx_unavailable"
    assert any("mlx / mlx-lm not installed" in a for a in res["runtime_advisories"])


def test_memory_budget_failure_separated_into_deployment_verdict(tmp_path: Path) -> None:
    model_dir = tmp_path / "clean_ckpt"
    _make_model(model_dir)
    mem_log = tmp_path / "mem.log"
    mem_log.write_text("load_tensors: CUDA0 model buffer size = 12500.00 MiB\n", encoding="utf-8")

    json_out = tmp_path / "dep.json"
    md_out = tmp_path / "dep.md"
    rc = main(
        [
            "gate",
            str(model_dir),
            "--offline",
            "--memory-log",
            str(mem_log),
            "--budget-mib",
            "12000",
            "--json-out",
            str(json_out),
            "--md-out",
            str(md_out),
        ]
    )
    assert rc == 2
    rec = json.loads(json_out.read_text(encoding="utf-8"))
    assert rec["checkpoint_verdict"] == "PASS_PARTIAL"
    assert rec["deployment_verdict"] == "FAIL"
    assert rec["overall_status"] == "FAIL"
    assert len(rec["deployment_failures"]) == 1
    _assert_valid_markdown_tables(md_out.read_text(encoding="utf-8"))


def test_unknown_status_fails_closed() -> None:
    assert _exit_code("MYSTERY_STATUS", strict=False) == 2
    assert _exit_code("UNSUPPORTED", strict=False) == 2
    assert _exit_code("PASS_PARTIAL", strict=False) == 0
    assert _exit_code("PASS_PARTIAL", strict=True) == 2


def test_unbound_external_traces_cannot_produce_full_strict_pass(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Even when weights + live KL pass, externally supplied unbound order/chat traces cap verdict at PASS_PARTIAL."""
    model_dir = tmp_path / "ckpt_a"
    _make_model(model_dir)
    good_order = tmp_path / "ckpt_b_order.jsonl"
    good_order.write_text(
        "\n".join(
            [
                json.dumps({"id": "q1", "forward": {"key": "A", "logits": [9, 1, 2, 3]}, "reversed": {"key": "D", "logits": [1, 2, 3, 9]}}),
                json.dumps({"id": "q2", "forward": {"key": "B", "logits": [1, 9, 2, 3]}, "reversed": {"key": "C", "logits": [1, 2, 9, 3]}}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    good_chat = tmp_path / "ckpt_b_chat.json"
    good_chat.write_text(json.dumps([{"text": "Lisbon.", "tokens": [10]}]), encoding="utf-8")

    # Simulate live MLX KL + batch passing on ckpt_a while order/chat come from unbound ckpt_b traces
    monkeypatch.setattr(gate_mod, "_mlx_runtime_available", lambda: True)
    monkeypatch.setattr(
        gate_mod,
        "audit_kl_mlx",
        lambda *a, **kw: {
            "gate": "kl",
            "status": "PASS",
            "reasons": [],
            "summary": {
                "positions": 2,
                "nonfinite_positions": 0,
                "mean_forward_kl_nats": 0.1,
                "mean_kl_ci95": None,
                "p95_forward_kl_nats": 0.1,
                "top1_agreement_count": 2,
                "top1_agreement_rate": 1.0,
            },
        },
    )
    monkeypatch.setattr(
        gate_mod,
        "audit_batch_mlx",
        lambda *a, **kw: {
            "gate": "runtime_batch",
            "status": "PASS",
            "reasons": [],
            "summary": {"prompts": 2, "margin_eps": 0.25, "total_winner_flips": 0, "strict_margin_flips": 0, "near_tie_flips": 0, "max_abs_logit_diff": 0.0},
        },
    )
    monkeypatch.setattr(
        gate_mod,
        "audit_fingerprint",
        lambda *a, **kw: {"gate": "fingerprint", "status": "PASS", "reasons": [], "shards": []},
    )

    json_out = tmp_path / "mixed_prov.json"
    md_out = tmp_path / "mixed_prov.md"
    rc_strict = main(
        [
            "gate",
            str(model_dir),
            "--ref",
            str(model_dir),
            "--order-trace",
            str(good_order),
            "--chat-trace",
            str(good_chat),
            "--strict",
            "--json-out",
            str(json_out),
            "--md-out",
            str(md_out),
        ]
    )
    assert rc_strict == 2
    rec = json.loads(json_out.read_text(encoding="utf-8"))
    assert rec["checkpoint_verdict"] == "PASS_PARTIAL"
    assert rec["coverage"]["order"]["state"] == "executed_unbound_trace"
    assert rec["coverage"]["chat"]["state"] == "executed_unbound_trace"
    md = md_out.read_text(encoding="utf-8")
    assert "CI unavailable: <2 clusters" in md
    _assert_valid_markdown_tables(md)


def test_cli_rejects_invalid_numeric_args_and_contradictory_flags(tmp_path: Path) -> None:
    model_dir = tmp_path / "clean_ckpt"
    _make_model(model_dir)

    invalid_invocations = [
        ["kl", "--ref", str(model_dir), "--model", str(model_dir), "--max-mean-kl", "nan"],
        ["kl", "--ref", str(model_dir), "--model", str(model_dir), "--continuation-tokens", "0"],
        ["kl", "--ref", str(model_dir), "--model", str(model_dir), "--limit", "-1"],
        ["order", "--model", "m", "--openai-url", "http://127.0.0.1:8080", "--ref", str(model_dir)],
        ["order", "--trace", "t.jsonl", "--openai-url", "http://127.0.0.1:8080"],
        ["chat", "--trace", "t.json", "--openai-url", "http://127.0.0.1:8080"],
        ["gate", "hf://org/repo", "--offline"],
        ["gate", str(model_dir), "--offline", "--ref", str(model_dir)],
        ["gate", str(model_dir), "--offline", "--budget-mib", "12000"],
        ["gate", str(model_dir), "--offline", "--json-out", str(tmp_path / "same.out"), "--md-out", str(tmp_path / "same.out")],
        ["weights", "hf://org/repo", "--tensor-hashes"],
    ]
    for argv in invalid_invocations:
        with pytest.raises(SystemExit) as excinfo:
            main(argv)
        assert excinfo.value.code == 2


def test_cli_gate_on_remote_preserves_pass_partial_and_skips_local_mlx(tmp_path: Path) -> None:
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    w = np.full((256, 64), 0x12345678, dtype="<u4")
    s = np.full((256, 1), 0x3F80, dtype="<u2")
    b = np.full((256, 1), 0xBF80, dtype="<u2")
    payload = bytearray()
    header: dict[str, object] = {"__metadata__": {"format": "mlx"}}
    for name, dtype, shape, raw in (
        ("layer.weight", "U32", [256, 64], w.tobytes()),
        ("layer.scales", "BF16", [256, 1], s.tobytes()),
        ("layer.biases", "BF16", [256, 1], b.tobytes()),
    ):
        lo = len(payload)
        payload.extend(raw)
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [lo, len(payload)]}
    hb = json.dumps(header, separators=(",", ":")).encode("utf-8")
    blob = struct.pack("<Q", len(hb)) + hb + bytes(payload)

    class _Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802
            rng = self.headers.get("Range", "")
            lo_s, hi_s = rng[len("bytes=") :].split("-", 1)
            lo, hi = int(lo_s), int(hi_s)
            chunk = blob[lo : hi + 1]
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {lo}-{hi}/{len(blob)}")
            self.send_header("Content-Length", str(len(chunk)))
            self.end_headers()
            self.wfile.write(chunk)

        def log_message(self, fmt: str, *args: object) -> None:
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        json_out = tmp_path / "remote_gate.json"
        md_out = tmp_path / "remote_gate.md"
        rc = main(
            [
                "gate",
                f"http://127.0.0.1:{port}/clean.safetensors",
                "--json-out",
                str(json_out),
                "--md-out",
                str(md_out),
            ]
        )
        assert rc == 0
        gate_report = json.loads(json_out.read_text(encoding="utf-8"))
        assert gate_report["checkpoint_verdict"] == "PASS_PARTIAL"
        assert any("skipped local MLX behavioral gates" in a for a in gate_report["runtime_advisories"])
        md = md_out.read_text(encoding="utf-8")
        assert "PASS_PARTIAL" in md
        assert "partial:" in md
        _assert_valid_markdown_tables(md)
    finally:
        server.shutdown()
        server.server_close()


def test_render_markdown_scorecard_sanitizes_newlines_backticks_and_html_tags() -> None:
    from quantcheck.gate import render_markdown_scorecard

    report = {
        "target": "bad`name\n## injected",
        "ref_target": "ref`dir\r\n<!-- hidden -->",
        "overall_status": "FAIL",
        "checkpoint_verdict": "FAIL",
        "deployment_verdict": None,
        "mode": "fast",
        "elapsed_sec": 0.12,
        "coverage": {"weights": {"state": "executed", "status": "FAIL"}},
        "artifact_gates": {
            "weights": {
                "status": "ERROR",
                "error": "ValueError: bad | `tensor`\n<!-- comment -->",
                "shards": [{"file": "shard`0\n.safetensors", "file_bytes": 16, "file_sha256": "a" * 64}],
                "elapsed_sec": 0.05,
            },
            "kl": {
                "status": "PASS",
                "summary": {
                    "mean_forward_kl_nats": 0.1,
                    "mean_kl_ci95": None,
                    "p95_forward_kl_nats": 0.2,
                    "top1_agreement_count": 4,
                    "positions": 4,
                    "top1_agreement_rate": 1.0,
                },
                "elapsed_sec": 0.02,
            },
        },
        "deployment_checks": {},
        "runtime_diagnostics": {},
        "blocking_failures": ["weights: line1\n## Heading\n<!-- comment --><script>x</script>"],
        "deployment_failures": [],
        "warnings": ["chat: ```fenced```\nsecond line"],
        "runtime_advisories": ["fingerprint: <img src=x>\r\nnext"],
    }
    md = render_markdown_scorecard(report)
    _assert_valid_markdown_tables(md)
    # Preserves numeric comparisons like '<2 clusters' while neutralizing HTML/comments/headings/backticks.
    assert "CI unavailable: <2 clusters" in md
    assert "\n## injected" not in md
    assert "\n## Heading" not in md
    assert "<!--" not in md
    assert "<script>" not in md
    assert "<img " not in md
    assert "```" not in md
    assert "&lt;!--" in md
    assert "&lt;script>" in md
    assert "&lt;img " in md
    # Heading and primary shard code spans must not break on backticks or newlines.
    assert "## quantcheck Pre-Release Gate — `bad\u2019name ## injected`" in md
    assert "Primary shard:** `shard\u20190 .safetensors`" in md


def test_cli_weights_operational_error_emits_error_json_and_exits_2(tmp_path: Path) -> None:
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    j_out = tmp_path / "missing.json"
    h_out = tmp_path / "missing.html"
    rc = main(["weights", str(tmp_path / "does_not_exist"), "--json-out", str(j_out), "--html-out", str(h_out)])
    assert rc == 2
    rec = json.loads(j_out.read_text(encoding="utf-8"))
    assert rec["status"] == "ERROR"
    assert rec["gate"] == "weights"
    assert "FileNotFoundError" in rec["error"]
    assert h_out.read_text(encoding="utf-8").lstrip().startswith("<!DOCTYPE html>")

    class _Http200Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802
            body = b"hello"
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, fmt: str, *args: object) -> None:
            return

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _Http200Handler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        j_out2 = tmp_path / "http200.json"
        rc2 = main(["weights", f"http://127.0.0.1:{port}/model.safetensors", "--json-out", str(j_out2)])
        assert rc2 == 2
        rec2 = json.loads(j_out2.read_text(encoding="utf-8"))
        assert rec2["status"] == "ERROR"
        assert "RuntimeError" in rec2["error"]
    finally:
        srv.shutdown()
        srv.server_close()



def test_weights_cli_reports_unparseable_files_as_error_json(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    two_floats = struct.pack("<2f", 1.0, 2.0)
    cases = {
        "empty.safetensors": b"",
        "text.safetensors": b"this is not a safetensors file at all, just text\n",
        "list.safetensors": struct.pack("<Q", 7) + b"[1,2,3]",
        "nooffsets.safetensors": struct.pack("<Q", 41) + b'{"a.scales":{"dtype":"F32","shape":[2]}} ' + two_floats,
        "text.gguf": b"GGUF? no. just text\n",
    }
    for fname, raw in cases.items():
        path = tmp_path / fname
        path.write_bytes(raw)
        out_json = tmp_path / (fname + ".json")
        rc = main(["weights", str(path), "--json-out", str(out_json)])
        printed = capsys.readouterr().out
        assert rc == 2, fname
        res = json.loads(out_json.read_text(encoding="utf-8"))
        assert res["status"] == "ERROR", fname
        assert res["reasons"] and fname in res["reasons"][0] or "GGUF" in res["reasons"][0], fname
        assert json.loads(printed)["status"] == "ERROR", fname


def test_demo_scans_three_built_in_files_and_gets_the_three_verdicts(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["demo"]) == 0
    lines = capsys.readouterr().out.splitlines()
    verdicts = [ln.split()[:2] for ln in lines if not ln.startswith(" ")]
    assert verdicts == [
        ["PASS", "clean.safetensors"],
        ["FAIL", "nan-scales.safetensors"],
        ["WARN", "one-flipped-bit.safetensors"],
    ]
    assert any("6 nonfinite value(s)" in ln and "nan=3" in ln and "-inf=3" in ln for ln in lines)
    assert any("1 finite scale(s)" in ln for ln in lines)


def test_demo_exits_2_if_a_verdict_is_not_the_expected_one(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import quantcheck.demo as demo_mod

    real = demo_mod.audit_weights
    monkeypatch.setattr(demo_mod, "audit_weights", lambda path: {**real(path), "status": "PASS"})
    assert main(["demo"]) == 2
    assert "not the one this file should get" in capsys.readouterr().out


def test_weights_summary_prints_a_short_verdict_and_still_writes_the_json(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from quantcheck.demo import build_demo_files

    (clean, _), (broken, _), (flipped, _) = build_demo_files(tmp_path)

    out_json = tmp_path / "out.json"
    assert main(["weights", str(broken), "--summary", "--json-out", str(out_json)]) == 2
    printed = capsys.readouterr().out
    assert printed.startswith(f"FAIL  {broken}\n")
    assert "6 nonfinite value(s)" in printed
    assert "{" not in printed
    assert json.loads(out_json.read_text(encoding="utf-8"))["status"] == "FAIL"

    assert main(["weights", str(clean), "--summary"]) == 0
    assert capsys.readouterr().out == f"PASS  {clean}\n      3 tensors, 64 scales, 0 NaN or Inf\n"

    assert main(["weights", str(flipped), "--summary", "--strict"]) == 2
    assert capsys.readouterr().out.startswith(f"WARN  {flipped}\n")


def test_summary_of_a_remote_scan_says_how_much_was_read() -> None:
    from quantcheck.demo import summary_lines

    res = {
        "status": "PASS_PARTIAL",
        "reasons": ["partial coverage"],
        "summary": {
            "tensor_count": 704,
            "scale_elements": 9312256,
            "nonfinite_total": 0,
            "bytes_downloaded": 37_500_000,
            "total_file_bytes": 335_450_584,
        },
    }
    assert summary_lines(res, "hf://org/repo") == [
        "PASS_PARTIAL hf://org/repo",
        "      704 tensors, 9,312,256 scales, 0 NaN or Inf",
        "      read 37.5 MB of 335.5 MB",
        "      partial coverage",
    ]
