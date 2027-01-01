"""Tests for `quantcheck sweep` CLI and XSS-hardened self-contained HTML reports."""

from __future__ import annotations

import json
import re
import struct
from pathlib import Path

import numpy as np
import pytest

from quantcheck.cli import main
from quantcheck.html_report import render_html_report


def _write_st(path: Path, tensors: dict[str, tuple[str, list[int], bytes]]) -> None:
    header: dict[str, object] = {"__metadata__": {"format": "mlx"}}
    payload = bytearray()
    for name, (dtype, shape, raw) in tensors.items():
        lo = len(payload)
        payload.extend(raw)
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [lo, len(payload)]}
    hb = json.dumps(header, separators=(",", ":")).encode("utf-8")
    with path.open("wb") as f:
        f.write(struct.pack("<Q", len(hb)))
        f.write(hb)
        f.write(payload)


def _assert_self_contained_html(doc: str) -> None:
    assert doc.lstrip().startswith("<!DOCTYPE html>")
    assert "<style>" in doc
    assert "<script>" in doc
    # Zero external CDN stylesheets, scripts, or @import URLs
    assert not re.search(r"<link[^>]+href\s*=\s*['\"]https?://", doc, flags=re.IGNORECASE)
    assert not re.search(r"<script[^>]+src\s*=\s*['\"]https?://", doc, flags=re.IGNORECASE)
    assert not re.search(r"@import\s+url\(['\"]?https?://", doc, flags=re.IGNORECASE)


def test_sweep_cli_positional_and_targets_file_with_html_md_json(tmp_path: Path) -> None:
    clean_dir = tmp_path / "clean_ckpt"
    clean_dir.mkdir()
    _write_st(
        clean_dir / "model.safetensors",
        {"layer.scales": ("BF16", [2, 1], struct.pack("<2H", 0x3F80, 0x3F80))},
    )

    warn_dir = tmp_path / "warn_ckpt"
    warn_dir.mkdir()
    _write_st(
        warn_dir / "model.safetensors",
        {"layer.scales": ("BF16", [2, 1], struct.pack("<2H", 0x0000, 0x0001))},
    )

    targets_file = tmp_path / "targets.txt"
    targets_file.write_text(f"# comment line\n\n{clean_dir}\n{warn_dir}\n", encoding="utf-8")

    j_out = tmp_path / "sweep.json"
    m_out = tmp_path / "sweep.md"
    h_out = tmp_path / "sweep.html"
    rc = main(
        [
            "sweep",
            "--targets-file",
            str(targets_file),
            "--workers",
            "2",
            "--json-out",
            str(j_out),
            "--md-out",
            str(m_out),
            "--html-out",
            str(h_out),
        ]
    )
    assert rc == 0
    rec = json.loads(j_out.read_text(encoding="utf-8"))
    assert rec["gate"] == "sweep"
    assert rec["overall_status"] == "WARN"
    assert rec["summary"]["total_targets"] == 2
    assert [r["status"] for r in rec["results"]] == ["PASS", "WARN"]
    assert rec["summary"]["total_zero_scales"] == 1
    assert rec["summary"]["total_subnormal_scales"] == 1

    md = m_out.read_text(encoding="utf-8")
    assert "quantcheck Hub Sweep" in md
    assert "clean_ckpt" in md and "warn_ckpt" in md

    html_doc = h_out.read_text(encoding="utf-8")
    _assert_self_contained_html(html_doc)
    assert "clean_ckpt" in html_doc
    assert "warn_ckpt" in html_doc
    assert "qc-sweep-tbody" in html_doc

    # --strict and --fail-on-zero-scales exit 2 on WARN / zero scale
    assert main(["sweep", str(warn_dir), "--strict"]) == 2
    assert main(["sweep", str(warn_dir), "--fail-on-zero-scales"]) == 2

    # Missing target is recorded as ERROR instead of crashing the entire sweep
    err_json = tmp_path / "err_sweep.json"
    rc_err = main(["sweep", str(clean_dir), str(tmp_path / "missing_dir"), "--json-out", str(err_json)])
    assert rc_err == 2
    err_rec = json.loads(err_json.read_text(encoding="utf-8"))
    assert err_rec["overall_status"] == "ERROR"
    assert [r["status"] for r in err_rec["results"]] == ["PASS", "ERROR"]


def test_html_out_on_weights_gate_and_fingerprint_and_path_collision_rejected(tmp_path: Path) -> None:
    d1 = tmp_path / "m1"
    d2 = tmp_path / "m2"
    d1.mkdir()
    d2.mkdir()
    w = np.full((2, 8), 0x01234567, dtype="<u4").tobytes()
    _write_st(
        d1 / "model.safetensors",
        {
            "l.weight": ("U32", [2, 8], w),
            "l.scales": ("BF16", [2, 1], struct.pack("<2H", 0x3F80, 0x0001)),
            "l.biases": ("BF16", [2, 1], struct.pack("<2H", 0xBF80, 0xBF80)),
        },
    )
    _write_st(
        d2 / "model.safetensors",
        {
            "l.weight": ("U32", [2, 8], w),
            "l.scales": ("BF16", [2, 1], struct.pack("<2H", 0x4000, 0x0001)),
            "l.biases": ("BF16", [2, 1], struct.pack("<2H", 0xBF80, 0xBF80)),
        },
    )

    wh = tmp_path / "w.html"
    assert main(["weights", str(d1), "--html-out", str(wh)]) == 0
    _assert_self_contained_html(wh.read_text(encoding="utf-8"))
    assert "qc-anom-tbody" in wh.read_text(encoding="utf-8")

    gh = tmp_path / "g.html"
    assert main(["gate", str(d1), "--offline", "--compare", str(d2), "--html-out", str(gh)]) == 0
    g_doc = gh.read_text(encoding="utf-8")
    _assert_self_contained_html(g_doc)
    assert "Multi-Shard Decoded-Weight Diff" in g_doc

    fh = tmp_path / "f.html"
    assert main(["fingerprint", str(d1), "--compare", str(d2), "--html-out", str(fh)]) == 0
    f_doc = fh.read_text(encoding="utf-8")
    _assert_self_contained_html(f_doc)
    assert "Multi-Shard Decoded-Weight Diff" in f_doc

    # Colliding --json-out and --html-out must exit 2
    same = tmp_path / "same.out"
    with pytest.raises(SystemExit) as excinfo:
        main(["weights", str(d1), "--json-out", str(same), "--html-out", str(same)])
    assert excinfo.value.code == 2


def test_html_report_escapes_xss_payloads_in_html_and_embedded_json() -> None:
    xss = '</script><img src=x onerror="alert(1)"><!--'
    weights_payload = {
        "gate": "weights",
        "format": "safetensors_remote",
        "status": "FAIL",
        "target": f"hf://org/{xss}@abc",
        "index_verified": False,
        "object_identity_verified": False,
        "reasons": [f"bad tensor {xss}"],
        "layout_errors": [f"layout {xss}"],
        "shards": [
            {
                "file": f"shard_{xss}.safetensors",
                "file_bytes": 1000,
                "bytes_downloaded": 50,
                "downloaded_fraction": 0.05,
                "http_range_requests": 3,
                "header_sha256": "a" * 64,
                "object_identity_verified": True,
                "tensor_count": 1,
            }
        ],
        "summary": {
            "shards": 1,
            "tensor_count": 1,
            "scanned_tensors": 1,
            "scale_elements": 4,
            "bytes_downloaded": 50,
            "total_file_bytes": 1000,
            "http_range_requests": 3,
            "nonfinite_total": 1,
            "nan_total": 1,
            "pos_inf_total": 0,
            "neg_inf_total": 0,
            "invalid_scales": 0,
            "invalid_scale_tensors": 0,
            "zero_scales": 0,
            "zero_scale_tensors": 0,
            "subnormal_scales": 0,
            "subnormal_scale_tensors": 0,
            "dtype_counts": {"BF16": 1},
            "quant_config_detected": [],
            "inferred_scale_formats": {},
        },
        "nonfinite_detail": {
            f"layer.{xss}.scales": {"nonfinite": 1, "nan": 1, "pos_inf": 0, "neg_inf": 0, "size": 4}
        },
        "invalid_scale_detail": {},
        "zero_scale_detail": {},
        "subnormal_scale_detail": {},
    }
    doc = render_html_report(weights_payload)
    _assert_self_contained_html(doc)
    assert "<img src=x" not in doc
    assert "</script><img" not in doc
    assert "<!--" not in doc
    assert "\\u003c/script\\u003e" in doc
    assert "&lt;/script&gt;&lt;img" in doc

    sweep_payload = {
        "gate": "sweep",
        "status": "FAIL",
        "overall_status": "FAIL",
        "elapsed_sec": 0.5,
        "workers": 2,
        "summary": {
            "total_targets": 1,
            "remote_targets": 1,
            "status_counts": {"FAIL": 1},
            "total_shards": 1,
            "total_tensors": 1,
            "total_scanned_tensors": 1,
            "total_scale_elements": 4,
            "total_file_bytes": 1000,
            "total_bytes_downloaded": 50,
            "remote_total_file_bytes": 1000,
            "remote_bytes_downloaded": 50,
            "total_http_range_requests": 3,
            "total_nonfinite": 1,
            "total_invalid_scales": 0,
            "total_zero_scales": 0,
            "total_subnormal_scales": 0,
        },
        "results": [
            {
                "target": f"hf://org/{xss}@abc",
                "status": "FAIL",
                "format": "safetensors_remote",
                "elapsed_sec": 0.5,
                "report": weights_payload,
            }
        ],
    }
    sdoc = render_html_report(sweep_payload)
    _assert_self_contained_html(sdoc)
    assert "<img src=x" not in sdoc
    assert "</script><img" not in sdoc
    assert "\\u003c/script\\u003e" in sdoc


def test_sweep_findings_never_claim_clean_on_dead_groups_unscanned_gguf_or_unsupported(tmp_path: Path) -> None:
    from quantcheck.sweep import render_sweep_markdown

    sweep_payload = {
        "gate": "sweep",
        "status": "FAIL",
        "overall_status": "FAIL",
        "elapsed_sec": 0.4,
        "workers": 2,
        "summary": {
            "total_targets": 4,
            "remote_targets": 1,
            "status_counts": {"FAIL": 1, "WARN": 1, "UNSUPPORTED": 1, "PASS": 1},
            "total_shards": 4,
            "total_tensors": 12,
            "total_scanned_tensors": 10,
            "total_scale_elements": 8,
            "total_file_bytes": 4000,
            "total_bytes_downloaded": 2000,
            "remote_total_file_bytes": 1000,
            "remote_bytes_downloaded": 500,
            "remote_known_bytes_downloaded": 500,
            "total_http_range_requests": 2,
            "total_nonfinite": 0,
            "total_invalid_scales": 0,
            "total_zero_scales": 0,
            "total_subnormal_scales": 0,
        },
        "results": [
            {
                "target": str(tmp_path / "dead4bit"),
                "status": "FAIL",
                "format": "safetensors",
                "elapsed_sec": 0.1,
                "report": {
                    "gate": "weights",
                    "format": "safetensors",
                    "status": "FAIL",
                    "reasons": ["nonzero constant-code dead groups 5/10 exceeds threshold"],
                    "layout_errors": [],
                    "summary": {"shards": 1, "tensor_count": 3, "file_bytes": 1000, "nonzero_constant_groups": 5},
                },
            },
            {
                "target": str(tmp_path / "unknown.gguf"),
                "status": "WARN",
                "format": "gguf",
                "elapsed_sec": 0.1,
                "report": {
                    "gate": "weights",
                    "format": "gguf",
                    "status": "WARN",
                    "reasons": ["2 tensor(s) skipped without a supported GGUF value check"],
                    "layout_errors": [],
                    "summary": {"shards": 1, "tensor_count": 4, "file_bytes": 1000, "unknown_tensor_count": 2},
                },
            },
            {
                "target": "hf://org/u32-only@abc",
                "status": "UNSUPPORTED",
                "format": "safetensors_remote",
                "elapsed_sec": 0.1,
                "report": {
                    "gate": "weights",
                    "format": "safetensors_remote",
                    "status": "UNSUPPORTED",
                    "reasons": ["0 eligible float/scale tensors found to inspect in remote safetensors header"],
                    "layout_errors": [],
                    "summary": {
                        "shards": 1,
                        "tensor_count": 2,
                        "scanned_tensors": 0,
                        "total_file_bytes": 1000,
                        "bytes_downloaded": 500,
                        "downloaded_fraction": 0.5,
                    },
                },
            },
            {
                "target": str(tmp_path / "clean_ok"),
                "status": "PASS",
                "format": "safetensors",
                "elapsed_sec": 0.1,
                "report": {
                    "gate": "weights",
                    "format": "safetensors",
                    "status": "PASS",
                    "reasons": [],
                    "layout_errors": [],
                    "summary": {"shards": 1, "tensor_count": 3, "file_bytes": 1000},
                },
            },
        ],
    }

    md = render_sweep_markdown(sweep_payload)
    md_lines = [ln for ln in md.splitlines() if ln.startswith("| `")]
    assert len(md_lines) == 4
    assert "5 dead 4-bit groups" in md_lines[0] and "| clean |" not in md_lines[0]
    assert "2 unscanned GGUF tensor(s)" in md_lines[1] and "| clean |" not in md_lines[1]
    assert "0 eligible float/scale tensors" in md_lines[2] and "| clean |" not in md_lines[2]
    assert "| clean |" in md_lines[3]

    html_doc = render_html_report(sweep_payload)
    m = re.search(r'<script type="application/json" id="qc-report-data">(.*?)</script>', html_doc, flags=re.DOTALL)
    assert m is not None
    embedded = json.loads(m.group(1))
    rows = embedded["sweep_rows"]
    assert rows[0]["findings"] == "5 dead 4-bit groups"
    assert rows[1]["findings"] == "2 unscanned GGUF tensor(s)"
    assert "0 eligible float/scale tensors" in rows[2]["findings"]
    assert rows[2]["findings"] != "clean"
    assert rows[3]["findings"] == "clean"


def test_sweep_zero_scanned_tensors_clamped_skip_pct_unknown_size_and_over_99_99(monkeypatch: pytest.MonkeyPatch) -> None:
    import quantcheck.sweep as sweep_mod

    fake_reports = {
        "hf://org/zero-scanned@1": {
            "gate": "weights",
            "format": "safetensors_remote",
            "status": "UNSUPPORTED",
            "target": "hf://org/zero-scanned@1",
            "reasons": ["0 eligible float/scale tensors found to inspect in remote safetensors header"],
            "layout_errors": [],
            "summary": {
                "shards": 1,
                "tensor_count": 10,
                "scanned_tensors": 0,
                "total_file_bytes": 1000,
                "bytes_downloaded": 1500,  # metadata + header > small shard body -> downloaded_fraction = 1.5
                "downloaded_fraction": 1.5,
                "http_range_requests": 2,
            },
        },
        "hf://org/unknown-len@1": {
            "gate": "weights",
            "format": "safetensors_remote",
            "status": "PASS_PARTIAL",
            "target": "hf://org/unknown-len@1",
            "reasons": [],
            "layout_errors": [],
            "summary": {
                "shards": 1,
                "tensor_count": 5,
                "scanned_tensors": 0,
                "total_file_bytes": None,
                "bytes_downloaded": 50_000,  # unknown total size must NOT skew skip % numerator
                "downloaded_fraction": None,
                "http_range_requests": 2,
            },
        },
        "hf://org/tiny-dl@1": {
            "gate": "weights",
            "format": "safetensors_remote",
            "status": "PASS_PARTIAL",
            "target": "hf://org/tiny-dl@1",
            "reasons": [],
            "layout_errors": [],
            "summary": {
                "shards": 1,
                "tensor_count": 309,
                "scanned_tensors": 0,
                "total_file_bytes": 4_070_624_520,
                "bytes_downloaded": 52_488,
                "downloaded_fraction": 52_488 / 4_070_624_520,
                "http_range_requests": 10,
            },
        },
    }
    monkeypatch.setattr(sweep_mod, "audit_weights", lambda target, **kw: fake_reports[str(target)])

    # 1. Single small-shard target with downloaded_fraction > 1.0 and scanned_tensors == 0
    small_res = sweep_mod.run_sweep(["hf://org/zero-scanned@1"], workers=1)
    assert small_res["summary"]["total_scanned_tensors"] == 0
    assert small_res["summary"]["bytes_skipped_pct"] == 0.0
    small_md = sweep_mod.render_sweep_markdown(small_res)
    assert "(0.00% skipped across" in small_md
    assert "(0.00% skipped)" in small_md
    assert "-50" not in small_md
    small_html = render_html_report(small_res)
    assert "0.00% bytes skipped" in small_html
    assert "-50.00%" not in small_html

    # 2. Unknown-size target combined with known-size tiny-download target
    combo_res = sweep_mod.run_sweep(["hf://org/unknown-len@1", "hf://org/tiny-dl@1"], workers=1)
    assert combo_res["summary"]["total_scanned_tensors"] == 0
    assert combo_res["summary"]["remote_known_bytes_downloaded"] == 52_488
    assert combo_res["summary"]["remote_bytes_downloaded"] == 102_488
    assert combo_res["summary"]["bytes_skipped_pct"] > 99.998
    combo_md = sweep_mod.render_sweep_markdown(combo_res)
    assert ">99.99% skipped" in combo_md
    assert "100.00%" not in combo_md
    combo_html = render_html_report(combo_res)
    assert "&gt;99.99%" in combo_html
    assert "100.00% bytes skipped" not in combo_html


def test_gguf_html_renders_quant_blocks_family_label_and_stratified_anomalies(tmp_path: Path) -> None:
    from quantcheck.html_report import _quant_family_label
    from quantcheck.weights import audit_weights

    # Build a valid GGUF v3 IQ1_M fixture
    gguf_path = tmp_path / "iq1m.gguf"
    buf = bytearray(b"GGUF")
    buf.extend(struct.pack("<IQQ", 3, 1, 0))
    tname = b"blk.0.attn_k.weight"
    buf.extend(struct.pack("<Q", len(tname)) + tname)
    buf.extend(struct.pack("<I", 1))
    buf.extend(struct.pack("<Q", 256))
    buf.extend(struct.pack("<I", 29))  # IQ1_M
    buf.extend(struct.pack("<Q", 0))
    buf.extend(b"\x00" * ((32 - (len(buf) % 32)) % 32))
    block = bytearray(56)
    scale_u16 = 0x3C00  # +1.0
    for idx in range(4):
        nibble = (scale_u16 >> (4 * idx)) & 0xF
        struct.pack_into("<H", block, 48 + 2 * idx, (nibble << 12) | 0x0123)
    buf.extend(block)
    gguf_path.write_bytes(buf)

    rep = audit_weights(gguf_path)
    doc = render_html_report(rep)
    _assert_self_contained_html(doc)
    assert "Quant Blocks" in doc
    assert "4-bit Groups" not in doc

    # _quant_family_label must not mislabel non-4-bit or unknown U32+scales as "MLX 4-bit"
    assert _quant_family_label(
        {"format": "safetensors", "quant_config_detected": {"bits": 8, "detected": []}, "summary": {"dtype_counts": {"U32": 4}, "scale_elements": 16}}
    ) == "MLX 8-bit"
    assert _quant_family_label(
        {"format": "safetensors", "quant_config_detected": {"bits": 4, "detected": []}, "summary": {"dtype_counts": {"U32": 4}, "scale_elements": 16}}
    ) == "MLX 4-bit"
    assert _quant_family_label(
        {"format": "safetensors_remote", "quant_config_detected": {"detected": []}, "summary": {"dtype_counts": {"U32": 4}, "scale_elements": 16}}
    ) == "MLX affine"

    # Stratified anomaly embedding: 2,500 zero-scale tensors + 5 subnormal tensors must NOT starve subnormals
    big_zero = {f"z.{i}.scales": {"zero": 1, "size": 64} for i in range(2500)}
    small_sub = {f"s.{i}.scales": {"subnormal": 2, "size": 64} for i in range(5)}
    big_payload = {
        "gate": "weights",
        "format": "safetensors",
        "status": "WARN",
        "target": str(tmp_path / "many"),
        "reasons": [],
        "layout_errors": [],
        "shards": [],
        "summary": {
            "shards": 1,
            "tensor_count": 2505,
            "scale_elements": 2505 * 64,
            "zero_scales": 2500,
            "zero_scale_tensors": 2500,
            "subnormal_scales": 10,
            "subnormal_scale_tensors": 5,
            "dtype_counts": {"BF16": 2505},
        },
        "zero_scale_detail": big_zero,
        "subnormal_scale_detail": small_sub,
    }
    big_html = render_html_report(big_payload)
    m = re.search(r'<script type="application/json" id="qc-report-data">(.*?)</script>', big_html, flags=re.DOTALL)
    assert m is not None
    embedded_anoms = json.loads(m.group(1))["anomalies"]
    assert len(embedded_anoms) == 2000
    embedded_subs = [r for r in embedded_anoms if r["kind"] == "subnormal"]
    assert len(embedded_subs) == 5
    assert "Zero (1,995/2,500)" in big_html
    assert "Subnormal (5)" in big_html


def test_html_copy_cli_quotes_metacharacters_leading_dash_and_has_file_fallback() -> None:
    import html as html_mod
    import shlex

    tricky_targets = [
        "safe ; $(touch pwned) file.safetensors",
        "-leading-dash.safetensors",
        "-dash ; $(id) 'quoted'.safetensors",
    ]
    for target in tricky_targets:
        w_payload = {
            "gate": "weights",
            "format": "safetensors",
            "status": "PASS",
            "target": target,
            "reasons": [],
            "layout_errors": [],
            "shards": [],
            "summary": {"shards": 1, "tensor_count": 1, "file_bytes": 64},
        }
        doc = render_html_report(w_payload)
        m = re.search(r'data-copy="([^"]+)"', doc)
        assert m is not None
        cmd = html_mod.unescape(m.group(1))
        tokens = shlex.split(cmd)
        if target.startswith("-"):
            assert tokens == ["quantcheck", "weights", "--", target]
        else:
            assert tokens == ["quantcheck", "weights", target]
        # Verify file:// clipboard fallback exists in JS
        assert ".catch(" in doc
        assert 'document.execCommand("copy")' in doc

        # Also check fingerprint, gate, and sweep repro commands
        fp_doc = render_html_report({"gate": "fingerprint", "status": "PASS", "target": target, "shards": []})
        fp_m = re.search(r'data-copy="([^"]+)"', fp_doc)
        assert fp_m is not None
        assert shlex.split(html_mod.unescape(fp_m.group(1)))[-1] == target

        gate_doc = render_html_report(
            {
                "overall_status": "PASS_PARTIAL",
                "checkpoint_verdict": "PASS_PARTIAL",
                "target": target,
                "artifact_gates": {},
                "coverage": {},
            }
        )
        gate_m = re.search(r'data-copy="([^"]+)"', gate_doc)
        assert gate_m is not None
        assert shlex.split(html_mod.unescape(gate_m.group(1)))[-1] == target

        sweep_doc = render_html_report(
            {
                "gate": "sweep",
                "overall_status": "PASS",
                "elapsed_sec": 0.1,
                "workers": 1,
                "summary": {"total_targets": 1, "status_counts": {"PASS": 1}},
                "results": [{"target": target, "status": "PASS", "format": "safetensors", "elapsed_sec": 0.1, "report": w_payload}],
            }
        )
        sm = re.search(r'<script type="application/json" id="qc-report-data">(.*?)</script>', sweep_doc, flags=re.DOTALL)
        assert sm is not None
        repro = json.loads(sm.group(1))["sweep_rows"][0]["repro_cmd"]
        if target.startswith("-"):
            assert shlex.split(repro) == ["quantcheck", "weights", "--", target]
        else:
            assert shlex.split(repro) == ["quantcheck", "weights", target]


def test_sweep_html_says_how_much_was_read_not_that_the_whole_size_was_checked() -> None:
    payload = {
        "gate": "sweep",
        "status": "PASS_PARTIAL",
        "overall_status": "PASS_PARTIAL",
        "elapsed_sec": 0.5,
        "workers": 1,
        "summary": {
            "total_targets": 1,
            "remote_targets": 1,
            "status_counts": {"PASS_PARTIAL": 1},
            "total_shards": 1,
            "total_tensors": 3,
            "total_scanned_tensors": 2,
            "total_scale_elements": 4,
            "total_file_bytes": 2_000_000_000,
            "total_bytes_downloaded": 50_000_000,
            "remote_total_file_bytes": 2_000_000_000,
            "remote_bytes_downloaded": 50_000_000,
            "total_http_range_requests": 3,
        },
        "results": [
            {
                "target": "hf://org/model@abc",
                "status": "PASS_PARTIAL",
                "format": "safetensors_remote",
                "elapsed_sec": 0.5,
                "report": {"status": "PASS_PARTIAL", "format": "safetensors_remote", "summary": {}, "reasons": []},
            }
        ],
    }
    doc = render_html_report(payload)
    subtitle = re.search(r'<p class="subtitle">(.*?)</p>', doc, flags=re.DOTALL)
    assert subtitle is not None
    assert "50.00 MB read of 2.00 GB" in subtitle.group(1)
    assert "audited" not in subtitle.group(1)

