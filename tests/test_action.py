"""Static security, syntax, and CLI argument safety tests for the reusable GitHub Action."""

from __future__ import annotations

import ast
import json
import re
import shutil
import struct
import subprocess
from pathlib import Path

import pytest

from quantcheck.cli import main

REPO_ROOT = Path(__file__).resolve().parent.parent
ACTION_YML = REPO_ROOT / "action.yml"


def _extract_run_blocks(yaml_text: str) -> list[str]:
    """Extract literal block scalars under `run: |` without requiring PyYAML."""
    blocks: list[str] = []
    lines = yaml_text.splitlines()
    i = 0
    while i < len(lines):
        m = re.match(r"^(\s*)run:\s*\|[-+]?\s*$", lines[i])
        if not m:
            i += 1
            continue
        base_indent = len(m.group(1))
        i += 1
        body: list[str] = []
        block_indent: int | None = None
        while i < len(lines):
            line = lines[i]
            if line.strip() == "":
                body.append("")
                i += 1
                continue
            indent = len(line) - len(line.lstrip(" "))
            if indent <= base_indent:
                break
            if block_indent is None:
                block_indent = indent
            body.append(line[block_indent:] if len(line) >= block_indent else "")
            i += 1
        blocks.append("\n".join(body))
    return blocks


def test_action_yml_has_no_shell_interpolation_or_bare_pypi_install() -> None:
    if not ACTION_YML.is_file():
        pytest.skip("action.yml not present outside source checkout")
    text = ACTION_YML.read_text(encoding="utf-8")
    assert 'name: "quantcheck"' in text
    assert 'using: "composite"' in text
    # Never install bare PyPI package name (third-party collision risk)
    assert not re.search(r"\bpip\s+install\b[^\n]*\bquantcheck\b", text)
    assert 'action_dir="$(cd -- "${GITHUB_ACTION_PATH}" && pwd -P)"' in text
    assert '"${action_dir}"' in text

    blocks = _extract_run_blocks(text)
    assert len(blocks) == 1
    script = blocks[0]
    # Zero GitHub Actions expression interpolation inside shell run blocks
    assert "${{" not in script, "Found unsafe ${{ ... }} interpolation inside action.yml run block"
    assert "HF_TOKEN" in script
    assert "--token" not in script
    # Output path hardening: directory rejection, same-path collision guard, stale-output cleanup
    assert '[ -d "${QC_JSON_OUT}" ]' in script
    assert '[ -d "${QC_MD_OUT}" ]' in script
    assert '[ -d "${QC_HTML_OUT}" ]' in script
    assert "must not resolve to the same file" in script
    assert 'rm -f -- "${QC_JSON_OUT}"' in script
    assert 'rm -f -- "${QC_MD_OUT}"' in script
    assert 'rm -f -- "${QC_HTML_OUT}"' in script
    assert "html-path=" in script
    assert "weights|gate|fingerprint|sweep" in script
    assert 'invalid_scales={inv:,}' in script
    assert 'subnormal_scales={sub:,}' in script
    assert '10#${QC_WORKERS}' in script

    if shutil.which("bash"):
        res = subprocess.run(["bash", "-n"], input=script, text=True, capture_output=True, check=False)
        assert res.returncode == 0, f"bash -n failed on action.yml script:\n{res.stderr}"
        # Verify workers validation rejects "0", "00", and non-digits while accepting "08" and "4"
        workers_snippet = (
            'die() { exit 2; }\n'
            'case "${QC_WORKERS}" in\n'
            "  ''|*[!0-9]*) die ;;\n"
            'esac\n'
            'if [ "$((10#${QC_WORKERS}))" -lt 1 ]; then die; fi\n'
        )
        for bad_w in ("", "0", "00", "000", "-1", "abc"):
            r_bad = subprocess.run(["bash", "-c", workers_snippet], env={"QC_WORKERS": bad_w}, check=False)
            assert r_bad.returncode == 2, f"Expected workers={bad_w!r} to be rejected"
        for ok_w in ("1", "4", "08", "16"):
            r_ok = subprocess.run(["bash", "-c", workers_snippet], env={"QC_WORKERS": ok_w}, check=False)
            assert r_ok.returncode == 0, f"Expected workers={ok_w!r} to be accepted"

    # Every inline python -c snippet must be valid Python 3.10 syntax (e.g. no PEP 701 backslashes in f-strings).
    py_snippets = re.findall(r"-c\s+'(.*?)'", script, flags=re.DOTALL)
    assert len(py_snippets) >= 4
    for snippet in py_snippets:
        ast.parse(snippet, feature_version=(3, 10))


def test_cli_accepts_double_dash_for_leading_dash_and_metacharacter_targets(tmp_path: Path) -> None:
    header = {"__metadata__": {"format": "mlx"}, "w": {"dtype": "F32", "shape": [2], "data_offsets": [0, 8]}}
    hb = json.dumps(header, separators=(",", ":")).encode("utf-8")
    blob = struct.pack("<Q", len(hb)) + hb + struct.pack("<2f", 1.0, -2.0)

    tricky = tmp_path / "-leading-dash $(echo nope).safetensors"
    tricky.write_bytes(blob)
    out_json = tmp_path / "out.json"
    rc = main(["weights", "--strict", "--json-out", str(out_json), "--", str(tricky)])
    assert rc == 0
    assert json.loads(out_json.read_text(encoding="utf-8"))["status"] == "PASS"
