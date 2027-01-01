"""`quantcheck demo`: build three tiny checkpoints in a temp folder and scan them."""

from __future__ import annotations

import json
import struct
import tempfile
from pathlib import Path
from typing import Any, TextIO

import numpy as np

from .sweep import _fmt_bytes
from .weights import audit_weights

_ROWS = 64


def _bf16(values: np.ndarray) -> np.ndarray:
    """Top 16 bits of each float32, which is how BF16 is stored."""
    return (values.astype("<f4").view("<u4") >> np.uint32(16)).astype("<u2")


def _write(path: Path, scales: np.ndarray, biases: np.ndarray, codes: np.ndarray) -> None:
    tensors = (
        ("layer.weight", "U32", [_ROWS, 8], codes.tobytes()),
        ("layer.scales", "BF16", [_ROWS, 1], scales.tobytes()),
        ("layer.biases", "BF16", [_ROWS, 1], biases.tobytes()),
    )
    header: dict[str, Any] = {"__metadata__": {"format": "mlx"}}
    payload = bytearray()
    for name, dtype, shape, raw in tensors:
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [len(payload), len(payload) + len(raw)]}
        payload.extend(raw)
    head = json.dumps(header, separators=(",", ":")).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(head)) + head + bytes(payload))


def build_demo_files(folder: Path) -> list[tuple[Path, str]]:
    """Write the three files and return (path, verdict it should get)."""
    rng = np.random.default_rng(0)
    codes = rng.integers(0, 2**32, size=(_ROWS, 8), dtype=np.uint64).astype("<u4")
    scales = _bf16(rng.uniform(0.002, 0.02, size=_ROWS))
    biases = _bf16(-rng.uniform(0.02, 0.09, size=_ROWS))

    clean = folder / "clean.safetensors"
    _write(clean, scales, biases, codes)

    # The shape of the GPTQ failure this tool grew out of: NaN scales with -Inf biases beside them.
    nan_scales, inf_biases = scales.copy(), biases.copy()
    nan_scales[:3] = 0x7FC0
    inf_biases[:3] = 0xFF80
    broken = folder / "nan-scales.safetensors"
    _write(broken, nan_scales, inf_biases, codes)

    # One exponent bit flipped in one scale. Still a finite number, just not a sane one.
    flipped_scales = scales.copy()
    flipped_scales[0] ^= 0x4000
    flipped = folder / "one-flipped-bit.safetensors"
    _write(flipped, flipped_scales, biases, codes)

    return [(clean, "PASS"), (broken, "FAIL"), (flipped, "WARN")]


def summary_lines(res: dict[str, Any], label: str) -> list[str]:
    """A verdict a person can read: status and target, what was looked at, then one line per reason."""
    lines = [f"{res.get('status', 'ERROR'):<5} {label}"]
    s = res.get("summary") or {}
    if s:
        lines.append(
            f"      {int(s.get('tensor_count') or 0):,} tensors, {int(s.get('scale_elements') or 0):,} scales, "
            f"{int(s.get('nonfinite_total') or 0):,} NaN or Inf"
        )
    if s.get("bytes_downloaded") is not None and s.get("total_file_bytes"):
        lines.append(f"      read {_fmt_bytes(s['bytes_downloaded'])} of {_fmt_bytes(s['total_file_bytes'])}")
    lines.extend(f"      {r}" for r in (res.get("reasons") or []))
    return lines


def run_demo(out: TextIO) -> int:
    """Scan the three files. Exit 0 only if each one got the verdict it should."""
    as_expected = True
    with tempfile.TemporaryDirectory(prefix="quantcheck-demo-") as tmp:
        for path, expected in build_demo_files(Path(tmp)):
            res = audit_weights(path)
            as_expected = as_expected and res["status"] == expected
            out.write("\n".join(summary_lines(res, path.name)) + "\n")
    if not as_expected:
        out.write("demo: a verdict above is not the one this file should get\n")
    return 0 if as_expected else 2
