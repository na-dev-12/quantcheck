"""Tests for Gate 5 (fingerprint): CPU/Metal affine tie-break probe and decoded-weight diff."""

from __future__ import annotations

import hashlib
import json
import struct
from pathlib import Path

import numpy as np
import pytest

from quantcheck.cli import main
from quantcheck.fingerprint import diff_quantized_safetensors, run_affine_tiebreak_probe_mlx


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


def _bf16(val: float) -> np.ndarray:
    u32 = np.array([[val]], dtype=np.float32).view(np.uint32)
    return (u32 >> np.uint32(16)).astype("<u2")


def _pack_64_nibbles(codes: list[int]) -> np.ndarray:
    assert len(codes) == 64
    words = np.zeros((1, 8), dtype="<u4")
    for w_i in range(8):
        val = 0
        for j in range(8):
            val |= (codes[w_i * 8 + j] & 0xF) << (4 * j)
        words[0, w_i] = val
    return words


def test_diff_separates_same_code_changed_value_and_changed_code_same_zero(tmp_path: Path) -> None:
    # Exact reproduction of the 64-value tie-break row:
    # CPU:   scale=-9.5625, bias=76.5 -> col 2 code=4 -> 38.25; cols 3..63 code=8 -> 0.0
    # Metal: scale=-8.5,    bias=76.5 -> col 2 code=4 -> 42.5;  cols 3..63 code=9 -> 0.0
    # Cols 0,1 set to code 14 (CPU) / 15 (Metal) and code 0 (both -> 76.5)
    codes_cpu = [14, 0, 4] + [8] * 61
    codes_gpu = [15, 0, 4] + [9] * 61

    pa = tmp_path / "cpu.safetensors"
    pb = tmp_path / "gpu.safetensors"
    _write_st(
        pa,
        {
            "m.weight": ("U32", [1, 8], _pack_64_nibbles(codes_cpu).tobytes()),
            "m.scales": ("BF16", [1, 1], _bf16(-9.5625).tobytes()),
            "m.biases": ("BF16", [1, 1], _bf16(76.5).tobytes()),
        },
    )
    _write_st(
        pb,
        {
            "m.weight": ("U32", [1, 8], _pack_64_nibbles(codes_gpu).tobytes()),
            "m.scales": ("BF16", [1, 1], _bf16(-8.5).tobytes()),
            "m.biases": ("BF16", [1, 1], _bf16(76.5).tobytes()),
        },
    )

    res = diff_quantized_safetensors(pa, pb)
    s = res["summary"]
    assert s["changed_scales"] == 1
    assert s["changed_biases"] == 0
    # col 2 has SAME code (4) but DIFFERENT decoded value (38.25 vs 42.5)
    assert s["changed_value_same_code"] == 1
    # cols 3..63 (61 entries) have DIFFERENT code (8 vs 9) but SAME decoded value (0.0!)
    assert s["changed_code_same_value"] == 61
    assert s["changed_code_both_zero"] == 61
    # col 0 changed both code (14 vs 15) and value; col 1 unchanged (code 0 -> 76.5)
    assert s["changed_codes"] == 62
    assert s["changed_decoded_f32"] == 2


def test_diff_supports_f16_scales_and_biases(tmp_path: Path) -> None:
    codes = [0, 1, 2, 3] * 16
    pa = tmp_path / "a.safetensors"
    pb = tmp_path / "b.safetensors"
    _write_st(
        pa,
        {
            "m.weight": ("U32", [1, 8], _pack_64_nibbles(codes).tobytes()),
            "m.scales": ("F16", [1, 1], np.array([[0.5]], dtype="<f2").tobytes()),
            "m.biases": ("F16", [1, 1], np.array([[0.0]], dtype="<f2").tobytes()),
        },
    )
    _write_st(
        pb,
        {
            "m.weight": ("U32", [1, 8], _pack_64_nibbles(codes).tobytes()),
            "m.scales": ("F16", [1, 1], np.array([[1.0]], dtype="<f2").tobytes()),
            "m.biases": ("F16", [1, 1], np.array([[0.0]], dtype="<f2").tobytes()),
        },
    )
    res = diff_quantized_safetensors(pa, pb)
    s = res["summary"]
    assert s["changed_scales"] == 1
    assert s["changed_codes"] == 0
    # 16 zeros (code 0 * scale + 0 = 0) stay equal; 48 nonzero positions change value with same code
    assert s["changed_value_same_code"] == 48
    assert s["changed_decoded_f32"] == 48


def test_mlx_affine_tiebreak_probe_reproduces_cpu_vs_metal() -> None:
    mx = pytest.importorskip("mlx.core")
    out = run_affine_tiebreak_probe_mlx()
    assert out["streams"]["cpu"]["scale"] == -9.5625
    assert out["streams"]["cpu"]["code_col2"] == 4
    assert out["streams"]["cpu"]["code_col3"] == 8
    assert out["streams"]["cpu"]["output_col2"] == 38.25
    assert out["streams"]["cpu"]["output_col3"] == 0.0
    if mx.metal.is_available():
        assert out["cpu_vs_gpu_diverges"] is True
        assert out["streams"]["gpu"]["scale"] == -8.5
        assert out["streams"]["gpu"]["code_col2"] == 4
        assert out["streams"]["gpu"]["code_col3"] == 9
        assert out["streams"]["gpu"]["output_col2"] == 42.5
        assert out["streams"]["gpu"]["output_col3"] == 0.0


def _matrix(name: str, scale: float, rows: int = 1) -> dict[str, tuple[str, list[int], bytes]]:
    return {
        name + ".weight": ("U32", [rows, 8], _pack_64_nibbles(list(range(8)) * 8).tobytes() * rows),
        name + ".scales": ("BF16", [rows, 1], _bf16(scale).tobytes() * rows),
        name + ".biases": ("BF16", [rows, 1], _bf16(0).tobytes() * rows),
    }


def _parts(folder: Path, layout: str, scale: float) -> None:
    folder.mkdir()
    x, y = _matrix("x", 1), _matrix("y", scale)
    if layout == "one":
        parts = [x | y]
    elif layout == "split":
        parts = [x, y]
    elif layout == "reverse":
        parts = [y, x]
    else:
        parts = [{k: v for k, v in (x | y).items() if k.endswith(s)} for s in (".biases", ".weight", ".scales")]
    for number, part in enumerate(parts):
        _write_st(folder / f"{number}.safetensors", part)


@pytest.mark.parametrize("left", ["one", "split", "reverse", "components"])
@pytest.mark.parametrize("right", ["one", "split", "reverse", "components"])
def test_compare_shard_layouts(tmp_path: Path, left: str, right: str) -> None:
    a, b = tmp_path / "a", tmp_path / "b"
    _parts(a, left, 1)
    _parts(b, right, 2)
    result = diff_quantized_safetensors(a, b)
    summary = result["summary"]
    assert (summary["matrices"], summary["positions"]) == (2, 128)
    assert (summary["changed_codes"], summary["changed_value_same_code"]) == (0, 56)
    for side, folder in (("a", a), ("b", b)):
        records = [
            {"path": str(p), "file_sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
            for p in sorted(folder.glob("*.safetensors"))
        ]
        assert result["path_" + side] == records[0]["path"]
        assert result["sha256_" + side] == records[0]["file_sha256"]
        assert result["shards_" + side] == records


def test_gate_reports_code_and_float_changes_past_first_chunk(tmp_path: Path) -> None:
    a, b = tmp_path / "a", tmp_path / "b"
    for folder in (a, b):
        folder.mkdir()
        _write_st(folder / "first.safetensors", _matrix("x", 1))
        data = _matrix("y", 1, rows=2049)
        if folder == b:
            dtype, shape, raw = data["y.weight"]
            data["y.weight"] = (dtype, shape, raw[:-1] + bytes([raw[-1] ^ 1]))
        data["norm"] = ("F32", [1], struct.pack("<f", 1 if folder == a else 2))
        _write_st(folder / "second.safetensors", data)
    json_path, card = tmp_path / "report.json", tmp_path / "score.md"
    assert main([
        "gate", str(a), "--offline", "--compare", str(b),
        "--json-out", str(json_path), "--md-out", str(card),
    ]) == 0
    report = json.loads(json_path.read_text())
    summary = report["runtime_diagnostics"]["fingerprint"]["diff"]["summary"]
    assert summary["changed_codes"] == summary["changed_decoded_f32"] == 1
    assert summary["changed_value_same_code"] == 0
    assert summary["changed_float_tensors"] == 1
    assert "changed codes=1, changed values=1 (same code=0), other tensors changed bytewise=1" in card.read_text()


def test_diff_rejects_ambiguous_and_incomplete_shards(tmp_path: Path) -> None:
    a, b = tmp_path / "a", tmp_path / "b"
    _parts(a, "split", 1)
    _parts(b, "one", 1)
    last = a / "1.safetensors"
    _write_st(last, _matrix("x", 1))
    for left, right in ((a, b), (b, a)):
        with pytest.raises(ValueError, match="Duplicate tensor"):
            diff_quantized_safetensors(left, right)
    _write_st(last, _matrix("z", 1))
    with pytest.raises(ValueError, match="different tensor name sets"):
        diff_quantized_safetensors(a, b)
    _write_st(last, _matrix("y", 1))
    last.write_bytes(last.read_bytes()[:-1])
    with pytest.raises(ValueError, match="Invalid span"):
        diff_quantized_safetensors(a, b)


def test_diff_bounds_cached_mappings_and_reuses_each_shard(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import gc
    import weakref

    a, b = tmp_path / "a", tmp_path / "b"
    for folder in (a, b):
        folder.mkdir()
        for i in range(12):
            _write_st(folder / f"{i:02}.safetensors", _matrix(f"m{i}", 1))
    mapped = []
    original = np.memmap

    def track(*args, **kwargs):
        if len(mapped) == 22:
            gc.collect()
            assert sum(ref() is not None for ref in mapped) <= 8  # four per side on this layout
        view = original(*args, **kwargs)
        mapped.append(weakref.ref(view))
        return view

    monkeypatch.setattr(np, "memmap", track)
    result = diff_quantized_safetensors(a, b)
    assert result["summary"]["matrices"] == 12
    # One mapping per file serves the codes, scales and biases together.
    assert len(mapped) == 24
    gc.collect()
    assert all(ref() is None for ref in mapped)


def test_diff_detects_nonquant_dtype_or_shape_change_and_invalid_quant_geometry(tmp_path: Path) -> None:
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir()
    b.mkdir()
    _write_st(a / "0.safetensors", {"norm": ("F32", [1], b"\x00\x00\x00\x00")})
    _write_st(b / "0.safetensors", {"norm": ("F16", [2], b"\x00\x00\x00\x00")})
    res = diff_quantized_safetensors(a, b)
    assert res["summary"]["untouched_float_tensors"] == 0
    assert res["summary"]["changed_float_tensors"] == 1

    # Mismatched weight dtype raises symmetrically regardless of argument order.
    _write_st(a / "0.safetensors", _matrix("x", 1))
    bad = _matrix("x", 1)
    bad["x.weight"] = ("F32", [1, 8], bad["x.weight"][2])
    _write_st(b / "0.safetensors", bad)
    with pytest.raises(ValueError, match="Dtype mismatch"):
        diff_quantized_safetensors(a, b)
    with pytest.raises(ValueError, match="Dtype mismatch"):
        diff_quantized_safetensors(b, a)

    # Mismatched bias shape on side B raises cleanly.
    bad_bias = _matrix("x", 1)
    bad_bias["x.biases"] = ("BF16", [1, 2], _bf16(0).tobytes() * 2)
    _write_st(b / "0.safetensors", bad_bias)
    with pytest.raises(ValueError, match="Shape mismatch on 'x.biases'"):
        diff_quantized_safetensors(a, b)

    # Negative packed_cols (e.g. -1 % 1 == 0) must be rejected cleanly.
    bad_geom = {
        "x.weight": ("U32", [1, -1], b""),
        "x.scales": ("BF16", [1, 1], _bf16(1).tobytes()),
        "x.biases": ("BF16", [1, 1], _bf16(0).tobytes()),
    }
    _write_st(a / "0.safetensors", bad_geom)
    _write_st(b / "0.safetensors", bad_geom)
    with pytest.raises(ValueError, match="Invalid quantized group geometry"):
        diff_quantized_safetensors(a, b)


def test_diff_checks_existing_index_even_if_both_sides_lost_the_same_shard(tmp_path: Path) -> None:
    a, b = tmp_path / "a", tmp_path / "b"
    for folder in (a, b):
        _parts(folder, "split", 1)
        owners = {k: f"{i}.safetensors" for i, name in enumerate(("x", "y")) for k in _matrix(name, 1)}
        (folder / "model.safetensors.index.json").write_text(json.dumps({"weight_map": owners}))
    assert diff_quantized_safetensors(a, b)["summary"]["matrices"] == 2
    for folder in (a, b):
        (folder / "1.safetensors").unlink()
    with pytest.raises(ValueError, match="Tensor ownership"):
        diff_quantized_safetensors(a, b)
    # Malformed index JSON fails cleanly with ValueError.
    (a / "model.safetensors.index.json").write_text("{not valid json")
    with pytest.raises(ValueError, match="Invalid JSON"):
        diff_quantized_safetensors(a, b)


def test_reject_replaced_shard_and_read_fresh_bytes_on_retry(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import os
    import quantcheck.fingerprint as fp

    a, b = tmp_path / "a", tmp_path / "b"
    _parts(a, "split", 1)
    _parts(b, "split", 1)
    victim = a / "1.safetensors"
    replacement = tmp_path / "replacement"
    _write_st(replacement, _matrix("y", 2))
    old = victim.stat()
    assert replacement.stat().st_size == old.st_size
    os.utime(replacement, ns=(old.st_atime_ns, old.st_mtime_ns))
    original = fp.sha256_file

    def replace_after_hash(path: Path) -> str:
        digest = original(path)
        if path == victim and replacement.exists():
            replacement.replace(victim)
        return digest

    monkeypatch.setattr(fp, "sha256_file", replace_after_hash)
    with pytest.raises(ValueError, match="changed during comparison"):
        fp.audit_fingerprint(a, compare_to=b)
    result = fp.audit_fingerprint(a, compare_to=b)
    assert result["diff"]["summary"]["changed_value_same_code"] == 56
    assert result["diff"]["shards_a"][1]["file_sha256"] == original(victim)


def test_compare_says_warn_when_files_differ_and_pass_when_only_the_layout_differs(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    a, same, changed = tmp_path / "a", tmp_path / "same", tmp_path / "changed"
    _parts(a, "one", 1)
    _parts(same, "components", 1)  # same tensors, split across three files
    _parts(changed, "one", 2)  # one scale edited

    out = tmp_path / "same.json"
    assert main(["fingerprint", str(a), "--compare", str(same), "--json-out", str(out)]) == 0
    res = json.loads(out.read_text(encoding="utf-8"))
    assert res["status"] == "PASS"
    assert res["diff"]["status"] == "PASS"
    assert res["diff"]["summary"]["identical"] is True

    out = tmp_path / "changed.json"
    assert main(["fingerprint", str(a), "--compare", str(changed), "--json-out", str(out)]) == 0
    res = json.loads(out.read_text(encoding="utf-8"))
    assert res["status"] == "WARN"
    assert res["diff"]["status"] == "WARN"
    assert res["diff"]["summary"]["identical"] is False
    assert res["diff"]["summary"]["changed_scales"] == 1
    assert any("the two checkpoints differ" in r for r in res["reasons"])

    assert main(["fingerprint", str(a), "--compare", str(changed), "--strict"]) == 2
    capsys.readouterr()


def test_compare_of_a_nan_checkpoint_with_its_own_copy_says_they_match(tmp_path: Path) -> None:
    def tensors(dtype: str, np_dtype: str, bias: float) -> dict[str, tuple[str, list[int], bytes]]:
        return {
            "m.weight": ("U32", [1, 8], _pack_64_nibbles([0, 1, 2, 3] * 16).tobytes()),
            "m.scales": (dtype, [1, 1], np.array([[np.nan]], dtype=np_dtype).tobytes()),
            "m.biases": (dtype, [1, 1], np.array([[bias]], dtype=np_dtype).tobytes()),
        }

    for dtype, np_dtype in (("F16", "<f2"), ("F32", "<f4")):
        original = tmp_path / f"original_{dtype}.safetensors"
        copy = tmp_path / f"copy_{dtype}.safetensors"
        edited = tmp_path / f"edited_{dtype}.safetensors"
        _write_st(original, tensors(dtype, np_dtype, -np.inf))
        _write_st(copy, tensors(dtype, np_dtype, -np.inf))
        _write_st(edited, tensors(dtype, np_dtype, 0.5))

        same = diff_quantized_safetensors(original, copy)
        assert same["status"] == "PASS"
        assert same["summary"]["identical"] is True
        assert same["summary"]["changed_scales"] == 0
        assert same["summary"]["changed_decoded_f32"] == 0

        # A real edit next to the NaN is still reported, and the NaN itself is not.
        changed = diff_quantized_safetensors(original, edited)
        assert changed["status"] == "WARN"
        assert changed["summary"]["changed_scales"] == 0
        assert changed["summary"]["changed_biases"] == 1

    # The same NaN stored as F16 on one side and F32 on the other is not a change either.
    mixed = diff_quantized_safetensors(tmp_path / "original_F16.safetensors", tmp_path / "copy_F32.safetensors")
    assert mixed["summary"]["identical"] is True
    assert mixed["summary"]["changed_scales"] == 0
