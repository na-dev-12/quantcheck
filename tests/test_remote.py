"""Tests for zero-download HTTP Range-request remote safetensors scanner."""

from __future__ import annotations

import json
import struct
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import pytest

from quantcheck.remote import audit_remote_safetensors, resolve_hf_safetensors_url
from quantcheck.weights import audit_weights


def _build_st_bytes(inject_nan: bool = False) -> bytes:
    # Make packed U32 weight matrix much larger (256 KB) than BF16 scales/biases (4 KB)
    w = np.full((1024, 64), 0x12345678, dtype="<u4")  # 262,144 bytes
    s = np.full((1024, 1), 0x3F80, dtype="<u2")       # 2,048 bytes
    b = np.full((1024, 1), 0xBF80, dtype="<u2")       # 2,048 bytes
    if inject_nan:
        s[10, 0] = 0x7FC0  # BF16 NaN
        b[10, 0] = 0x7F80  # BF16 +Inf

    payload = bytearray()
    header: dict[str, object] = {"__metadata__": {"format": "mlx"}}
    for name, dtype, shape, raw in (
        ("layer.weight", "U32", [1024, 64], w.tobytes()),
        ("layer.scales", "BF16", [1024, 1], s.tobytes()),
        ("layer.biases", "BF16", [1024, 1], b.tobytes()),
    ):
        lo = len(payload)
        payload.extend(raw)
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [lo, len(payload)]}
    hb = json.dumps(header, separators=(",", ":")).encode("utf-8")
    return struct.pack("<Q", len(hb)) + hb + bytes(payload)


class _RangeHandler(BaseHTTPRequestHandler):
    files: dict[str, bytes] = {}

    def do_GET(self) -> None:  # noqa: N802
        data = self.files.get(self.path)
        if data is None:
            self.send_response(404)
            self.end_headers()
            return
        rng = self.headers.get("Range")
        if rng and rng.startswith("bytes="):
            lo_s, hi_s = rng[len("bytes=") :].split("-", 1)
            lo = int(lo_s)
            hi = int(hi_s) if hi_s else len(data) - 1
            chunk = data[lo : hi + 1]
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {lo}-{hi}/{len(data)}")
            self.send_header("Content-Length", str(len(chunk)))
            self.end_headers()
            self.wfile.write(chunk)
        else:
            self.send_response(200)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    def log_message(self, fmt: str, *args: object) -> None:
        return


def test_resolve_hf_uri() -> None:
    assert (
        resolve_hf_safetensors_url("hf://mlx-community/Qwen3-0.6B-4bit")
        == "https://huggingface.co/mlx-community/Qwen3-0.6B-4bit/resolve/main/model.safetensors"
    )
    assert (
        resolve_hf_safetensors_url("hf://org/repo/model-00001.safetensors@abc123")
        == "https://huggingface.co/org/repo/resolve/abc123/model-00001.safetensors"
    )
    assert (
        resolve_hf_safetensors_url("hf://org/repo@abc123/sub/model.safetensors")
        == "https://huggingface.co/org/repo/resolve/abc123/sub/model.safetensors"
    )


def test_remote_range_scan_skips_packed_weights_and_catches_nan() -> None:
    _RangeHandler.files = {
        "/clean.safetensors": _build_st_bytes(inject_nan=False),
        "/corrupt.safetensors": _build_st_bytes(inject_nan=True),
    }
    server = ThreadingHTTPServer(("127.0.0.1", 0), _RangeHandler)
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        clean = audit_weights(f"http://127.0.0.1:{port}/clean.safetensors")
        assert clean["format"] == "safetensors_remote"
        assert clean["status"] == "PASS_PARTIAL"
        assert clean["coverage"] == "PARTIAL_SCALES_AND_NORMS_ONLY"
        assert clean["experimental"] is True
        assert clean["summary"]["nonfinite_total"] == 0
        # Must download <5% of total bytes by skipping the 256 KB packed U32 weight tensor!
        assert clean["summary"]["downloaded_fraction"] < 0.05

        corrupt = audit_remote_safetensors(f"http://127.0.0.1:{port}/corrupt.safetensors")
        assert corrupt["status"] == "FAIL"
        assert corrupt["summary"]["nonfinite_total"] == 2
        assert corrupt["summary"]["nan_total"] == 1
        assert corrupt["summary"]["pos_inf_total"] == 1
    finally:
        server.shutdown()
        server.server_close()


def test_remote_flags_one_flipped_exponent_bit_in_a_scale() -> None:
    raw = bytearray(_build_st_bytes())
    hlen = struct.unpack("<Q", raw[:8])[0]
    header = json.loads(raw[8 : 8 + hlen])
    lo = 8 + hlen + header["layer.scales"]["data_offsets"][0]
    assert raw[lo : lo + 2] == struct.pack("<H", 0x3F80)  # 1.0
    raw[lo : lo + 2] = struct.pack("<H", 0x3BA4 ^ 0x4000)  # 0.005 with one bit flipped: about 1.7e36, still finite

    _RangeHandler.files = {"/flipped.safetensors": bytes(raw), "/clean.safetensors": _build_st_bytes()}
    server = ThreadingHTTPServer(("127.0.0.1", 0), _RangeHandler)
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        base = f"http://127.0.0.1:{server.server_port}"
        clean = audit_remote_safetensors(f"{base}/clean.safetensors")
        res = audit_remote_safetensors(f"{base}/flipped.safetensors")
    finally:
        server.shutdown()
        server.server_close()
        t.join(timeout=1.0)

    assert clean["status"] == "PASS_PARTIAL"
    assert clean["summary"]["outlier_scales"] == 0
    assert res["status"] == "WARN"
    assert res["summary"]["nonfinite_total"] == 0
    assert res["summary"]["outlier_scales"] == 1
    assert any("finite scale(s)" in r for r in res["reasons"])


def test_remote_flags_one_flipped_exponent_bit_in_a_bias() -> None:
    raw = bytearray(_build_st_bytes())
    hlen = struct.unpack("<Q", raw[:8])[0]
    header = json.loads(raw[8 : 8 + hlen])
    lo = 8 + hlen + header["layer.biases"]["data_offsets"][0]
    assert raw[lo : lo + 2] == struct.pack("<H", 0xBF80)  # -1.0
    raw[lo : lo + 2] = struct.pack("<H", 0x3D39 ^ 0x4000)  # 0.045 with one bit flipped: about 1.5e37, still finite

    _RangeHandler.files = {"/flipped.safetensors": bytes(raw)}
    server = ThreadingHTTPServer(("127.0.0.1", 0), _RangeHandler)
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        res = audit_remote_safetensors(f"http://127.0.0.1:{server.server_port}/flipped.safetensors")
    finally:
        server.shutdown()
        server.server_close()
        t.join(timeout=1.0)

    assert res["status"] == "WARN"
    assert res["summary"]["nonfinite_total"] == 0
    assert res["summary"]["outlier_scales"] == 0
    assert res["summary"]["outlier_biases"] == 1
    assert any("finite bias value(s)" in r for r in res["reasons"])


class _NoRange200Handler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:  # noqa: N802
        body = b"0" * 128
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, fmt: str, *args: object) -> None:
        return


def test_remote_range_scan_refuses_http_200_full_download() -> None:
    server = ThreadingHTTPServer(("127.0.0.1", 0), _NoRange200Handler)
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        with pytest.raises(RuntimeError, match="206 Partial Content"):
            audit_remote_safetensors(f"http://127.0.0.1:{port}/model.safetensors")
    finally:
        server.shutdown()
        server.server_close()


def test_remote_zero_eligible_tensors_returns_unsupported() -> None:
    w = np.full((64, 64), 0x12345678, dtype="<u4")
    header = {"layer.weight": {"dtype": "U32", "shape": [64, 64], "data_offsets": [0, w.nbytes]}}
    hb = json.dumps(header, separators=(",", ":")).encode("utf-8")
    blob = struct.pack("<Q", len(hb)) + hb + w.tobytes()

    _RangeHandler.files = {"/u32only.safetensors": blob}
    server = ThreadingHTTPServer(("127.0.0.1", 0), _RangeHandler)
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        res = audit_remote_safetensors(f"http://127.0.0.1:{port}/u32only.safetensors")
        assert res["status"] == "UNSUPPORTED"
        assert res["coverage"] == "NONE"
        assert res["summary"]["scanned_tensors"] == 0
    finally:
        server.shutdown()
        server.server_close()


def test_remote_bad_content_range_coordinates_rejected() -> None:
    blob = _build_st_bytes(inject_nan=False)

    class _BadRangeHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802
            chunk = blob[0:8]
            self.send_response(206)
            # Lies about byte range coordinates (reports 1-8 instead of 0-7)
            self.send_header("Content-Range", f"bytes 1-8/{len(blob)}")
            self.send_header("Content-Length", str(len(chunk)))
            self.end_headers()
            self.wfile.write(chunk)

        def log_message(self, fmt: str, *args: object) -> None:
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), _BadRangeHandler)
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        with pytest.raises(RuntimeError, match="Mismatched Content-Range"):
            audit_remote_safetensors(f"http://127.0.0.1:{port}/model.safetensors")
    finally:
        server.shutdown()
        server.server_close()


def test_remote_fail_on_zero_scales_propagates() -> None:
    w = np.full((64, 64), 0x12345678, dtype="<u4")
    s = np.full((64, 1), 0x3F80, dtype="<u2")
    s[0, 0] = 0x0000  # exact zero scale
    b = np.full((64, 1), 0xBF80, dtype="<u2")
    payload = bytearray()
    header: dict[str, object] = {}
    for name, dtype, shape, raw in (
        ("l.weight", "U32", [64, 64], w.tobytes()),
        ("l.scales", "BF16", [64, 1], s.tobytes()),
        ("l.biases", "BF16", [64, 1], b.tobytes()),
    ):
        lo = len(payload)
        payload.extend(raw)
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [lo, len(payload)]}
    hb = json.dumps(header, separators=(",", ":")).encode("utf-8")
    blob = struct.pack("<Q", len(hb)) + hb + bytes(payload)

    _RangeHandler.files = {"/zscale.safetensors": blob}
    server = ThreadingHTTPServer(("127.0.0.1", 0), _RangeHandler)
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        res_warn = audit_weights(f"http://127.0.0.1:{port}/zscale.safetensors", fail_on_zero_scales=False)
        assert res_warn["status"] == "WARN"
        res_fail = audit_weights(f"http://127.0.0.1:{port}/zscale.safetensors", fail_on_zero_scales=True)
        assert res_fail["status"] == "FAIL"
    finally:
        server.shutdown()
        server.server_close()


def test_remote_scopes_hf_token_and_reports_etag_object_identity(monkeypatch: pytest.MonkeyPatch) -> None:
    blob = _build_st_bytes(inject_nan=False)
    seen_auth: list[str | None] = []

    class _AuthCheckHandler(BaseHTTPRequestHandler):
        send_etag: bool = False

        def do_GET(self) -> None:  # noqa: N802
            seen_auth.append(self.headers.get("Authorization"))
            rng = self.headers.get("Range", "")
            lo_s, hi_s = rng[len("bytes=") :].split("-", 1)
            lo, hi = int(lo_s), int(hi_s)
            chunk = blob[lo : hi + 1]
            self.send_response(206)
            if self.send_etag:
                self.send_header("ETag", '"sha256-fixed"')
            self.send_header("Content-Range", f"bytes {lo}-{hi}/{len(blob)}")
            self.send_header("Content-Length", str(len(chunk)))
            self.end_headers()
            self.wfile.write(chunk)

        def log_message(self, fmt: str, *args: object) -> None:
            return

    monkeypatch.setenv("HF_TOKEN", "dummy-token-should-not-leak-to-localhost")
    server = ThreadingHTTPServer(("127.0.0.1", 0), _AuthCheckHandler)
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        _AuthCheckHandler.send_etag = False
        res_no_etag = audit_remote_safetensors(f"http://127.0.0.1:{port}/model.safetensors")
        # HF_TOKEN env var must NOT be sent to arbitrary non-HF HTTP hosts!
        assert all(a is None for a in seen_auth)
        assert res_no_etag["object_identity_verified"] is False
        assert any("object identity across HTTP 206 requests could not be verified" in r for r in res_no_etag["reasons"])

        _AuthCheckHandler.send_etag = True
        res_with_etag = audit_remote_safetensors(f"http://127.0.0.1:{port}/model.safetensors")
        assert res_with_etag["object_identity_verified"] is True
    finally:
        server.shutdown()
        server.server_close()


def test_remote_cross_origin_redirect_strips_auth_and_unknown_total_unverified() -> None:
    blob = _build_st_bytes(inject_nan=False)
    target_seen_auth: list[str | None] = []

    class _TargetHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802
            target_seen_auth.append(self.headers.get("Authorization"))
            rng = self.headers.get("Range", "")
            lo_s, hi_s = rng[len("bytes=") :].split("-", 1)
            lo, hi = int(lo_s), int(hi_s)
            chunk = blob[lo : hi + 1]
            self.send_response(206)
            self.send_header("ETag", '"same-etag"')
            # Unknown total length '*' must yield object_identity_verified=False
            self.send_header("Content-Range", f"bytes {lo}-{hi}/*")
            self.send_header("Content-Length", str(len(chunk)))
            self.end_headers()
            self.wfile.write(chunk)

        def log_message(self, fmt: str, *args: object) -> None:
            return

    target_srv = ThreadingHTTPServer(("127.0.0.1", 0), _TargetHandler)
    target_port = target_srv.server_address[1]
    t_target = threading.Thread(target=target_srv.serve_forever, daemon=True)
    t_target.start()

    class _RedirectHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802
            self.send_response(302)
            self.send_header("Location", f"http://127.0.0.1:{target_port}/target.safetensors")
            self.end_headers()

        def log_message(self, fmt: str, *args: object) -> None:
            return

    redir_srv = ThreadingHTTPServer(("127.0.0.1", 0), _RedirectHandler)
    redir_port = redir_srv.server_address[1]
    t_redir = threading.Thread(target=redir_srv.serve_forever, daemon=True)
    t_redir.start()
    try:
        res = audit_remote_safetensors(
            f"http://127.0.0.1:{redir_port}/start.safetensors",
            token="explicit-secret-must-be-stripped-on-cross-origin-redirect",
        )
        assert res["status"] == "PASS_PARTIAL"
        assert target_seen_auth and all(a is None for a in target_seen_auth)
        assert res["object_identity_verified"] is False
    finally:
        redir_srv.shutdown()
        redir_srv.server_close()
        target_srv.shutdown()
        target_srv.server_close()


def test_remote_separates_zero_and_subnormal_scale_tensor_counts() -> None:
    s_zero = np.array([[0x0000], [0x3F80]], dtype="<u2")
    s_sub = np.array([[0x0001], [0x3F80]], dtype="<u2")
    payload = bytearray()
    header: dict[str, object] = {}
    for name, raw in (("a.scales", s_zero.tobytes()), ("b.scales", s_sub.tobytes())):
        lo = len(payload)
        payload.extend(raw)
        header[name] = {"dtype": "BF16", "shape": [2, 1], "data_offsets": [lo, len(payload)]}
    hb = json.dumps(header, separators=(",", ":")).encode("utf-8")
    blob = struct.pack("<Q", len(hb)) + hb + bytes(payload)

    _RangeHandler.files = {"/split.safetensors": blob}
    server = ThreadingHTTPServer(("127.0.0.1", 0), _RangeHandler)
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        res = audit_remote_safetensors(f"http://127.0.0.1:{port}/split.safetensors")
        assert res["status"] == "WARN"
        assert res["summary"]["zero_scale_tensors"] == 1
        assert res["summary"]["subnormal_scale_tensors"] == 1
        assert list(res["zero_scale_detail"]) == ["a.scales"]
        assert list(res["subnormal_scale_detail"]) == ["b.scales"]
        assert any("1 exact-zero scale(s) across 1 remote tensor(s)" in r for r in res["reasons"])
        assert any("1 subnormal scale(s) across 1 remote tensor(s)" in r for r in res["reasons"])
    finally:
        server.shutdown()
        server.server_close()


def test_remote_scans_fp8_and_e8m0_scales_without_downloading_large_fp8_weights() -> None:
    # Large F8_E4M3 weight matrix (256 KB > 65_536 elems) skipped in scales_and_norms_only mode,
    # while F8_E8M0 weight_scale (256 bytes) and F8_E5M2 small scale are fetched and audited via HTTP 206.
    big_w = bytes([0x38] * 262_144)
    e8m0_bad = bytes([0x7F] * 255 + [0xFF])
    e5m2_bad = bytes([0x3C, 0x7C, 0xFC, 0x7E])
    payload = bytearray()
    header: dict[str, object] = {}
    for name, dtype, shape, raw in (
        ("layer.weight", "F8_E4M3", [512, 512], big_w),
        ("layer.weight_scale", "F8_E8M0", [256], e8m0_bad),
        ("layer.input_scale", "F8_E5M2", [4], e5m2_bad),
    ):
        lo = len(payload)
        payload.extend(raw)
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [lo, len(payload)]}
    hb = json.dumps(header, separators=(",", ":")).encode("utf-8")
    blob = struct.pack("<Q", len(hb)) + hb + bytes(payload)

    _RangeHandler.files = {"/fp8.safetensors": blob}
    server = ThreadingHTTPServer(("127.0.0.1", 0), _RangeHandler)
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        res = audit_remote_safetensors(f"http://127.0.0.1:{port}/fp8.safetensors")
        assert res["status"] == "FAIL"
        assert res["summary"]["scanned_tensors"] == 2
        assert res["summary"]["skipped_large_float_tensors"] == 1
        assert res["summary"]["downloaded_fraction"] < 0.05
        assert res["summary"]["nonfinite_total"] == 4  # 1 E8M0 NaN + 1 E5M2 NaN + 1 +Inf + 1 -Inf
        assert res["summary"]["nan_total"] == 2
        assert res["summary"]["pos_inf_total"] == 1
        assert res["summary"]["neg_inf_total"] == 1
    finally:
        server.shutdown()
        server.server_close()


def test_remote_recognizes_weight_scale_2_as_scale_tensor() -> None:
    s2 = struct.pack("<f", 0.0)
    header = {"layer.weight_scale_2": {"dtype": "F32", "shape": [], "data_offsets": [0, 4]}}
    hb = json.dumps(header, separators=(",", ":")).encode("utf-8")
    blob = struct.pack("<Q", len(hb)) + hb + s2

    _RangeHandler.files = {"/scale2.safetensors": blob}
    server = ThreadingHTTPServer(("127.0.0.1", 0), _RangeHandler)
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        res = audit_remote_safetensors(f"http://127.0.0.1:{port}/scale2.safetensors")
        assert res["status"] == "WARN"
        assert res["summary"]["scale_elements"] == 1
        assert res["summary"]["zero_scales"] == 1
        assert list(res["zero_scale_detail"]) == ["layer.weight_scale_2"]
    finally:
        server.shutdown()
        server.server_close()


def _make_raw_st(tensors: dict[str, tuple[str, list[int], bytes]], metadata: dict[str, str] | None = None) -> bytes:
    header: dict[str, object] = {}
    if metadata is not None:
        header["__metadata__"] = metadata
    payload = bytearray()
    for name, (dtype, shape, raw) in tensors.items():
        lo = len(payload)
        payload.extend(raw)
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [lo, len(payload)]}
    hb = json.dumps(header, separators=(",", ":")).encode("utf-8")
    return struct.pack("<Q", len(hb)) + hb + bytes(payload)


class _RepoRangeHandler(BaseHTTPRequestHandler):
    files: dict[str, bytes] = {}
    requested_paths: list[str] = []

    def do_GET(self) -> None:  # noqa: N802
        self.requested_paths.append(self.path)
        data = self.files.get(self.path)
        if data is None:
            self.send_response(404)
            self.end_headers()
            return
        rng = self.headers.get("Range")
        if rng and rng.startswith("bytes="):
            lo_s, hi_s = rng[len("bytes=") :].split("-", 1)
            lo = int(lo_s)
            hi = int(hi_s) if hi_s else len(data) - 1
            chunk = data[lo : hi + 1]
            self.send_response(206)
            self.send_header("ETag", f'"etag-{len(data)}"')
            self.send_header("Content-Range", f"bytes {lo}-{hi}/{len(data)}")
            self.send_header("Content-Length", str(len(chunk)))
            self.end_headers()
            self.wfile.write(chunk)
        else:
            self.send_response(200)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    def log_message(self, fmt: str, *args: object) -> None:
        return


def test_remote_multishard_index_traversal_mxfp4_nvfp4_and_tied_head(monkeypatch: pytest.MonkeyPatch) -> None:
    import quantcheck.remote as remote_mod

    big_u8 = bytes([0xAA] * 131_072)
    s1 = _make_raw_st(
        {
            "model.layers.0.mlp.experts.down_proj_blocks": ("U8", [131_072], big_u8),
            "model.layers.0.mlp.experts.down_proj_scales": ("U8", [4], bytes([0x7F, 0x80, 0x7A, 0x81])),
        }
    )
    s2 = _make_raw_st(
        {
            "model.layers.1.mlp.experts.gate_up_proj_blocks": ("U8", [131_072], big_u8),
            "model.layers.1.mlp.experts.gate_up_proj_scales": ("U8", [4], bytes([0x7F, 0xFF, 0x00, 0x80])),
            "lm_head.weight": ("BF16", [4], struct.pack("<4H", 0x3F80, 0x3F80, 0x3F80, 0x3F80)),
        }
    )
    index_json = json.dumps(
        {
            "weight_map": {
                "model.layers.1.mlp.experts.gate_up_proj_blocks": "model-00002-of-00002.safetensors",
                "model.layers.1.mlp.experts.gate_up_proj_scales": "model-00002-of-00002.safetensors",
                "lm_head.weight": "model-00002-of-00002.safetensors",
                "model.layers.0.mlp.experts.down_proj_blocks": "model-00001-of-00002.safetensors",
                "model.layers.0.mlp.experts.down_proj_scales": "model-00001-of-00002.safetensors",
            }
        }
    ).encode("utf-8")
    cfg_json = json.dumps(
        {
            "tie_word_embeddings": True,
            "quantization_config": {"quant_method": "mxfp4"},
        }
    ).encode("utf-8")

    # NVFP4 repo with negative UE4M3 sign bit
    nv_s1 = _make_raw_st(
        {
            "layer.weight": ("U8", [131_072], big_u8),
            "layer.weight_scale": ("F8_E4M3", [4], bytes([0x38, 0x90, 0x38, 0x38])),
            "layer.weight_global_scale": ("F32", [1], struct.pack("<f", 2.0)),
        }
    )
    nv_cfg = json.dumps(
        {
            "quantization_config": {
                "quant_method": "compressed-tensors",
                "config_groups": {
                    "group_0": {
                        "format": "nvfp4-pack-quantized",
                        "weights": {"type": "float", "num_bits": 4, "group_size": 16},
                    }
                },
            }
        }
    ).encode("utf-8")

    _RepoRangeHandler.requested_paths = []
    _RepoRangeHandler.files = {
        "/org/mxfp4-repo/resolve/deadbeef/config.json": cfg_json,
        "/org/mxfp4-repo/resolve/deadbeef/model.safetensors.index.json": index_json,
        "/org/mxfp4-repo/resolve/deadbeef/model-00001-of-00002.safetensors": s1,
        "/org/mxfp4-repo/resolve/deadbeef/model-00002-of-00002.safetensors": s2,
        # Single-file fallback repo (no index.json) with NVFP4 config
        "/org/nvfp4-single/resolve/cafe1234/config.json": nv_cfg,
        "/org/nvfp4-single/resolve/cafe1234/model.safetensors": nv_s1,
        # Explicit subpath single file that still loads repo-root config.json
        "/org/nvfp4-single/resolve/cafe1234/sub/custom.safetensors": nv_s1,
    }
    server = ThreadingHTTPServer(("127.0.0.1", 0), _RepoRangeHandler)
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    monkeypatch.setattr(remote_mod, "_HF_BASE_URL", f"http://127.0.0.1:{port}")
    try:
        res = audit_remote_safetensors("hf://org/mxfp4-repo@deadbeef", workers=2)
        assert res["format"] == "safetensors_remote"
        assert res["status"] == "FAIL"
        assert res["index_verified"] is True
        assert res["object_identity_verified"] is True
        assert [s["file"] for s in res["shards"]] == [
            "model-00001-of-00002.safetensors",
            "model-00002-of-00002.safetensors",
        ]
        assert res["summary"]["inferred_scale_formats"] == {"U8": "F8_E8M0"}
        assert res["summary"]["nan_total"] == 1
        assert res["summary"]["subnormal_scales"] == 1
        assert res["summary"]["has_lm_head_tensor"] is True
        assert res["summary"]["tie_word_embeddings"] is True
        assert res["summary"]["downloaded_fraction"] < 0.05
        assert any("tie_word_embeddings=true" in r for r in res["reasons"])

        # Fallback to model.safetensors when index.json is 404 + NVFP4 UE4M3 sign bit FAIL
        nv_res = audit_remote_safetensors("hf://org/nvfp4-single@cafe1234", workers=2)
        assert nv_res["status"] == "FAIL"
        assert nv_res["index_verified"] is False
        assert nv_res["summary"]["invalid_scales"] == 1
        assert nv_res["summary"]["inferred_scale_formats"] == {"F8_E4M3": "UE4M3"}
        assert "layer.weight_scale" in nv_res["invalid_scale_detail"]

        # Explicit file URI also loads repo-root config.json for NVFP4 UE4M3 detection
        nv_sub = audit_remote_safetensors("hf://org/nvfp4-single/sub/custom.safetensors@cafe1234")
        assert nv_sub["status"] == "FAIL"
        assert nv_sub["summary"]["invalid_scales"] == 1
    finally:
        server.shutdown()
        server.server_close()


def test_remote_index_rejects_path_traversal_duplicates_and_missing_shards(monkeypatch: pytest.MonkeyPatch) -> None:
    import quantcheck.remote as remote_mod

    s1 = _make_raw_st({"dup.scales": ("BF16", [2], struct.pack("<2H", 0x3F80, 0x3F80))})
    s2 = _make_raw_st({"dup.scales": ("BF16", [2], struct.pack("<2H", 0x3F80, 0x3F80))})

    bad_indices = [
        {"weight_map": {"a": "../escape.safetensors"}},
        {"weight_map": {"a": "/abs/model.safetensors"}},
        {"weight_map": {"a": "sub\\win.safetensors"}},
        {"weight_map": {"a": "https://evil.example/a.safetensors"}},
    ]

    _RepoRangeHandler.requested_paths = []
    _RepoRangeHandler.files = {
        "/org/dup/resolve/main/model.safetensors.index.json": json.dumps(
            {"weight_map": {"dup.scales": "a.safetensors", "other.scales": "b.safetensors"}}
        ).encode(),
        "/org/dup/resolve/main/a.safetensors": s1,
        "/org/dup/resolve/main/b.safetensors": s2,
        "/org/missing/resolve/main/model.safetensors.index.json": json.dumps(
            {"weight_map": {"dup.scales": "a.safetensors", "m.scales": "missing.safetensors"}}
        ).encode(),
        "/org/missing/resolve/main/a.safetensors": s1,
    }
    for i, idx_obj in enumerate(bad_indices):
        _RepoRangeHandler.files[f"/org/trav{i}/resolve/main/model.safetensors.index.json"] = json.dumps(idx_obj).encode()

    server = ThreadingHTTPServer(("127.0.0.1", 0), _RepoRangeHandler)
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    monkeypatch.setattr(remote_mod, "_HF_BASE_URL", f"http://127.0.0.1:{port}")
    try:
        # Path traversal must raise ValueError BEFORE attempting any shard download
        for i in range(len(bad_indices)):
            before = len(_RepoRangeHandler.requested_paths)
            with pytest.raises(ValueError):
                audit_remote_safetensors(f"hf://org/trav{i}@main")
            added = _RepoRangeHandler.requested_paths[before:]
            assert all(not p.endswith(".safetensors") for p in added)

        # Duplicate tensor key across shards fails and marks index_verified=False
        dup_res = audit_remote_safetensors("hf://org/dup@main", workers=2)
        assert dup_res["status"] == "FAIL"
        assert dup_res["index_verified"] is False
        assert any("duplicate tensor key across shards" in e for e in dup_res["layout_errors"])

        # Missing shard listed in index fails cleanly with index_verified=False
        miss_res = audit_remote_safetensors("hf://org/missing@main", workers=2)
        assert miss_res["status"] == "FAIL"
        assert miss_res["index_verified"] is False
        assert any("missing shard" in e for e in miss_res["layout_errors"])
    finally:
        server.shutdown()
        server.server_close()


def test_remote_rejects_header_len_exceeding_total_size_before_second_fetch() -> None:
    # 64-byte file whose 8-byte header length claims 1024 bytes (> total_size)
    corrupt_blob = struct.pack("<Q", 1024) + b"x" * 56
    _RepoRangeHandler.requested_paths = []
    _RepoRangeHandler.files = {"/bad_hdr.safetensors": corrupt_blob}
    server = ThreadingHTTPServer(("127.0.0.1", 0), _RepoRangeHandler)
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        with pytest.raises(ValueError, match="exceeds remote file size"):
            audit_remote_safetensors(f"http://127.0.0.1:{port}/bad_hdr.safetensors")
        assert len(_RepoRangeHandler.requested_paths) == 1
    finally:
        server.shutdown()
        server.server_close()


def test_remote_multishard_reports_secondary_findings_alongside_layout_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    import quantcheck.remote as remote_mod

    s1 = _make_raw_st(
        {
            "layer.weight_scale": ("F8_E4M3", [4], bytes([0x38, 0x7F, 0x90, 0x38])),  # 1 NaN + 1 invalid NVFP4 sign bit
            "lm_head.weight": ("BF16", [2], struct.pack("<2H", 0x3F80, 0x3F80)),
        }
    )
    cfg = json.dumps(
        {
            "tie_word_embeddings": True,
            "quantization_config": {"quant_method": "nvfp4"},
        }
    ).encode("utf-8")
    idx = json.dumps(
        {
            "weight_map": {
                "layer.weight_scale": "shard1.safetensors",
                "lm_head.weight": "shard1.safetensors",
                "other.scales": "missing_shard2.safetensors",
            }
        }
    ).encode("utf-8")

    _RepoRangeHandler.requested_paths = []
    _RepoRangeHandler.files = {
        "/org/combo/resolve/main/config.json": cfg,
        "/org/combo/resolve/main/model.safetensors.index.json": idx,
        "/org/combo/resolve/main/shard1.safetensors": s1,
    }
    server = ThreadingHTTPServer(("127.0.0.1", 0), _RepoRangeHandler)
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    monkeypatch.setattr(remote_mod, "_HF_BASE_URL", f"http://127.0.0.1:{port}")
    try:
        res = audit_remote_safetensors("hf://org/combo@main", workers=2)
        assert res["status"] == "FAIL"
        assert res["index_verified"] is False
        reasons_joined = "\n".join(res["reasons"])
        assert "layout/index error(s)" in reasons_joined
        assert "nonfinite value(s)" in reasons_joined
        assert "invalid NVFP4 unsigned UE4M3" in reasons_joined
        assert "tie_word_embeddings=true" in reasons_joined
    finally:
        server.shutdown()
        server.server_close()


