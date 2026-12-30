"""Partial-download HTTP Range-request scanner for remote single-shard safetensors files."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import struct
import urllib.error
import urllib.parse
import urllib.request
from typing import Any

import numpy as np

from .weights import DTYPE_WIDTH, _is_scale_tensor_name, _scan_float_bytes

_MAX_HEADER_BYTES = 128 * 1024 * 1024
_CONTENT_RANGE_RE = re.compile(r"^bytes\s+(\d+)-(\d+)/(\d+|\*)$")


def _is_trusted_hf_https_url(url: str) -> bool:
    parsed = urllib.parse.urlsplit(url)
    host = (parsed.hostname or "").lower()
    return parsed.scheme == "https" and (
        host == "huggingface.co" or host.endswith(".huggingface.co") or host.endswith(".hf.co")
    )


class _CrossOriginSafeRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Strip Authorization headers whenever a redirect crosses scheme/host/port origin."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):  # type: ignore[override]
        new_req = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new_req is None:
            return None
        old_p = urllib.parse.urlsplit(req.full_url)
        new_p = urllib.parse.urlsplit(new_req.full_url)
        if (old_p.scheme, old_p.hostname, old_p.port) != (new_p.scheme, new_p.hostname, new_p.port):
            for key in list(new_req.headers.keys()):
                if key.lower() == "authorization":
                    del new_req.headers[key]
            for key in list(new_req.unredirected_hdrs.keys()):
                if key.lower() == "authorization":
                    del new_req.unredirected_hdrs[key]
        return new_req


_SAFE_OPENER = urllib.request.build_opener(_CrossOriginSafeRedirectHandler())


def _load_json_reject_dupes(raw: bytes) -> dict[str, Any]:
    def _hook(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for k, v in pairs:
            if k in out:
                raise ValueError(f"Duplicate JSON key in safetensors header: {k!r}")
            out[k] = v
        return out

    obj = json.loads(raw.decode("utf-8"), object_pairs_hook=_hook)
    if not isinstance(obj, dict):
        raise ValueError("Safetensors header must be a JSON object")
    return obj


def resolve_hf_safetensors_url(uri: str) -> str:
    """Resolve `hf://org/repo[@rev][/file]` or `hf://org/repo[/file][@rev]` to a single-file resolve URL."""
    if uri.startswith(("http://", "https://")):
        return uri
    if not uri.startswith("hf://"):
        raise ValueError(f"Expected hf:// or http(s):// URI, got: {uri}")
    body = uri[len("hf://") :]
    parts = [p for p in body.split("/") if p]
    if len(parts) < 2:
        raise ValueError(f"Invalid hf:// URI (need org/repo): {uri}")
    org = parts[0]
    repo_seg = parts[1]
    rev = "main"
    if "@" in repo_seg:
        repo, rev = repo_seg.split("@", 1)
        rest = parts[2:]
    else:
        repo = repo_seg
        rest = list(parts[2:])
        if rest and "@" in rest[-1]:
            rest[-1], rev = rest[-1].rsplit("@", 1)
    filename = "/".join(rest) if rest else "model.safetensors"
    return f"https://huggingface.co/{org}/{repo}/resolve/{rev}/{filename}"


def _fetch_range(
    url: str,
    start: int,
    end_inclusive: int,
    headers: dict[str, str] | None = None,
    *,
    expected_total_size: int | None = None,
    expected_etag: str | None = None,
) -> tuple[bytes, int | None, str | None]:
    if start < 0 or end_inclusive < start:
        raise ValueError(f"Invalid byte range [{start}, {end_inclusive}]")
    req_headers = {"Range": f"bytes={start}-{end_inclusive}"}
    if headers:
        req_headers.update(headers)
    req = urllib.request.Request(url, headers=req_headers)
    expected_len = end_inclusive - start + 1
    with _SAFE_OPENER.open(req, timeout=30) as resp:
        status = getattr(resp, "status", resp.getcode())
        if status != 206:
            raise RuntimeError(
                f"Remote server returned HTTP {status} instead of 206 Partial Content for "
                f"Range bytes={start}-{end_inclusive}; refusing full-file download"
            )
        cr = resp.headers.get("Content-Range")
        if not cr:
            raise RuntimeError(
                f"Missing Content-Range header in HTTP 206 response for bytes={start}-{end_inclusive}"
            )
        m = _CONTENT_RANGE_RE.match(cr.strip())
        if not m:
            raise RuntimeError(f"Malformed Content-Range header: {cr!r}")
        got_start, got_end, total_str = int(m.group(1)), int(m.group(2)), m.group(3)
        if got_start != start or got_end != end_inclusive:
            raise RuntimeError(
                f"Mismatched Content-Range coordinates: requested {start}-{end_inclusive}, got {got_start}-{got_end}"
            )
        total_size = int(total_str) if total_str.isdigit() else None
        if expected_total_size is not None and total_size is not None and total_size != expected_total_size:
            raise RuntimeError(
                f"Remote file size changed mid-scan: {expected_total_size} -> {total_size}"
            )
        etag = resp.headers.get("ETag")
        if expected_etag is not None and etag is not None and etag != expected_etag:
            raise RuntimeError(f"Remote ETag changed mid-scan: {expected_etag!r} -> {etag!r}")

        data = resp.read(expected_len + 1)
        if len(data) != expected_len:
            raise RuntimeError(
                f"Short or oversized HTTP 206 range response: expected {expected_len} bytes, got {len(data)}"
            )
        return data, total_size, etag


def _validate_remote_layout(
    header: dict[str, Any],
    data_offset: int,
    total_file_bytes: int | None,
) -> list[str]:
    """Validate safetensors header layout, shapes, non-negative bounds, and contiguous spans."""
    errors: list[str] = []
    entries: list[tuple[int, int, str, dict[str, Any]]] = []
    for name, spec in header.items():
        if not isinstance(spec, dict):
            errors.append(f"{name}: tensor spec is not an object")
            continue
        shape = spec.get("shape")
        offsets = spec.get("data_offsets")
        dtype = spec.get("dtype")
        if not isinstance(shape, list) or not all(isinstance(d, int) and d >= 0 for d in shape):
            errors.append(f"{name}: invalid shape {shape!r}")
            continue
        if (
            not isinstance(offsets, list)
            or len(offsets) != 2
            or not all(isinstance(x, int) and x >= 0 for x in offsets)
        ):
            errors.append(f"{name}: invalid data_offsets {offsets!r}")
            continue
        lo, hi = offsets
        if hi < lo:
            errors.append(f"{name}: negative span [{lo}, {hi})")
            continue
        if dtype in DTYPE_WIDTH:
            expected = math.prod(shape) * DTYPE_WIDTH[dtype]
            if (hi - lo) != expected:
                errors.append(f"{name}: span length {hi - lo} != expected {expected} for {dtype}{shape}")
        entries.append((lo, hi, name, spec))

    cursor = 0
    for lo, hi, name, _spec in sorted(entries, key=lambda x: (x[0], x[1])):
        if lo != cursor:
            errors.append(f"{name}: non-contiguous or overlapping span [{lo}, {hi}) expected start {cursor}")
        cursor = max(cursor, hi)

    if total_file_bytes is not None:
        payload_bytes = total_file_bytes - data_offset
        if payload_bytes < 0:
            errors.append(f"header data_offset {data_offset} exceeds total_file_bytes {total_file_bytes}")
        elif cursor != payload_bytes:
            errors.append(f"payload span ends at {cursor}, remote file payload is {payload_bytes}")
    return errors


def _coalesce_spans(
    spans: list[tuple[int, int, str, dict[str, Any]]],
    max_gap: int = 65_536,
    max_chunk: int = 8 * 1024 * 1024,
) -> list[tuple[int, int, list[tuple[int, int, str, dict[str, Any]]]]]:
    """Merge nearby byte ranges to reduce HTTP round-trips without downloading packed weight bodies."""
    if not spans:
        return []
    ordered = sorted(spans, key=lambda x: x[0])
    groups: list[tuple[int, int, list[tuple[int, int, str, dict[str, Any]]]]] = []
    g_lo, g_hi, cur = ordered[0][0], ordered[0][1], [ordered[0]]
    for item in ordered[1:]:
        lo, hi = item[0], item[1]
        if (lo - g_hi) <= max_gap and (max(g_hi, hi) - g_lo) <= max_chunk:
            g_hi = max(g_hi, hi)
            cur.append(item)
        else:
            groups.append((g_lo, g_hi, cur))
            g_lo, g_hi, cur = lo, hi, [item]
    groups.append((g_lo, g_hi, cur))
    return groups


def audit_remote_safetensors(
    uri: str,
    *,
    token: str | None = None,
    scales_and_norms_only: bool = True,
    fail_on_zero_scales: bool = False,
) -> dict[str, Any]:
    """Partial-download HTTP 206 Range audit of a single remote safetensors file."""
    url = resolve_hf_safetensors_url(uri)
    # Only auto-attach HF_TOKEN env vars to trusted Hugging Face HTTPS hosts; arbitrary URLs stay unauthenticated unless explicit token is passed.
    if token is not None:
        effective_token = token
    elif _is_trusted_hf_https_url(url):
        effective_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    else:
        effective_token = None
    headers = {"Authorization": f"Bearer {effective_token}"} if effective_token else {}

    bytes_downloaded = 0
    requests_made = 0
    etags_seen: list[str | None] = []
    sizes_seen: list[int | None] = []

    try:
        len_bytes, total_size, etag = _fetch_range(url, 0, 7, headers=headers)
    except urllib.error.HTTPError as exc:
        if exc.code == 404 and url.endswith("/model.safetensors"):
            raise RuntimeError(
                f"HTTP 404 at {url}. Remote scanner currently inspects single safetensors files; "
                "for sharded repos specify an explicit shard path like hf://org/repo/model-00001-of-00004.safetensors@<sha>"
            ) from exc
        raise
    etags_seen.append(etag)
    sizes_seen.append(total_size)
    bytes_downloaded += len(len_bytes)
    requests_made += 1
    header_len = struct.unpack("<Q", len_bytes)[0]
    if header_len == 0 or header_len > _MAX_HEADER_BYTES:
        raise ValueError(f"Invalid safetensors header length {header_len} at {url}")

    raw_header, total_size2, etag2 = _fetch_range(
        url,
        8,
        8 + header_len - 1,
        headers=headers,
        expected_total_size=total_size,
        expected_etag=etag,
    )
    etags_seen.append(etag2)
    sizes_seen.append(total_size2)
    bytes_downloaded += len(raw_header)
    requests_made += 1
    total_file_bytes = total_size2 if total_size2 is not None else total_size
    active_etag = etag2 or etag
    data_offset = 8 + header_len

    header = _load_json_reject_dupes(raw_header)
    metadata = header.pop("__metadata__", {})
    layout_errors = _validate_remote_layout(header, data_offset, total_file_bytes)

    target_spans: list[tuple[int, int, str, dict[str, Any]]] = []
    skipped_nonfloat = 0
    skipped_large_float = 0
    empty_float_tensors = 0

    if not layout_errors:
        for name, spec in header.items():
            dtype = spec["dtype"]
            if dtype not in ("BF16", "F16", "F32", "F64"):
                skipped_nonfloat += 1
                continue
            if scales_and_norms_only and not (
                _is_scale_tensor_name(name)
                or name.endswith(".biases")
                or "norm" in name
                or math.prod(spec["shape"]) <= 65_536
            ):
                skipped_large_float += 1
                continue
            lo, hi = spec["data_offsets"]
            if hi == lo:
                empty_float_tensors += 1
                continue
            target_spans.append((data_offset + lo, data_offset + hi, name, spec))

    groups = _coalesce_spans(target_spans)
    nonfinite_detail: dict[str, dict[str, int]] = {}
    zero_scale_detail: dict[str, dict[str, int]] = {}
    subnormal_scale_detail: dict[str, dict[str, int]] = {}
    total_nonfinite = total_nan = total_pos_inf = total_neg_inf = 0
    total_zero_scales = total_subnormal_scales = total_scale_elements = 0

    for g_lo, g_hi, items in groups:
        chunk, g_total, g_etag = _fetch_range(
            url,
            g_lo,
            g_hi - 1,
            headers=headers,
            expected_total_size=total_file_bytes,
            expected_etag=active_etag,
        )
        etags_seen.append(g_etag)
        sizes_seen.append(g_total)
        bytes_downloaded += len(chunk)
        requests_made += 1
        arr_u8 = np.frombuffer(chunk, dtype=np.uint8)
        for abs_lo, abs_hi, name, spec in items:
            buf = arr_u8[abs_lo - g_lo : abs_hi - g_lo]
            is_scale = _is_scale_tensor_name(name)
            st = _scan_float_bytes(buf, spec["dtype"], is_scale=is_scale)
            if st["nonfinite"] > 0:
                nonfinite_detail[name] = {
                    "nonfinite": st["nonfinite"],
                    "nan": st["nan"],
                    "pos_inf": st["pos_inf"],
                    "neg_inf": st["neg_inf"],
                    "size": math.prod(spec["shape"]),
                }
                total_nonfinite += st["nonfinite"]
                total_nan += st["nan"]
                total_pos_inf += st["pos_inf"]
                total_neg_inf += st["neg_inf"]
            if is_scale:
                n_elem = math.prod(spec["shape"])
                total_scale_elements += n_elem
                if st["zero"] > 0:
                    zero_scale_detail[name] = {
                        "zero": st["zero"],
                        "size": n_elem,
                    }
                    total_zero_scales += st["zero"]
                if st["subnormal"] > 0:
                    subnormal_scale_detail[name] = {
                        "subnormal": st["subnormal"],
                        "size": n_elem,
                    }
                    total_subnormal_scales += st["subnormal"]

    reasons: list[str] = []
    if layout_errors:
        status = "FAIL"
        reasons.append(f"{len(layout_errors)} remote safetensors layout error(s)")
    elif len(target_spans) == 0:
        status = "UNSUPPORTED"
        reasons.append("0 eligible float tensors found to inspect in remote safetensors header")
    else:
        status = "PASS_PARTIAL"
        if total_nonfinite > 0:
            status = "FAIL"
            reasons.append(
                f"{total_nonfinite:,} nonfinite value(s) across {len(nonfinite_detail)} remote tensor(s) "
                f"(nan={total_nan:,}, +inf={total_pos_inf:,}, -inf={total_neg_inf:,})"
            )
        if total_zero_scales > 0:
            if fail_on_zero_scales:
                status = "FAIL"
            elif status == "PASS_PARTIAL":
                status = "WARN"
            reasons.append(
                f"{total_zero_scales:,} exact-zero scale(s) across {len(zero_scale_detail)} remote tensor(s)"
            )
        if total_subnormal_scales > 0:
            if status == "PASS_PARTIAL":
                status = "WARN"
            reasons.append(
                f"{total_subnormal_scales:,} subnormal scale(s) across {len(subnormal_scale_detail)} remote tensor(s)"
            )
        reasons.append(
            "partial coverage: single-file HTTP 206 Range scan inspects eligible float scales/biases/norms only; "
            "packed weight bodies and large non-scale float tensors were skipped"
        )

    object_identity_verified = bool(
        etags_seen
        and all(e is not None and e == etags_seen[0] for e in etags_seen)
        and all(sz is not None and sz == sizes_seen[0] for sz in sizes_seen)
    )
    if not object_identity_verified and status in ("PASS_PARTIAL", "WARN"):
        reasons.append(
            "object identity across HTTP 206 requests could not be verified "
            "(server omitted ETag or Content-Range total length on one or more responses)"
        )

    frac = (bytes_downloaded / total_file_bytes) if total_file_bytes else None
    return {
        "gate": "weights",
        "format": "safetensors_remote",
        "experimental": True,
        "coverage": "NONE" if len(target_spans) == 0 else "PARTIAL_SCALES_AND_NORMS_ONLY",
        "status": status,
        "target": uri,
        "resolved_url": url,
        "etag": active_etag,
        "object_identity_verified": object_identity_verified,
        "reasons": reasons,
        "layout_errors": layout_errors,
        "summary": {
            "tensor_count": len(header),
            "scanned_tensors": len(target_spans),
            "skipped_nonfloat_tensors": skipped_nonfloat,
            "skipped_large_float_tensors": skipped_large_float,
            "empty_float_tensors": empty_float_tensors,
            "http_range_requests": requests_made,
            "bytes_downloaded": bytes_downloaded,
            "total_file_bytes": total_file_bytes,
            "downloaded_fraction": frac,
            "header_sha256": hashlib.sha256(raw_header).hexdigest(),
            "metadata": metadata,
            "nonfinite_tensors": len(nonfinite_detail),
            "nonfinite_total": total_nonfinite,
            "nan_total": total_nan,
            "pos_inf_total": total_pos_inf,
            "neg_inf_total": total_neg_inf,
            "scale_elements": total_scale_elements,
            "zero_scales": total_zero_scales,
            "zero_scale_tensors": len(zero_scale_detail),
            "subnormal_scales": total_subnormal_scales,
            "subnormal_scale_tensors": len(subnormal_scale_detail),
        },
        "nonfinite_detail": nonfinite_detail,
        "zero_scale_detail": zero_scale_detail,
        "subnormal_scale_detail": subnormal_scale_detail,
    }
