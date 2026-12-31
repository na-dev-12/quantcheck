"""Partial-download HTTP 206 Range-request scanner for single-file and multi-shard remote safetensors."""

from __future__ import annotations

import hashlib
import http.client
import json
import math
import os
import re
import struct
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import numpy as np

from .weights import (
    DTYPE_WIDTH,
    FLOAT_DTYPES,
    _detect_quant_config,
    _extract_tie_word_embeddings,
    _is_scale_tensor_name,
    _scan_float_bytes,
)

_HF_BASE_URL = "https://huggingface.co"
_MAX_HEADER_BYTES = 128 * 1024 * 1024
_MAX_INDEX_BYTES = 64 * 1024 * 1024
_MAX_CONFIG_BYTES = 16 * 1024 * 1024
_CONTENT_RANGE_RE = re.compile(r"^bytes\s+(\d+)-(\d+)/(\d+|\*)$")
_HF_RESOLVE_PATH_RE = re.compile(r"^/([^/]+)/([^/]+)/resolve/([^/]+)/(.+)$")
_RETRYABLE_HTTP_CODES = frozenset({429, 500, 502, 503, 504})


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


def _load_json_reject_dupes(raw: bytes, *, label: str = "safetensors header") -> dict[str, Any]:
    def _hook(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for k, v in pairs:
            if k in out:
                raise ValueError(f"Duplicate JSON key in {label}: {k!r}")
            out[k] = v
        return out

    obj = json.loads(raw.decode("utf-8"), object_pairs_hook=_hook)
    if not isinstance(obj, dict):
        raise ValueError(f"{label} must be a JSON object")
    return obj


def _validate_relative_repo_path(path_str: Any, *, require_safetensors: bool = False) -> str:
    """Validate a safe POSIX relative path inside a repository; reject traversal, absolute paths, and backslashes."""
    if not isinstance(path_str, str) or not path_str:
        raise ValueError(f"Invalid repository path: {path_str!r}")
    if "\\" in path_str or "://" in path_str or "?" in path_str or "#" in path_str:
        raise ValueError(f"Unsafe repository path rejected: {path_str!r}")
    if path_str.startswith("/") or path_str.startswith("~"):
        raise ValueError(f"Absolute or home-relative path rejected: {path_str!r}")
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in path_str):
        raise ValueError(f"Control character in repository path rejected: {path_str!r}")
    parts = path_str.split("/")
    for seg in parts:
        if seg in ("", ".", "..") or ":" in seg:
            raise ValueError(f"Path traversal or invalid segment rejected: {path_str!r}")
    normalized = "/".join(parts)
    if require_safetensors and not normalized.endswith(".safetensors"):
        raise ValueError(f"Expected .safetensors shard filename, got: {path_str!r}")
    return normalized


def parse_hf_uri(uri: str) -> tuple[str, str, str, str | None]:
    """Parse `hf://org/repo[@rev][/file]` or `hf://org/repo[/file][@rev]` -> (org, repo, rev, filename_or_None)."""
    if not uri.startswith("hf://"):
        raise ValueError(f"Expected hf:// URI, got: {uri}")
    body = uri[len("hf://") :]
    if "\\" in body or "?" in body or "#" in body:
        raise ValueError(f"Invalid characters in hf:// URI: {uri}")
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
    for label, val in (("org", org), ("repo", repo), ("rev", rev)):
        if not val or val in (".", "..") or any(ord(ch) < 32 for ch in val):
            raise ValueError(f"Invalid {label} in hf:// URI: {uri}")
    filename: str | None = None
    if rest:
        filename = _validate_relative_repo_path("/".join(rest), require_safetensors=False)
    return org, repo, rev, filename


def _hf_resolve_url(org: str, repo: str, rev: str, filename: str) -> str:
    safe_file = _validate_relative_repo_path(filename, require_safetensors=False)
    quoted_file = "/".join(urllib.parse.quote(seg, safe="-_.~") for seg in safe_file.split("/"))
    q_org = urllib.parse.quote(org, safe="-_.~")
    q_repo = urllib.parse.quote(repo, safe="-_.~")
    q_rev = urllib.parse.quote(rev, safe="-_.~")
    return f"{_HF_BASE_URL.rstrip('/')}/{q_org}/{q_repo}/resolve/{q_rev}/{quoted_file}"


def resolve_hf_safetensors_url(uri: str) -> str:
    """Resolve `hf://org/repo[@rev][/file]` or `hf://org/repo[/file][@rev]` to a single-file resolve URL."""
    if uri.startswith(("http://", "https://")):
        return uri
    org, repo, rev, filename = parse_hf_uri(uri)
    return _hf_resolve_url(org, repo, rev, filename or "model.safetensors")


def _parse_trusted_hf_resolve_url(url: str) -> tuple[str, str, str, str] | None:
    if not _is_trusted_hf_https_url(url):
        return None
    parsed = urllib.parse.urlsplit(url)
    m = _HF_RESOLVE_PATH_RE.match(parsed.path)
    if not m:
        return None
    org = urllib.parse.unquote(m.group(1))
    repo = urllib.parse.unquote(m.group(2))
    rev = urllib.parse.unquote(m.group(3))
    filename = urllib.parse.unquote(m.group(4))
    return org, repo, rev, filename


def _build_auth_headers(url: str, token: str | None) -> dict[str, str]:
    # Only auto-attach HF_TOKEN env vars to trusted Hugging Face HTTPS hosts; arbitrary URLs stay unauthenticated unless explicit token is passed.
    if token is not None:
        effective_token = token
    elif _is_trusted_hf_https_url(url):
        effective_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    else:
        effective_token = None
    return {"Authorization": f"Bearer {effective_token}"} if effective_token else {}


def _fetch_json_optional(
    url: str,
    headers: dict[str, str] | None = None,
    *,
    max_bytes: int = _MAX_CONFIG_BYTES,
    label: str = "JSON file",
    reject_dupes: bool = False,
    retries: int = 2,
) -> tuple[dict[str, Any] | None, int]:
    """Fetch a bounded JSON document via the redirect-safe opener. Returns (None, 0) on HTTP 404/410."""
    req_headers = dict(headers) if headers else {}
    last_exc: Exception | None = None
    for attempt in range(retries + 1):
        req = urllib.request.Request(url, headers=req_headers)
        try:
            with _SAFE_OPENER.open(req, timeout=30) as resp:
                status = getattr(resp, "status", resp.getcode())
                if status != 200:
                    raise RuntimeError(f"Unexpected HTTP {status} fetching {label} at {url}")
                cl = resp.headers.get("Content-Length")
                if cl and cl.isdigit() and int(cl) > max_bytes:
                    raise ValueError(f"{label} size {cl} exceeds maximum allowed {max_bytes} bytes")
                raw = resp.read(max_bytes + 1)
                if len(raw) > max_bytes:
                    raise ValueError(f"{label} exceeded maximum allowed {max_bytes} bytes")
                if reject_dupes:
                    obj = _load_json_reject_dupes(raw, label=label)
                else:
                    obj = json.loads(raw.decode("utf-8"))
                    if not isinstance(obj, dict):
                        raise ValueError(f"{label} must be a JSON object")
                return obj, len(raw)
        except urllib.error.HTTPError as exc:
            if exc.code in (404, 410):
                return None, 0
            if exc.code in _RETRYABLE_HTTP_CODES and attempt < retries:
                last_exc = exc
                time.sleep(0.5 * (attempt + 1))
                continue
            raise
        except (urllib.error.URLError, TimeoutError, http.client.IncompleteRead, ConnectionResetError) as exc:
            if attempt < retries:
                last_exc = exc
                time.sleep(0.5 * (attempt + 1))
                continue
            raise
    assert last_exc is not None
    raise last_exc


def _fetch_range(
    url: str,
    start: int,
    end_inclusive: int,
    headers: dict[str, str] | None = None,
    *,
    expected_total_size: int | None = None,
    expected_etag: str | None = None,
    retries: int = 2,
) -> tuple[bytes, int | None, str | None]:
    if start < 0 or end_inclusive < start:
        raise ValueError(f"Invalid byte range [{start}, {end_inclusive}]")
    req_headers = {"Range": f"bytes={start}-{end_inclusive}"}
    if headers:
        req_headers.update(headers)
    expected_len = end_inclusive - start + 1

    last_exc: Exception | None = None
    for attempt in range(retries + 1):
        req = urllib.request.Request(url, headers=req_headers)
        try:
            with _SAFE_OPENER.open(req, timeout=60) as resp:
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
        except urllib.error.HTTPError as exc:
            if exc.code in _RETRYABLE_HTTP_CODES and attempt < retries:
                last_exc = exc
                time.sleep(0.5 * (attempt + 1))
                continue
            raise
        except (urllib.error.URLError, TimeoutError, http.client.IncompleteRead, ConnectionResetError) as exc:
            if attempt < retries:
                last_exc = exc
                time.sleep(0.5 * (attempt + 1))
                continue
            raise
    assert last_exc is not None
    raise last_exc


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


def _validate_weight_map(index_obj: dict[str, Any]) -> dict[str, str]:
    weight_map = index_obj.get("weight_map")
    if not isinstance(weight_map, dict) or not weight_map:
        raise ValueError("model.safetensors.index.json must contain a non-empty 'weight_map' object")
    validated: dict[str, str] = {}
    for tensor_name, shard_file in weight_map.items():
        if not isinstance(tensor_name, str) or not tensor_name:
            raise ValueError(f"Invalid tensor key in model.safetensors.index.json: {tensor_name!r}")
        validated[tensor_name] = _validate_relative_repo_path(shard_file, require_safetensors=True)
    return validated


def _scan_remote_shard(
    shard_name: str,
    url: str,
    *,
    headers: dict[str, str],
    quant_info: dict[str, Any],
    scales_and_norms_only: bool,
    range_workers: int,
) -> dict[str, Any]:
    """Audit a single remote safetensors shard via HTTP 206 Range requests."""
    bytes_downloaded = 0
    requests_made = 0
    etags_seen: list[str | None] = []
    sizes_seen: list[int | None] = []

    len_bytes, total_size, etag = _fetch_range(url, 0, 7, headers=headers)
    etags_seen.append(etag)
    sizes_seen.append(total_size)
    bytes_downloaded += len(len_bytes)
    requests_made += 1
    header_len = struct.unpack("<Q", len_bytes)[0]
    if header_len == 0 or header_len > _MAX_HEADER_BYTES:
        raise ValueError(f"Invalid safetensors header length {header_len} at {url}")
    if total_size is not None and 8 + header_len > total_size:
        raise ValueError(
            f"Safetensors header length {header_len} exceeds remote file size {total_size} at {url}"
        )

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

    dtype_counts: dict[str, int] = {}
    tensor_names: list[str] = []
    target_spans: list[tuple[int, int, str, dict[str, Any]]] = []
    skipped_nonfloat = 0
    skipped_large_float = 0
    empty_float_tensors = 0
    inferred_scale_formats: dict[str, str] = {}

    for name, spec in header.items():
        tensor_names.append(name)
        if not isinstance(spec, dict):
            continue
        dtype = spec.get("dtype")
        if isinstance(dtype, str):
            dtype_counts[dtype] = dtype_counts.get(dtype, 0) + 1

    if not layout_errors:
        for name, spec in header.items():
            dtype = spec["dtype"]
            is_scale = _is_scale_tensor_name(name)
            scan_dtype: str | None = None
            use_nvfp4_ue4m3 = False
            if dtype in FLOAT_DTYPES:
                if scales_and_norms_only and not (
                    is_scale
                    or name.endswith(".biases")
                    or "norm" in name
                    or math.prod(spec["shape"]) <= 65_536
                ):
                    skipped_large_float += 1
                    continue
                scan_dtype = dtype
                if dtype == "F8_E4M3" and is_scale and quant_info["nvfp4_ue4m3"]:
                    use_nvfp4_ue4m3 = True
                    inferred_scale_formats["F8_E4M3"] = "UE4M3"
            elif dtype == "U8" and is_scale and quant_info["mxfp4_e8m0"]:
                scan_dtype = "F8_E8M0"
                inferred_scale_formats["U8"] = "F8_E8M0"
            else:
                skipped_nonfloat += 1
                continue

            lo, hi = spec["data_offsets"]
            if hi == lo:
                empty_float_tensors += 1
                continue
            spec_ext = dict(spec)
            spec_ext["_scan_dtype"] = scan_dtype
            spec_ext["_nvfp4_ue4m3"] = use_nvfp4_ue4m3
            target_spans.append((data_offset + lo, data_offset + hi, name, spec_ext))

    groups = _coalesce_spans(target_spans)

    def _fetch_group(group: tuple[int, int, list[tuple[int, int, str, dict[str, Any]]]]) -> tuple[bytes, int | None, str | None]:
        g_lo, g_hi, _items = group
        return _fetch_range(
            url,
            g_lo,
            g_hi - 1,
            headers=headers,
            expected_total_size=total_file_bytes,
            expected_etag=active_etag,
        )

    if range_workers > 1 and len(groups) > 1:
        with ThreadPoolExecutor(max_workers=min(range_workers, len(groups))) as pool:
            fetched_groups = list(pool.map(_fetch_group, groups))
    else:
        fetched_groups = [_fetch_group(g) for g in groups]

    nonfinite_detail: dict[str, dict[str, Any]] = {}
    invalid_scale_detail: dict[str, dict[str, Any]] = {}
    zero_scale_detail: dict[str, dict[str, Any]] = {}
    subnormal_scale_detail: dict[str, dict[str, Any]] = {}
    total_nonfinite = total_nan = total_pos_inf = total_neg_inf = 0
    total_invalid_scales = total_zero_scales = total_subnormal_scales = total_scale_elements = 0

    for (g_lo, _g_hi, items), (chunk, g_total, g_etag) in zip(groups, fetched_groups):
        etags_seen.append(g_etag)
        sizes_seen.append(g_total)
        bytes_downloaded += len(chunk)
        requests_made += 1
        arr_u8 = np.frombuffer(chunk, dtype=np.uint8)
        for abs_lo, abs_hi, name, spec in items:
            buf = arr_u8[abs_lo - g_lo : abs_hi - g_lo]
            is_scale = _is_scale_tensor_name(name)
            scan_dtype = spec["_scan_dtype"]
            use_nvfp4_ue4m3 = spec["_nvfp4_ue4m3"]
            if use_nvfp4_ue4m3:
                st = _scan_float_bytes(buf, scan_dtype, is_scale=is_scale, nvfp4_unsigned_scale=True)
            else:
                st = _scan_float_bytes(buf, scan_dtype, is_scale=is_scale)
            n_elem = math.prod(spec["shape"])
            if st["nonfinite"] > 0:
                nonfinite_detail[name] = {
                    "nonfinite": st["nonfinite"],
                    "nan": st["nan"],
                    "pos_inf": st["pos_inf"],
                    "neg_inf": st["neg_inf"],
                    "size": n_elem,
                }
                total_nonfinite += st["nonfinite"]
                total_nan += st["nan"]
                total_pos_inf += st["pos_inf"]
                total_neg_inf += st["neg_inf"]
            inv_sign = st.get("invalid_sign", 0)
            if inv_sign > 0:
                invalid_scale_detail[name] = {
                    "invalid_sign_scales": inv_sign,
                    "size": n_elem,
                    "dtype": spec["dtype"],
                    "format": "UE4M3",
                }
                total_invalid_scales += inv_sign
            if is_scale:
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

    object_identity_verified = bool(
        etags_seen
        and all(e is not None and e == etags_seen[0] for e in etags_seen)
        and all(sz is not None and sz == sizes_seen[0] for sz in sizes_seen)
    )
    shard_frac = (bytes_downloaded / total_file_bytes) if total_file_bytes else None

    return {
        "file": shard_name,
        "resolved_url": url,
        "file_bytes": total_file_bytes,
        "bytes_downloaded": bytes_downloaded,
        "downloaded_fraction": shard_frac,
        "http_range_requests": requests_made,
        "header_sha256": hashlib.sha256(raw_header).hexdigest(),
        "etag": active_etag,
        "object_identity_verified": object_identity_verified,
        "tensor_count": len(header),
        "scanned_tensors": len(target_spans),
        "skipped_nonfloat_tensors": skipped_nonfloat,
        "skipped_large_float_tensors": skipped_large_float,
        "empty_float_tensors": empty_float_tensors,
        "metadata": metadata,
        "dtype_counts": dtype_counts,
        "tensor_names": tensor_names,
        "layout_errors": layout_errors,
        "inferred_scale_formats": inferred_scale_formats,
        "nonfinite_detail": nonfinite_detail,
        "invalid_scale_detail": invalid_scale_detail,
        "zero_scale_detail": zero_scale_detail,
        "subnormal_scale_detail": subnormal_scale_detail,
        "nonfinite_total": total_nonfinite,
        "nan_total": total_nan,
        "pos_inf_total": total_pos_inf,
        "neg_inf_total": total_neg_inf,
        "invalid_scales": total_invalid_scales,
        "zero_scales": total_zero_scales,
        "subnormal_scales": total_subnormal_scales,
        "scale_elements": total_scale_elements,
    }


def _alloc_remote_detail_key(seen: set[str], shard_name: str, tensor_name: str) -> str:
    if tensor_name not in seen:
        seen.add(tensor_name)
        return tensor_name
    base = f"{shard_name}:{tensor_name}"
    if base not in seen:
        seen.add(base)
        return base
    idx = 2
    while f"{base}#{idx}" in seen:
        idx += 1
    key = f"{base}#{idx}"
    seen.add(key)
    return key


def audit_remote_safetensors(
    uri: str,
    *,
    token: str | None = None,
    scales_and_norms_only: bool = True,
    fail_on_zero_scales: bool = False,
    workers: int = 4,
) -> dict[str, Any]:
    """Partial-download HTTP 206 Range audit of a remote single-file or multi-shard safetensors repo."""
    if workers < 1:
        raise ValueError(f"workers must be >= 1, got {workers}")

    is_hf_uri = uri.startswith("hf://")
    config: dict[str, Any] = {}
    metadata_bytes_downloaded = 0
    weight_map: dict[str, str] | None = None
    shard_targets: list[tuple[str, str]] = []
    primary_resolved_url = ""
    repo_mode = False

    if is_hf_uri:
        org, repo, rev, filename = parse_hf_uri(uri)
        config_url = _hf_resolve_url(org, repo, rev, "config.json")
        headers = _build_auth_headers(config_url, token)
        try:
            cfg_obj, cfg_bytes = _fetch_json_optional(
                config_url,
                headers=headers,
                max_bytes=_MAX_CONFIG_BYTES,
                label="config.json",
                reject_dupes=False,
            )
            if cfg_obj is not None:
                config = cfg_obj
                metadata_bytes_downloaded += cfg_bytes
        except ValueError:
            # Fail-safe on non-JSON or malformed config.json: proceed without config-gated inferences
            config = {}

        if filename is None:
            repo_mode = True
            index_url = _hf_resolve_url(org, repo, rev, "model.safetensors.index.json")
            idx_obj, idx_bytes = _fetch_json_optional(
                index_url,
                headers=headers,
                max_bytes=_MAX_INDEX_BYTES,
                label="model.safetensors.index.json",
                reject_dupes=True,
            )
            if idx_obj is not None:
                metadata_bytes_downloaded += idx_bytes
                weight_map = _validate_weight_map(idx_obj)
                unique_shards = sorted(set(weight_map.values()))
                shard_targets = [(s, _hf_resolve_url(org, repo, rev, s)) for s in unique_shards]
                primary_resolved_url = index_url
            else:
                model_url = _hf_resolve_url(org, repo, rev, "model.safetensors")
                shard_targets = [("model.safetensors", model_url)]
                primary_resolved_url = model_url
        else:
            file_url = _hf_resolve_url(org, repo, rev, filename)
            shard_targets = [(filename, file_url)]
            primary_resolved_url = file_url
    else:
        if not uri.startswith(("http://", "https://")):
            raise ValueError(f"Expected hf:// or http(s):// URI, got: {uri}")
        primary_resolved_url = uri
        headers = _build_auth_headers(uri, token)
        parsed_hf = _parse_trusted_hf_resolve_url(uri)
        if parsed_hf is not None:
            org, repo, rev, fname = parsed_hf
            config_url = _hf_resolve_url(org, repo, rev, "config.json")
            try:
                cfg_obj, cfg_bytes = _fetch_json_optional(
                    config_url,
                    headers=headers,
                    max_bytes=_MAX_CONFIG_BYTES,
                    label="config.json",
                    reject_dupes=False,
                )
                if cfg_obj is not None:
                    config = cfg_obj
                    metadata_bytes_downloaded += cfg_bytes
            except ValueError:
                config = {}
            shard_label = fname
        else:
            path_part = urllib.parse.urlsplit(uri).path
            shard_label = path_part.rsplit("/", 1)[-1] or "model.safetensors"
        shard_targets = [(shard_label, uri)]

    quant_info = _detect_quant_config(config)

    n_shards = len(shard_targets)
    shard_pool_workers = min(workers, n_shards)
    per_shard_range_workers = max(1, workers // shard_pool_workers)

    def _run_shard(item: tuple[str, str]) -> dict[str, Any]:
        s_name, s_url = item
        s_headers = _build_auth_headers(s_url, token)
        try:
            return _scan_remote_shard(
                s_name,
                s_url,
                headers=s_headers,
                quant_info=quant_info,
                scales_and_norms_only=scales_and_norms_only,
                range_workers=per_shard_range_workers,
            )
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                if weight_map is not None:
                    return {
                        "file": s_name,
                        "resolved_url": s_url,
                        "missing": True,
                        "file_bytes": None,
                        "bytes_downloaded": 0,
                        "downloaded_fraction": None,
                        "http_range_requests": 1,
                        "header_sha256": None,
                        "etag": None,
                        "object_identity_verified": False,
                        "tensor_count": 0,
                        "scanned_tensors": 0,
                        "skipped_nonfloat_tensors": 0,
                        "skipped_large_float_tensors": 0,
                        "empty_float_tensors": 0,
                        "metadata": {},
                        "dtype_counts": {},
                        "tensor_names": [],
                        "layout_errors": [f"missing shard listed in model.safetensors.index.json: {s_name} (HTTP 404)"],
                        "inferred_scale_formats": {},
                        "nonfinite_detail": {},
                        "invalid_scale_detail": {},
                        "zero_scale_detail": {},
                        "subnormal_scale_detail": {},
                        "nonfinite_total": 0,
                        "nan_total": 0,
                        "pos_inf_total": 0,
                        "neg_inf_total": 0,
                        "invalid_scales": 0,
                        "zero_scales": 0,
                        "subnormal_scales": 0,
                        "scale_elements": 0,
                    }
                if repo_mode and s_url.endswith("/model.safetensors"):
                    raise RuntimeError(
                        f"HTTP 404 at {s_url} (and no model.safetensors.index.json found). "
                        "Specify an explicit .safetensors filename such as hf://org/repo/file.safetensors@<sha>"
                    ) from exc
            raise

    if shard_pool_workers > 1:
        with ThreadPoolExecutor(max_workers=shard_pool_workers) as pool:
            shard_results = list(pool.map(_run_shard, shard_targets))
    else:
        shard_results = [_run_shard(item) for item in shard_targets]

    # Deterministic aggregation in sorted shard order
    layout_errors: list[str] = []
    index_errors: list[str] = []
    shard_summaries: list[dict[str, Any]] = []
    dtype_counts: dict[str, int] = {}
    inferred_scale_formats: dict[str, str] = {}
    nonfinite_detail: dict[str, dict[str, Any]] = {}
    invalid_scale_detail: dict[str, dict[str, Any]] = {}
    zero_scale_detail: dict[str, dict[str, Any]] = {}
    subnormal_scale_detail: dict[str, dict[str, Any]] = {}
    seen_tensor_owner: dict[str, str] = {}
    all_tensor_names: set[str] = set()
    seen_detail_keys: set[str] = set()

    total_tensors = 0
    total_scanned_tensors = 0
    total_skipped_nonfloat = 0
    total_skipped_large_float = 0
    total_empty_float = 0
    total_requests = 0
    total_bytes_downloaded = metadata_bytes_downloaded
    all_file_bytes_known = True
    total_file_bytes_acc = 0
    total_nonfinite = total_nan = total_pos_inf = total_neg_inf = 0
    total_invalid_scales = total_zero_scales = total_subnormal_scales = total_scale_elements = 0
    any_missing_shard = False

    for sr in shard_results:
        s_name = sr["file"]
        if sr.get("missing"):
            any_missing_shard = True
        for err in sr["layout_errors"]:
            msg = err if n_shards == 1 else f"{s_name}: {err}"
            layout_errors.append(msg)
            if sr.get("missing"):
                index_errors.append(msg)

        for dt, cnt in sr["dtype_counts"].items():
            dtype_counts[dt] = dtype_counts.get(dt, 0) + cnt
        inferred_scale_formats.update(sr["inferred_scale_formats"])

        # Allocate consistent detail keys per tensor across all detail dicts for this shard
        shard_key_map: dict[str, str] = {}
        for t_name in sr["tensor_names"]:
            all_tensor_names.add(t_name)
            if t_name in seen_tensor_owner:
                dup_msg = f"duplicate tensor key across shards: {t_name} in {seen_tensor_owner[t_name]} and {s_name}"
                layout_errors.append(dup_msg)
                index_errors.append(dup_msg)
            else:
                seen_tensor_owner[t_name] = s_name
            shard_key_map[t_name] = _alloc_remote_detail_key(seen_detail_keys, s_name, t_name)

        for t_name, detail in sr["nonfinite_detail"].items():
            nonfinite_detail[shard_key_map.get(t_name, t_name)] = detail
        for t_name, detail in sr["invalid_scale_detail"].items():
            invalid_scale_detail[shard_key_map.get(t_name, t_name)] = detail
        for t_name, detail in sr["zero_scale_detail"].items():
            zero_scale_detail[shard_key_map.get(t_name, t_name)] = detail
        for t_name, detail in sr["subnormal_scale_detail"].items():
            subnormal_scale_detail[shard_key_map.get(t_name, t_name)] = detail

        total_tensors += sr["tensor_count"]
        total_scanned_tensors += sr["scanned_tensors"]
        total_skipped_nonfloat += sr["skipped_nonfloat_tensors"]
        total_skipped_large_float += sr["skipped_large_float_tensors"]
        total_empty_float += sr["empty_float_tensors"]
        total_requests += sr["http_range_requests"]
        total_bytes_downloaded += sr["bytes_downloaded"]
        if sr["file_bytes"] is None:
            all_file_bytes_known = False
        else:
            total_file_bytes_acc += sr["file_bytes"]

        total_nonfinite += sr["nonfinite_total"]
        total_nan += sr["nan_total"]
        total_pos_inf += sr["pos_inf_total"]
        total_neg_inf += sr["neg_inf_total"]
        total_invalid_scales += sr["invalid_scales"]
        total_zero_scales += sr["zero_scales"]
        total_subnormal_scales += sr["subnormal_scales"]
        total_scale_elements += sr["scale_elements"]

        shard_summaries.append(
            {
                "file": s_name,
                "resolved_url": sr["resolved_url"],
                "file_bytes": sr["file_bytes"],
                "bytes_downloaded": sr["bytes_downloaded"],
                "downloaded_fraction": sr["downloaded_fraction"],
                "http_range_requests": sr["http_range_requests"],
                "header_sha256": sr["header_sha256"],
                "etag": sr["etag"],
                "object_identity_verified": sr["object_identity_verified"],
                "tensor_count": sr["tensor_count"],
                "scanned_tensors": sr["scanned_tensors"],
                "metadata": sr["metadata"],
                "layout_errors": sr["layout_errors"],
            }
        )

    # Verify weight_map integrity when model.safetensors.index.json was present
    index_verified = False
    if weight_map is not None:
        if not any_missing_shard:
            expected_keys = set(weight_map.keys())
            missing_keys = sorted(expected_keys - all_tensor_names)
            extra_keys = sorted(all_tensor_names - expected_keys)
            wrong_shard = [
                f"{k} (index={weight_map[k]}, actual={seen_tensor_owner[k]})"
                for k in sorted(expected_keys & all_tensor_names)
                if seen_tensor_owner.get(k) != weight_map[k]
            ]
            if missing_keys:
                sample = ", ".join(missing_keys[:5])
                msg = f"model.safetensors.index.json lists {len(missing_keys)} missing tensor(s) (e.g. {sample})"
                layout_errors.append(msg)
                index_errors.append(msg)
            if extra_keys:
                sample = ", ".join(extra_keys[:5])
                msg = f"shards contain {len(extra_keys)} tensor(s) absent from model.safetensors.index.json (e.g. {sample})"
                layout_errors.append(msg)
                index_errors.append(msg)
            if wrong_shard:
                sample = ", ".join(wrong_shard[:5])
                msg = f"{len(wrong_shard)} tensor(s) located in a different shard than model.safetensors.index.json ({sample})"
                layout_errors.append(msg)
                index_errors.append(msg)
        index_verified = len(index_errors) == 0

    tie_declared = _extract_tie_word_embeddings(config)
    has_lm_head = any(n.startswith("lm_head.") for n in all_tensor_names)
    tied_head_warning = bool(tie_declared is True and has_lm_head)

    reasons: list[str] = []
    if layout_errors:
        status = "FAIL"
        reasons.append(f"{len(layout_errors)} remote safetensors layout/index error(s)")
    elif total_scanned_tensors == 0:
        status = "UNSUPPORTED"
        reasons.append("0 eligible float/scale tensors found to inspect in remote safetensors header")
    else:
        status = "PASS_PARTIAL"

    if total_nonfinite > 0:
        status = "FAIL"
        reasons.append(
            f"{total_nonfinite:,} nonfinite value(s) across {len(nonfinite_detail)} remote tensor(s) "
            f"(nan={total_nan:,}, +inf={total_pos_inf:,}, -inf={total_neg_inf:,})"
        )
    if total_invalid_scales > 0:
        status = "FAIL"
        reasons.append(
            f"{total_invalid_scales:,} invalid NVFP4 unsigned UE4M3 scale(s) with sign bit set across "
            f"{len(invalid_scale_detail)} remote tensor(s)"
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
    if tied_head_warning:
        if status == "PASS_PARTIAL":
            status = "WARN"
        reasons.append("tie_word_embeddings=true but lm_head.* tensor present in safetensors")
    if total_scanned_tensors > 0:
        scope_label = (
            "single-file HTTP 206 Range scan"
            if n_shards == 1
            else f"{n_shards}-shard HTTP 206 Range scan"
        )
        reasons.append(
            f"partial coverage: {scope_label} inspects eligible float scales/biases/norms only; "
            "packed weight bodies and large non-scale float tensors were skipped"
        )

    object_identity_verified = bool(
        shard_summaries and all(s["object_identity_verified"] for s in shard_summaries)
    )
    if not object_identity_verified and status in ("PASS_PARTIAL", "WARN"):
        reasons.append(
            "object identity across HTTP 206 requests could not be verified "
            "(server omitted ETag or Content-Range total length on one or more responses)"
        )

    total_file_bytes: int | None = total_file_bytes_acc if (all_file_bytes_known and shard_summaries) else None
    frac = (total_bytes_downloaded / total_file_bytes) if total_file_bytes else None

    if n_shards == 1 and shard_summaries:
        primary_header_sha256 = shard_summaries[0]["header_sha256"]
        primary_metadata = shard_summaries[0]["metadata"]
        active_etag = shard_summaries[0]["etag"]
    else:
        combined = hashlib.sha256()
        for s in shard_summaries:
            combined.update(f"{s['file']}:{s['header_sha256'] or ''}\n".encode("utf-8"))
        primary_header_sha256 = combined.hexdigest()
        primary_metadata = shard_summaries[0]["metadata"] if shard_summaries else {}
        active_etag = None

    return {
        "gate": "weights",
        "format": "safetensors_remote",
        "experimental": True,
        "coverage": "NONE" if total_scanned_tensors == 0 else "PARTIAL_SCALES_AND_NORMS_ONLY",
        "status": status,
        "target": uri,
        "resolved_url": primary_resolved_url,
        "etag": active_etag,
        "object_identity_verified": object_identity_verified,
        "index_verified": index_verified,
        "quant_config_detected": quant_info,
        "reasons": reasons,
        "layout_errors": layout_errors,
        "shards": shard_summaries,
        "summary": {
            "shards": n_shards,
            "index_verified": index_verified,
            "quant_config_detected": quant_info["detected"],
            "inferred_scale_formats": inferred_scale_formats,
            "dtype_counts": dtype_counts,
            "tensor_count": total_tensors,
            "scanned_tensors": total_scanned_tensors,
            "skipped_nonfloat_tensors": total_skipped_nonfloat,
            "skipped_large_float_tensors": total_skipped_large_float,
            "empty_float_tensors": total_empty_float,
            "http_range_requests": total_requests,
            "bytes_downloaded": total_bytes_downloaded,
            "metadata_bytes_downloaded": metadata_bytes_downloaded,
            "total_file_bytes": total_file_bytes,
            "downloaded_fraction": frac,
            "header_sha256": primary_header_sha256,
            "metadata": primary_metadata,
            "nonfinite_tensors": len(nonfinite_detail),
            "nonfinite_total": total_nonfinite,
            "nan_total": total_nan,
            "pos_inf_total": total_pos_inf,
            "neg_inf_total": total_neg_inf,
            "invalid_scales": total_invalid_scales,
            "invalid_scale_tensors": len(invalid_scale_detail),
            "scale_elements": total_scale_elements,
            "zero_scales": total_zero_scales,
            "zero_scale_tensors": len(zero_scale_detail),
            "subnormal_scales": total_subnormal_scales,
            "subnormal_scale_tensors": len(subnormal_scale_detail),
            "tie_word_embeddings": tie_declared,
            "has_lm_head_tensor": has_lm_head,
        },
        "nonfinite_detail": nonfinite_detail,
        "invalid_scale_detail": invalid_scale_detail,
        "zero_scale_detail": zero_scale_detail,
        "subnormal_scale_detail": subnormal_scale_detail,
    }
