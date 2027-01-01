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

from .contract import verify_config_contract
from .forensics import analyze_zero_scale_structure, build_zero_scale_forensics
from .gguf import (
    GGML_TYPES,
    GGUF_MAGIC,
    _GGML_INT_TYPES,
    _GGML_TYPE_F8_E4M3,
    _GGML_TYPE_IQ1_M,
    _GGML_TYPE_MXFP4,
    _GGML_TYPE_NVFP4,
    _GGUF_SCALAR_FMT,
    _iq1_m_scales,
    _scan_bf16_u16,
    _scan_f8_e4m3_u8,
    _scan_f32_u32,
    _scan_fp16_u16,
    _scan_mxfp4_e8m0_u8,
    _scan_nvfp4_ue4m3_u8,
)
from .weights import (
    DTYPE_WIDTH,
    FLOAT_DTYPES,
    _detect_quant_config,
    _extract_tie_word_embeddings,
    _is_quant_bias_name,
    _is_scale_tensor_name,
    _scan_float_bytes,
    outlier_scale_reason,
    parse_safetensors_header,
)

_HF_BASE_URL = "https://huggingface.co"
_MAX_HEADER_BYTES = 128 * 1024 * 1024
_MAX_INDEX_BYTES = 64 * 1024 * 1024
_MAX_CONFIG_BYTES = 16 * 1024 * 1024
_MAX_GGUF_HEADER_BYTES = 128 * 1024 * 1024
_MAX_GGUF_TENSORS = 2_000_000
_MAX_GGUF_KV = 1_000_000
_CONTENT_RANGE_RE = re.compile(r"^bytes\s+(\d+)-(\d+)/(\d+|\*)$")
_HF_RESOLVE_PATH_RE = re.compile(r"^/([^/]+)/([^/]+)/resolve/([^/]+)/(.+)$")
_GGUF_SPLIT_RE = re.compile(r"^(.+)-(\d{5})-of-(\d{5})\.gguf$", re.IGNORECASE)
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


def _retry_delay_sec(exc: Exception, attempt: int) -> float:
    base = 0.75 * (2**attempt)
    if isinstance(exc, urllib.error.HTTPError) and exc.headers:
        ra = exc.headers.get("Retry-After")
        if ra:
            try:
                return min(30.0, max(base, float(ra.strip())))
            except ValueError:
                pass
    return min(15.0, base)


def _strip_auth_if_cross_origin(orig_url: str, target_url: str, headers: dict[str, str] | None) -> dict[str, str]:
    if not headers:
        return {}
    old_p = urllib.parse.urlsplit(orig_url)
    new_p = urllib.parse.urlsplit(target_url)
    if (old_p.scheme, old_p.hostname, old_p.port) != (new_p.scheme, new_p.hostname, new_p.port):
        return {k: v for k, v in headers.items() if k.lower() != "authorization"}
    return dict(headers)


def _fetch_json_optional(
    url: str,
    headers: dict[str, str] | None = None,
    *,
    max_bytes: int = _MAX_CONFIG_BYTES,
    label: str = "JSON file",
    reject_dupes: bool = False,
    retries: int = 4,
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
                time.sleep(_retry_delay_sec(exc, attempt))
                continue
            raise
        except (urllib.error.URLError, TimeoutError, http.client.IncompleteRead, ConnectionResetError) as exc:
            if attempt < retries:
                last_exc = exc
                time.sleep(_retry_delay_sec(exc, attempt))
                continue
            raise
    assert last_exc is not None
    raise last_exc


def _is_strong_etag(etag: str | None) -> bool:
    if not etag:
        return False
    s = etag.strip()
    return bool(s) and not s.startswith(("W/", "w/"))


def _fetch_range_resolved(
    url: str,
    start: int,
    end_inclusive: int,
    headers: dict[str, str] | None = None,
    *,
    expected_total_size: int | None = None,
    expected_etag: str | None = None,
    retries: int = 4,
    fallback_url: str | None = None,
    fallback_headers: dict[str, str] | None = None,
) -> tuple[bytes, int | None, str | None, str]:
    if start < 0 or end_inclusive < start:
        raise ValueError(f"Invalid byte range [{start}, {end_inclusive}]")
    active_url = url
    active_headers = dict(headers) if headers else {}
    expected_len = end_inclusive - start + 1

    last_exc: Exception | None = None
    for attempt in range(retries + 1):
        req_headers = {"Range": f"bytes={start}-{end_inclusive}"}
        req_headers.update(active_headers)
        if _is_strong_etag(expected_etag) and "If-Match" not in req_headers:
            assert expected_etag is not None
            req_headers["If-Match"] = expected_etag.strip()
        req = urllib.request.Request(active_url, headers=req_headers)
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
                final_url = resp.geturl() or active_url
                return data, total_size, etag, final_url
        except urllib.error.HTTPError as exc:
            if exc.code == 412:
                raise RuntimeError(
                    f"Remote object changed mid-scan (HTTP 412 Precondition Failed for If-Match {expected_etag!r})"
                ) from exc
            if exc.code in (401, 403) and fallback_url is not None and active_url != fallback_url:
                active_url = fallback_url
                active_headers = dict(fallback_headers) if fallback_headers else {}
                continue
            if exc.code in _RETRYABLE_HTTP_CODES and attempt < retries:
                last_exc = exc
                time.sleep(_retry_delay_sec(exc, attempt))
                continue
            raise
        except (urllib.error.URLError, TimeoutError, http.client.IncompleteRead, ConnectionResetError) as exc:
            if attempt < retries:
                last_exc = exc
                time.sleep(_retry_delay_sec(exc, attempt))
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
    retries: int = 4,
) -> tuple[bytes, int | None, str | None]:
    data, total_size, etag, _final_url = _fetch_range_resolved(
        url,
        start,
        end_inclusive,
        headers=headers,
        expected_total_size=expected_total_size,
        expected_etag=expected_etag,
        retries=retries,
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
        if not isinstance(dtype, str):
            errors.append(f"{name}: missing or invalid dtype {dtype!r}")
            continue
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

    len_bytes, total_size, etag, direct_url = _fetch_range_resolved(url, 0, 7, headers=headers)
    direct_headers = _strip_auth_if_cross_origin(url, direct_url, headers)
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

    raw_header, total_size2, etag2, direct_url = _fetch_range_resolved(
        direct_url,
        8,
        8 + header_len - 1,
        headers=direct_headers,
        expected_total_size=total_size,
        expected_etag=etag,
        fallback_url=url,
        fallback_headers=headers,
    )
    direct_headers = _strip_auth_if_cross_origin(url, direct_url, headers)
    etags_seen.append(etag2)
    sizes_seen.append(total_size2)
    bytes_downloaded += len(raw_header)
    requests_made += 1
    total_file_bytes = total_size2 if total_size2 is not None else total_size
    active_etag = etag2 or etag
    data_offset = 8 + header_len

    metadata, header = parse_safetensors_header(raw_header, url)
    layout_errors = _validate_remote_layout(header, data_offset, total_file_bytes)

    dtype_counts: dict[str, int] = {}
    tensor_names: list[str] = []
    tensor_specs: dict[str, dict[str, Any]] = {}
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
            if isinstance(spec.get("shape"), list):
                tensor_specs[name] = {"dtype": dtype, "shape": spec["shape"]}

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
        data, sz, et, _ = _fetch_range_resolved(
            direct_url,
            g_lo,
            g_hi - 1,
            headers=direct_headers,
            expected_total_size=total_file_bytes,
            expected_etag=active_etag,
            fallback_url=url,
            fallback_headers=headers,
        )
        return data, sz, et

    if range_workers > 1 and len(groups) > 1:
        with ThreadPoolExecutor(max_workers=min(range_workers, len(groups))) as pool:
            fetched_groups = list(pool.map(_fetch_group, groups))
    else:
        fetched_groups = [_fetch_group(g) for g in groups]

    nonfinite_detail: dict[str, dict[str, Any]] = {}
    invalid_scale_detail: dict[str, dict[str, Any]] = {}
    zero_scale_detail: dict[str, dict[str, Any]] = {}
    subnormal_scale_detail: dict[str, dict[str, Any]] = {}
    outlier_scale_detail: dict[str, dict[str, Any]] = {}
    outlier_bias_detail: dict[str, dict[str, Any]] = {}
    total_nonfinite = total_nan = total_pos_inf = total_neg_inf = 0
    total_invalid_scales = total_zero_scales = total_subnormal_scales = total_scale_elements = 0
    total_outlier_scales = total_outlier_biases = 0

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
            elif _is_quant_bias_name(name, header):
                st = _scan_float_bytes(buf, scan_dtype, is_scale=is_scale, check_outliers=True)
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
                    z_entry: dict[str, Any] = {
                        "zero": st["zero"],
                        "size": n_elem,
                    }
                    z_struct = analyze_zero_scale_structure(
                        buf,
                        scan_dtype,
                        spec["shape"],
                        nvfp4_unsigned_scale=use_nvfp4_ue4m3,
                    )
                    z_entry.update(z_struct)
                    zero_scale_detail[name] = z_entry
                    total_zero_scales += st["zero"]
                if st["subnormal"] > 0:
                    subnormal_scale_detail[name] = {
                        "subnormal": st["subnormal"],
                        "size": n_elem,
                    }
                    total_subnormal_scales += st["subnormal"]
            if st.get("outlier", 0) > 0:
                entry = {
                    "outlier": st["outlier"],
                    "size": n_elem,
                    "largest_abs": st["largest_abs"],
                    "median_abs": st["median_abs"],
                }
                if is_scale:
                    outlier_scale_detail[name] = entry
                    total_outlier_scales += st["outlier"]
                else:
                    outlier_bias_detail[name] = entry
                    total_outlier_biases += st["outlier"]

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
        "tensor_specs": tensor_specs,
        "layout_errors": layout_errors,
        "inferred_scale_formats": inferred_scale_formats,
        "nonfinite_detail": nonfinite_detail,
        "invalid_scale_detail": invalid_scale_detail,
        "zero_scale_detail": zero_scale_detail,
        "subnormal_scale_detail": subnormal_scale_detail,
        "outlier_scale_detail": outlier_scale_detail,
        "outlier_bias_detail": outlier_bias_detail,
        "nonfinite_total": total_nonfinite,
        "nan_total": total_nan,
        "pos_inf_total": total_pos_inf,
        "neg_inf_total": total_neg_inf,
        "invalid_scales": total_invalid_scales,
        "zero_scales": total_zero_scales,
        "subnormal_scales": total_subnormal_scales,
        "outlier_scales": total_outlier_scales,
        "outlier_biases": total_outlier_biases,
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
                        "tensor_specs": {},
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
    outlier_scale_detail: dict[str, dict[str, Any]] = {}
    outlier_bias_detail: dict[str, dict[str, Any]] = {}
    seen_tensor_owner: dict[str, str] = {}
    all_tensor_names: set[str] = set()
    all_tensor_specs: dict[str, dict[str, Any]] = {}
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
    total_outlier_scales = total_outlier_biases = 0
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
        for t_n, t_sp in (sr.get("tensor_specs") or {}).items():
            if t_n not in all_tensor_specs:
                all_tensor_specs[t_n] = t_sp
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
        for t_name, detail in (sr.get("outlier_scale_detail") or {}).items():
            outlier_scale_detail[shard_key_map.get(t_name, t_name)] = detail
        for t_name, detail in (sr.get("outlier_bias_detail") or {}).items():
            outlier_bias_detail[shard_key_map.get(t_name, t_name)] = detail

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
        total_outlier_scales += int(sr.get("outlier_scales") or 0)
        total_outlier_biases += int(sr.get("outlier_biases") or 0)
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
    zero_scale_forensics = build_zero_scale_forensics(zero_scale_detail)
    config_contract_issues = verify_config_contract(config, all_tensor_specs, quant_info) if not layout_errors else []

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
    if config_contract_issues:
        fail_issues = [i for i in config_contract_issues if i.get("severity") == "FAIL"]
        warn_issues = [i for i in config_contract_issues if i.get("severity") != "FAIL"]
        if fail_issues:
            status = "FAIL"
            reasons.append(
                f"{len(fail_issues)} config.json quantization contract failure(s) "
                f"(e.g. {fail_issues[0]['message']})"
            )
        if warn_issues:
            if status == "PASS_PARTIAL":
                status = "WARN"
            reasons.append(
                f"{len(warn_issues)} config.json quantization contract warning(s) "
                f"(e.g. {warn_issues[0]['message']})"
            )
    if total_zero_scales > 0:
        if fail_on_zero_scales:
            status = "FAIL"
        elif status == "PASS_PARTIAL":
            status = "WARN"
        forensics_note = ""
        if zero_scale_forensics is not None and (
            zero_scale_forensics["structured_zero_scales"] + zero_scale_forensics["partial_zero_blocks"]
        ) > 0:
            forensics_note = (
                f" [{zero_scale_forensics['diagnosis']}: "
                f"{zero_scale_forensics['whole_zero_rows']:,} whole zero rows, "
                f"{zero_scale_forensics['whole_zero_cols']:,} whole zero cols, "
                f"{zero_scale_forensics['partial_zero_blocks']:,} partial zero blocks]"
            )
        reasons.append(
            f"{total_zero_scales:,} exact-zero scale(s) across {len(zero_scale_detail)} remote tensor(s){forensics_note}"
        )
    if total_subnormal_scales > 0:
        if status == "PASS_PARTIAL":
            status = "WARN"
        reasons.append(
            f"{total_subnormal_scales:,} subnormal scale(s) across {len(subnormal_scale_detail)} remote tensor(s)"
        )
    if total_outlier_scales > 0:
        if status == "PASS_PARTIAL":
            status = "WARN"
        reasons.append(outlier_scale_reason(outlier_scale_detail))
    if total_outlier_biases > 0:
        if status == "PASS_PARTIAL":
            status = "WARN"
        reasons.append(outlier_scale_reason(outlier_bias_detail, "bias value"))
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
        "config_contract_issues": config_contract_issues,
        "zero_scale_forensics": zero_scale_forensics,
        "reasons": reasons,
        "layout_errors": layout_errors,
        "shards": shard_summaries,
        "summary": {
            "shards": n_shards,
            "index_verified": index_verified,
            "quant_config_detected": quant_info["detected"],
            "inferred_scale_formats": inferred_scale_formats,
            "config_contract_issues": len(config_contract_issues),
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
            "outlier_scales": total_outlier_scales,
            "outlier_scale_tensors": len(outlier_scale_detail),
            "outlier_biases": total_outlier_biases,
            "outlier_bias_tensors": len(outlier_bias_detail),
            "tie_word_embeddings": tie_declared,
            "has_lm_head_tensor": has_lm_head,
        },
        "nonfinite_detail": nonfinite_detail,
        "invalid_scale_detail": invalid_scale_detail,
        "zero_scale_detail": zero_scale_detail,
        "subnormal_scale_detail": subnormal_scale_detail,
        "outlier_scale_detail": outlier_scale_detail,
        "outlier_bias_detail": outlier_bias_detail,
    }


# ---------------------------------------------------------------------------
# Zero-download remote HTTP 206 Range GGUF header + quantization block-scale auditor
# ---------------------------------------------------------------------------


class _RemoteRangeReader:
    """Adaptive chunked HTTP 206 Range reader for parsing remote GGUF headers without full downloads."""

    def __init__(
        self,
        url: str,
        *,
        headers: dict[str, str],
        initial_pos: int,
        total_file_bytes: int | None,
        expected_etag: str | None,
        max_header_bytes: int = _MAX_GGUF_HEADER_BYTES,
        fallback_url: str | None = None,
        fallback_headers: dict[str, str] | None = None,
    ) -> None:
        self.url = url
        self.headers = headers
        self.fallback_url = fallback_url
        self.fallback_headers = fallback_headers
        self.pos = initial_pos
        self.total_file_bytes = total_file_bytes
        self.expected_etag = expected_etag
        self.max_header_bytes = max_header_bytes
        self.buf = b""
        self.buf_start = initial_pos
        self.chunk_size = 32_768  # 32 KiB -> ramps up to 4 MiB on large vocab headers
        self.bytes_downloaded = 0
        self.requests_made = 0
        self.etags_seen: list[str | None] = []
        self.sizes_seen: list[int | None] = []

    def _fill(self, min_needed: int) -> None:
        if self.pos + min_needed > self.max_header_bytes:
            raise ValueError(
                f"Remote GGUF header exceeds maximum allowed {self.max_header_bytes} bytes at offset {self.pos}"
            )
        if self.total_file_bytes is not None and self.pos + min_needed > self.total_file_bytes:
            raise ValueError(
                f"Unexpected EOF reading remote GGUF header at offset {self.pos} "
                f"(need {min_needed} bytes, file_size={self.total_file_bytes})"
            )
        # Preserve any unread tail inside the current buffer
        unread = b""
        buf_end = self.buf_start + len(self.buf)
        if self.buf_start <= self.pos < buf_end:
            unread = self.buf[self.pos - self.buf_start :]
            fetch_start = buf_end
        else:
            fetch_start = self.pos

        need_more = max(min_needed - len(unread), self.chunk_size)
        fetch_end = fetch_start + need_more - 1
        if self.total_file_bytes is not None:
            fetch_end = min(fetch_end, self.total_file_bytes - 1)
        fetch_end = min(fetch_end, self.max_header_bytes - 1)
        if fetch_end < fetch_start:
            raise ValueError(f"Unexpected EOF reading remote GGUF header at offset {self.pos}")

        chunk, sz, etag, final_url = _fetch_range_resolved(
            self.url,
            fetch_start,
            fetch_end,
            headers=self.headers,
            expected_total_size=self.total_file_bytes,
            expected_etag=self.expected_etag,
            fallback_url=self.fallback_url,
            fallback_headers=self.fallback_headers,
        )
        if final_url != self.url:
            orig = self.fallback_url or self.url
            orig_hdrs = self.fallback_headers if self.fallback_headers is not None else self.headers
            self.url = final_url
            self.headers = _strip_auth_if_cross_origin(orig, final_url, orig_hdrs)
        self.bytes_downloaded += len(chunk)
        self.requests_made += 1
        self.etags_seen.append(etag)
        self.sizes_seen.append(sz)
        if self.total_file_bytes is None and sz is not None:
            self.total_file_bytes = sz
        if self.expected_etag is None and etag is not None:
            self.expected_etag = etag

        self.buf_start = self.pos
        self.buf = unread + chunk
        # Ramp up sequential chunk size for large tokenizer metadata blocks (capped at 4 MiB)
        if self.chunk_size < 4 * 1024 * 1024:
            self.chunk_size = min(4 * 1024 * 1024, self.chunk_size * 4)

    def read_exact(self, n: int) -> bytes:
        if n < 0:
            raise ValueError(f"Negative read size in remote GGUF header: {n}")
        if n == 0:
            return b""
        buf_end = self.buf_start + len(self.buf)
        if not (self.buf_start <= self.pos and self.pos + n <= buf_end):
            self._fill(n)
        off = self.pos - self.buf_start
        out = self.buf[off : off + n]
        if len(out) != n:
            raise ValueError(f"Unexpected EOF reading remote GGUF header (wanted {n} bytes, got {len(out)})")
        self.pos += n
        return out

    def skip(self, n: int) -> None:
        if n < 0:
            raise ValueError(f"Negative skip in remote GGUF header: {n}")
        new_pos = self.pos + n
        if new_pos > self.max_header_bytes:
            raise ValueError(
                f"Remote GGUF header skip to {new_pos} exceeds maximum allowed {self.max_header_bytes} bytes"
            )
        if self.total_file_bytes is not None and new_pos > self.total_file_bytes:
            raise ValueError(
                f"Remote GGUF header skip to {new_pos} exceeds file size {self.total_file_bytes}"
            )
        self.pos = new_pos
        # Drop old buffer if we jumped outside it so skipped scalar arrays are never downloaded
        if not (self.buf_start <= self.pos <= self.buf_start + len(self.buf)):
            self.buf = b""
            self.buf_start = self.pos

    def read_str(self) -> str:
        n = struct.unpack("<Q", self.read_exact(8))[0]
        if n > 16 * 1024 * 1024:
            raise ValueError(f"Implausible GGUF string length {n}")
        return self.read_exact(n).decode("utf-8", errors="replace")

    def read_kv_value(self, vtype: int) -> Any:
        if vtype in _GGUF_SCALAR_FMT:
            fmt = _GGUF_SCALAR_FMT[vtype]
            return struct.unpack(fmt, self.read_exact(struct.calcsize(fmt)))[0]
        if vtype == 8:  # STRING
            return self.read_str()
        if vtype == 9:  # ARRAY
            elem_type, count = struct.unpack("<IQ", self.read_exact(12))
            if elem_type in _GGUF_SCALAR_FMT:
                sz = struct.calcsize(_GGUF_SCALAR_FMT[elem_type])
                if count > 64:
                    self.skip(sz * count)
                    return ("__array_count__", elem_type, count)
                return [struct.unpack(_GGUF_SCALAR_FMT[elem_type], self.read_exact(sz))[0] for _ in range(count)]
            if elem_type == 8:
                if count > 64:
                    for _ in range(count):
                        slen = struct.unpack("<Q", self.read_exact(8))[0]
                        if slen > 16 * 1024 * 1024:
                            raise ValueError(f"Implausible GGUF string array element length {slen}")
                        self.skip(slen)
                    return ("__str_array_count__", count)
                return [self.read_str() for _ in range(count)]
            return [self.read_kv_value(elem_type) for _ in range(count)]
        raise ValueError(f"Unsupported GGUF metadata value type: {vtype}")


def _ggml_scales_per_block(gtype: int) -> int:
    if gtype in _GGML_INT_TYPES or gtype in (0, 1, 28, 30, _GGML_TYPE_F8_E4M3):
        return 0
    if gtype == _GGML_TYPE_NVFP4:
        return 4
    if gtype in (_GGML_TYPE_MXFP4, _GGML_TYPE_IQ1_M, 15):
        return 1
    spec = GGML_TYPES.get(gtype)
    if spec is None:
        return 0
    return len(spec[3])


def _scan_gguf_slice(
    raw: np.ndarray,
    gtype: int,
    blk_bytes: int,
    scale_offsets: tuple[int, ...],
) -> dict[str, int]:
    """Scan a fetched byte slice of a GGUF tensor (float elements or contiguous quantized super-blocks)."""
    out = {
        "nan": 0,
        "pos_inf": 0,
        "neg_inf": 0,
        "nonfinite": 0,
        "invalid_sign": 0,
        "zero": 0,
        "subnormal": 0,
        "blocks": 0,
        "scales": 0,
    }
    if raw.size == 0:
        return out
    if gtype in _GGML_INT_TYPES:
        return out
    if gtype == 0:  # F32
        arr = raw.view("<f4")
        out["nan"] = int(np.count_nonzero(np.isnan(arr)))
        out["pos_inf"] = int(np.count_nonzero(np.isposinf(arr)))
        out["neg_inf"] = int(np.count_nonzero(np.isneginf(arr)))
        out["nonfinite"] = out["nan"] + out["pos_inf"] + out["neg_inf"]
        return out
    if gtype == 1:  # F16
        st = _scan_fp16_u16(raw.view("<u2"))
        out.update({k: st[k] for k in ("nan", "pos_inf", "neg_inf", "nonfinite")})
        return out
    if gtype == 30:  # BF16
        st = _scan_bf16_u16(raw.view("<u2"))
        out.update({k: st[k] for k in ("nan", "pos_inf", "neg_inf", "nonfinite")})
        return out
    if gtype == 28:  # F64
        arr = raw.view("<f8")
        out["nan"] = int(np.count_nonzero(np.isnan(arr)))
        out["pos_inf"] = int(np.count_nonzero(np.isposinf(arr)))
        out["neg_inf"] = int(np.count_nonzero(np.isneginf(arr)))
        out["nonfinite"] = out["nan"] + out["pos_inf"] + out["neg_inf"]
        return out
    if gtype == _GGML_TYPE_F8_E4M3:
        st = _scan_f8_e4m3_u8(raw)
        out["nan"] = st["nan"]
        out["nonfinite"] = st["nan"]
        return out

    n_blocks = raw.size // blk_bytes
    blks = raw[: n_blocks * blk_bytes].reshape(n_blocks, blk_bytes)
    out["blocks"] = n_blocks

    if gtype == _GGML_TYPE_MXFP4:
        st = _scan_mxfp4_e8m0_u8(blks[:, 0])
        out["nan"] = st["nan"]
        out["nonfinite"] = st["nonfinite"]
        out["subnormal"] = st["subnormal"]
        out["scales"] = n_blocks
        return out
    if gtype == _GGML_TYPE_NVFP4:
        st = _scan_nvfp4_ue4m3_u8(blks[:, 0:4].ravel())
        out["nan"] = st["nan"]
        out["nonfinite"] = st["nonfinite"]
        out["invalid_sign"] = st["invalid_sign"]
        out["zero"] = st["zero"]
        out["subnormal"] = st["subnormal"]
        out["scales"] = n_blocks * 4
        return out
    if gtype == 15:  # Q8_K
        d_u32 = np.ascontiguousarray(blks[:, 0:4]).view("<u4").ravel()
        st = _scan_f32_u32(d_u32)
        out.update({k: st[k] for k in ("nan", "pos_inf", "neg_inf", "nonfinite", "zero", "subnormal")})
        out["scales"] = n_blocks
        return out
    if gtype == _GGML_TYPE_IQ1_M:
        u16 = _iq1_m_scales(blks)
        st = _scan_fp16_u16(u16)
        out.update({k: st[k] for k in ("nan", "pos_inf", "neg_inf", "nonfinite", "zero", "subnormal")})
        out["scales"] = n_blocks
        return out
    if scale_offsets:
        out["scales"] = n_blocks * len(scale_offsets)
        for off in scale_offsets:
            u16 = np.ascontiguousarray(blks[:, off : off + 2]).view("<u2").ravel()
            st = _scan_fp16_u16(u16)
            out["nan"] += st["nan"]
            out["pos_inf"] += st["pos_inf"]
            out["neg_inf"] += st["neg_inf"]
            out["nonfinite"] += st["nonfinite"]
            out["zero"] += st["zero"]
            out["subnormal"] += st["subnormal"]
        return out
    return out


def _scan_remote_gguf_file(
    shard_name: str,
    url: str,
    *,
    headers: dict[str, str],
    range_workers: int,
    max_full_tensor_bytes: int,
    max_sample_bytes_per_window: int,
) -> dict[str, Any]:
    """Parse a single remote GGUF v2/v3 file header and audit norms + block scales via HTTP 206 Range."""
    # Step 1: Fetch fixed 24-byte GGUF preamble (magic, version, n_tensors, n_kv)
    preamble, total_size, etag, direct_url = _fetch_range_resolved(url, 0, 23, headers=headers)
    direct_headers = _strip_auth_if_cross_origin(url, direct_url, headers)
    etags_seen: list[str | None] = [etag]
    sizes_seen: list[int | None] = [total_size]
    bytes_downloaded = len(preamble)
    requests_made = 1

    if preamble[:4] != GGUF_MAGIC:
        raise ValueError(f"{url}: invalid GGUF magic {preamble[:4]!r}")
    version, n_tensors, n_kv = struct.unpack("<IQQ", preamble[4:24])
    if version not in (2, 3):
        raise ValueError(f"{url}: unsupported GGUF version {version}")
    if n_tensors > _MAX_GGUF_TENSORS or n_kv > _MAX_GGUF_KV:
        raise ValueError(f"{url}: implausible GGUF header counts (n_tensors={n_tensors}, n_kv={n_kv})")

    # Step 2: Stream metadata KV pairs and tensor directory via adaptive HTTP 206 Range chunks
    reader = _RemoteRangeReader(
        direct_url,
        headers=direct_headers,
        initial_pos=24,
        total_file_bytes=total_size,
        expected_etag=etag,
        fallback_url=url,
        fallback_headers=headers,
    )
    metadata: dict[str, Any] = {}
    array_lengths: dict[str, int] = {}
    for _ in range(n_kv):
        key = reader.read_str()
        vtype = struct.unpack("<I", reader.read_exact(4))[0]
        val = reader.read_kv_value(vtype)
        if isinstance(val, tuple) and val and val[0] == "__str_array_count__":
            array_lengths[key] = int(val[1])
        elif isinstance(val, tuple) and val and val[0] == "__array_count__":
            array_lengths[key] = int(val[2])
        else:
            metadata[key] = val
            if isinstance(val, list):
                array_lengths[key] = len(val)

    tensors: list[dict[str, Any]] = []
    for _ in range(n_tensors):
        name = reader.read_str()
        n_dims = struct.unpack("<I", reader.read_exact(4))[0]
        if n_dims > 8:
            raise ValueError(f"{url}: implausible n_dims={n_dims} on tensor {name!r}")
        dims = list(struct.unpack(f"<{n_dims}Q", reader.read_exact(8 * n_dims)))
        ggml_type, offset = struct.unpack("<IQ", reader.read_exact(12))
        tensors.append(
            {
                "name": name,
                "dims": dims,
                "ggml_type": ggml_type,
                "offset": offset,
            }
        )

    alignment = int(metadata.get("general.alignment", 32))
    if alignment <= 0:
        raise ValueError(f"{url}: invalid GGUF alignment {alignment}")
    rem = reader.pos % alignment
    data_offset = reader.pos if rem == 0 else reader.pos + (alignment - rem)

    bytes_downloaded += reader.bytes_downloaded
    requests_made += reader.requests_made
    etags_seen.extend(reader.etags_seen)
    sizes_seen.extend(reader.sizes_seen)
    total_file_bytes = reader.total_file_bytes if reader.total_file_bytes is not None else total_size
    active_etag = reader.expected_etag or etag

    # Deterministic directory digest
    dir_digest = hashlib.sha256(
        json.dumps({"v": version, "n_kv": n_kv, "tensors": tensors}, separators=(",", ":")).encode("utf-8")
    ).hexdigest()

    # Step 3: Validate metadata & full tensor directory layout
    layout_errors: list[str] = []
    metadata_issues: list[str] = []
    if (alignment & (alignment - 1)) != 0:
        layout_errors.append(f"non-power-of-two GGUF alignment {alignment}")
    if total_file_bytes is not None and data_offset > total_file_bytes:
        layout_errors.append(f"GGUF data_offset {data_offset} exceeds total_file_bytes {total_file_bytes}")

    arch = metadata.get("general.architecture")
    split_no = metadata.get("split.no")
    split_count = metadata.get("split.count")
    if not arch and not (isinstance(split_no, int) and split_no > 0):
        metadata_issues.append("missing general.architecture metadata key")

    vocab_size = array_lengths.get("tokenizer.ggml.tokens")
    if vocab_size is not None:
        for tok_key in ("tokenizer.ggml.bos_token_id", "tokenizer.ggml.eos_token_id"):
            tid = metadata.get(tok_key)
            if isinstance(tid, int) and not isinstance(tid, bool) and (tid < 0 or tid >= vocab_size):
                metadata_issues.append(f"{tok_key}={tid} out of bounds for vocab_size={vocab_size}")

    payload_len = (total_file_bytes - data_offset) if total_file_bytes is not None else None

    type_counts: dict[str, int] = {}
    unknown_tensors: list[dict[str, Any]] = []
    seen_names: set[str] = set()
    valid_spans: list[tuple[int, int, str]] = []
    fetch_spans: list[tuple[int, int, str, dict[str, Any]]] = []

    tensors_fully_scanned = 0
    tensors_sampled = 0
    total_quant_blocks = 0
    total_scale_elements = 0

    for t in tensors:
        name = t["name"]
        gtype = t["ggml_type"]
        dims = t["dims"]
        offset = t["offset"]
        if name in seen_names:
            layout_errors.append(f"duplicate tensor name in GGUF directory: {name}")
        seen_names.add(name)

        n_elems = math.prod(dims) if dims else 0
        if gtype not in GGML_TYPES:
            tname = f"UNKNOWN_{gtype}"
            type_counts[tname] = type_counts.get(tname, 0) + 1
            unknown_tensors.append({"shard": shard_name, "name": name, "ggml_type": gtype})
            continue

        tname, blk_elems, blk_bytes, scale_offsets = GGML_TYPES[gtype]
        type_counts[tname] = type_counts.get(tname, 0) + 1

        if offset % alignment != 0:
            layout_errors.append(f"{name}: offset {offset} not aligned to general.alignment={alignment}")
            continue
        if n_elems % blk_elems != 0:
            layout_errors.append(f"{name}: elements {n_elems} not divisible by block size {blk_elems}")
            continue
        n_blocks = n_elems // blk_elems
        n_bytes = n_blocks * blk_bytes
        if payload_len is not None and offset + n_bytes > payload_len:
            layout_errors.append(f"{name}: span [{offset},{offset + n_bytes}) exceeds payload {payload_len}")
            continue
        valid_spans.append((offset, offset + n_bytes, name))

        if n_bytes == 0 or gtype in _GGML_INT_TYPES:
            tensors_fully_scanned += 1
            continue

        is_float_scalar = gtype in (0, 1, 28, 30, _GGML_TYPE_F8_E4M3)
        scales_per_blk = _ggml_scales_per_block(gtype)
        if not is_float_scalar and scales_per_blk == 0:
            unknown_tensors.append({"shard": shard_name, "name": name, "ggml_type": gtype})
            continue

        if not is_float_scalar:
            total_quant_blocks += n_blocks
            total_scale_elements += n_blocks * scales_per_blk

        abs_base = data_offset + offset
        full_limit = max_full_tensor_bytes * 4 if (is_float_scalar and len(dims) == 1) else max_full_tensor_bytes
        if n_bytes <= full_limit:
            tensors_fully_scanned += 1
            fetch_spans.append(
                (
                    abs_base,
                    abs_base + n_bytes,
                    name,
                    {
                        "gtype": gtype,
                        "tname": tname,
                        "blk_bytes": blk_bytes,
                        "scale_offsets": scale_offsets,
                        "is_float": is_float_scalar,
                        "total_scales": n_blocks * scales_per_blk if not is_float_scalar else n_elems,
                        "mode": "full",
                    },
                )
            )
        else:
            # Deterministic strided boundary (+ midpoint for huge >= 32 MiB tensors) sampling
            win_blocks = max(1, min(n_blocks, max_sample_bytes_per_window // blk_bytes))
            if 2 * win_blocks >= n_blocks:
                tensors_fully_scanned += 1
                fetch_spans.append(
                    (
                        abs_base,
                        abs_base + n_bytes,
                        name,
                        {
                            "gtype": gtype,
                            "tname": tname,
                            "blk_bytes": blk_bytes,
                            "scale_offsets": scale_offsets,
                            "is_float": is_float_scalar,
                            "total_scales": n_blocks * scales_per_blk if not is_float_scalar else n_elems,
                            "mode": "full",
                        },
                    )
                )
            else:
                tensors_sampled += 1
                windows: list[tuple[int, int]] = [
                    (0, win_blocks),
                    (n_blocks - win_blocks, n_blocks),
                ]
                if n_bytes >= 32 * 1024 * 1024 and n_blocks >= 4 * win_blocks:
                    mid = (n_blocks - win_blocks) // 2
                    windows.insert(1, (mid, mid + win_blocks))
                for b_lo, b_hi in windows:
                    fetch_spans.append(
                        (
                            abs_base + b_lo * blk_bytes,
                            abs_base + b_hi * blk_bytes,
                            name,
                            {
                                "gtype": gtype,
                                "tname": tname,
                                "blk_bytes": blk_bytes,
                                "scale_offsets": scale_offsets,
                                "is_float": is_float_scalar,
                                "total_scales": n_blocks * scales_per_blk if not is_float_scalar else n_elems,
                                "mode": "strided_sample",
                            },
                        )
                    )

    # Check overlapping tensor byte spans
    prev_hi = 0
    prev_name = ""
    for lo, hi, t_name in sorted(valid_spans, key=lambda x: (x[0], x[1])):
        if lo < prev_hi:
            layout_errors.append(
                f"overlapping GGUF tensor spans: {prev_name} ends at {prev_hi} > {t_name} starts at {lo}"
            )
        if hi > prev_hi:
            prev_hi = hi
            prev_name = t_name

    # Step 4: Coalesce spans (adjacent tensor tail + next tensor head coalesce!) and fetch via HTTP 206
    groups = _coalesce_spans(fetch_spans, max_gap=65_536, max_chunk=4 * 1024 * 1024) if not layout_errors else []

    def _fetch_group(group: tuple[int, int, list[tuple[int, int, str, dict[str, Any]]]]) -> tuple[bytes, int | None, str | None]:
        g_lo, g_hi, _items = group
        data, sz, et, _ = _fetch_range_resolved(
            reader.url,
            g_lo,
            g_hi - 1,
            headers=reader.headers,
            expected_total_size=total_file_bytes,
            expected_etag=active_etag,
            fallback_url=url,
            fallback_headers=headers,
        )
        return data, sz, et

    if range_workers > 1 and len(groups) > 1:
        with ThreadPoolExecutor(max_workers=min(range_workers, len(groups))) as pool:
            fetched_groups = list(pool.map(_fetch_group, groups))
    else:
        fetched_groups = [_fetch_group(g) for g in groups]

    # Accumulate per-tensor scan counts across all fetched windows
    per_tensor: dict[str, dict[str, Any]] = {}
    checked_quant_blocks = 0
    checked_scales = 0

    for (g_lo, _g_hi, items), (chunk, g_total, g_etag) in zip(groups, fetched_groups):
        etags_seen.append(g_etag)
        sizes_seen.append(g_total)
        bytes_downloaded += len(chunk)
        requests_made += 1
        arr_u8 = np.frombuffer(chunk, dtype=np.uint8)
        for abs_lo, abs_hi, name, spec in items:
            buf = arr_u8[abs_lo - g_lo : abs_hi - g_lo]
            st = _scan_gguf_slice(buf, spec["gtype"], spec["blk_bytes"], spec["scale_offsets"])
            checked_quant_blocks += st["blocks"]
            checked_scales += st["scales"]
            acc = per_tensor.setdefault(
                name,
                {
                    "ggml_type": spec["tname"],
                    "is_float": spec["is_float"],
                    "mode": spec["mode"],
                    "total_scales": spec["total_scales"],
                    "checked_size": 0,
                    "nan": 0,
                    "pos_inf": 0,
                    "neg_inf": 0,
                    "nonfinite": 0,
                    "invalid_sign": 0,
                    "zero": 0,
                    "subnormal": 0,
                },
            )
            acc["checked_size"] += (buf.size // spec["blk_bytes"]) if spec["is_float"] else st["scales"]
            for k in ("nan", "pos_inf", "neg_inf", "nonfinite", "invalid_sign", "zero", "subnormal"):
                acc[k] += st[k]

    nonfinite_detail: dict[str, dict[str, Any]] = {}
    invalid_scale_detail: dict[str, dict[str, Any]] = {}
    zero_scale_detail: dict[str, dict[str, Any]] = {}
    subnormal_scale_detail: dict[str, dict[str, Any]] = {}
    total_nonfinite = total_nan = total_pos_inf = total_neg_inf = 0
    total_invalid_scales = total_zero_scales = total_subnormal_scales = 0

    for name, acc in per_tensor.items():
        if acc["nonfinite"] > 0:
            nonfinite_detail[name] = {
                "nonfinite": acc["nonfinite"],
                "nan": acc["nan"],
                "pos_inf": acc["pos_inf"],
                "neg_inf": acc["neg_inf"],
                "size": acc["checked_size"],
                "ggml_type": acc["ggml_type"],
                "coverage": acc["mode"],
            }
            total_nonfinite += acc["nonfinite"]
            total_nan += acc["nan"]
            total_pos_inf += acc["pos_inf"]
            total_neg_inf += acc["neg_inf"]
        if acc["invalid_sign"] > 0:
            invalid_scale_detail[name] = {
                "invalid_sign_scales": acc["invalid_sign"],
                "size": acc["checked_size"],
                "ggml_type": acc["ggml_type"],
                "coverage": acc["mode"],
            }
            total_invalid_scales += acc["invalid_sign"]
        if acc["zero"] > 0:
            zero_scale_detail[name] = {
                "zero": acc["zero"],
                "size": acc["checked_size"],
                "ggml_type": acc["ggml_type"],
                "coverage": acc["mode"],
            }
            total_zero_scales += acc["zero"]
        if acc["subnormal"] > 0:
            subnormal_scale_detail[name] = {
                "subnormal": acc["subnormal"],
                "size": acc["checked_size"],
                "ggml_type": acc["ggml_type"],
                "coverage": acc["mode"],
            }
            total_subnormal_scales += acc["subnormal"]

    object_identity_verified = bool(
        etags_seen
        and all(e is not None and e == etags_seen[0] for e in etags_seen)
        and all(sz is not None and sz == sizes_seen[0] for sz in sizes_seen)
    )
    dl_frac = (bytes_downloaded / total_file_bytes) if total_file_bytes else None

    gguf_meta = {
        "gguf_version": version,
        "architecture": arch,
        "file_type": metadata.get("general.file_type"),
        "quantization_version": metadata.get("general.quantization_version"),
        "alignment": alignment,
        "tokenizer_model": metadata.get("tokenizer.ggml.model"),
        "vocab_size": vocab_size,
        "split_no": split_no,
        "split_count": split_count,
        "metadata_issues": metadata_issues,
    }

    return {
        "file": shard_name,
        "resolved_url": url,
        "gguf_version": version,
        "architecture": arch,
        "file_type": metadata.get("general.file_type"),
        "file_bytes": total_file_bytes,
        "bytes_downloaded": bytes_downloaded,
        "downloaded_fraction": dl_frac,
        "http_range_requests": requests_made,
        "header_sha256": dir_digest,
        "etag": active_etag,
        "if_match_sent": _is_strong_etag(active_etag),
        "object_identity_verified": object_identity_verified,
        "tensor_count": len(tensors),
        "tensors_fully_scanned": tensors_fully_scanned,
        "tensors_sampled": tensors_sampled,
        "scanned_tensors": tensors_fully_scanned + tensors_sampled,
        "total_quant_blocks": total_quant_blocks,
        "checked_quant_blocks": checked_quant_blocks,
        "total_scale_elements": total_scale_elements,
        "scale_elements": checked_scales,
        "dtype_counts": type_counts,
        "unknown_tensors": unknown_tensors,
        "layout_errors": layout_errors,
        "metadata_issues": metadata_issues,
        "gguf_metadata": gguf_meta,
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
    }


def _select_default_gguf_files(gguf_files: list[str]) -> tuple[list[str], str | None]:
    """Deterministically select a single GGUF file (or split shard set) from a repo's GGUF listing."""
    non_mmproj = [f for f in gguf_files if not f.rsplit("/", 1)[-1].lower().startswith("mmproj")]
    pool = non_mmproj if non_mmproj else list(gguf_files)
    if len(pool) == 1:
        return [pool[0]], None

    # Check if every file in pool belongs to a single split GGUF set (e.g. foo-00001-of-00002.gguf)
    split_groups: dict[str, list[str]] = {}
    for f in pool:
        m = _GGUF_SPLIT_RE.match(f)
        if m:
            split_groups.setdefault(m.group(1), []).append(f)
    if len(split_groups) == 1 and sum(len(v) for v in split_groups.values()) == len(pool):
        chosen = sorted(next(iter(split_groups.values())))
        return chosen, None

    # Multiple quantizations in one repo: prefer single-file Q4_K_M / MXFP4 / IQ4_XS / Q8_0
    single_files = [f for f in pool if not _GGUF_SPLIT_RE.match(f)]
    candidates = single_files if single_files else pool
    for pref in ("Q4_K_M", "MXFP4", "IQ4_XS", "Q8_0", "Q6_K", "IQ1_M"):
        matches = sorted(f for f in candidates if pref.lower() in f.lower())
        if matches:
            return [matches[0]], matches[0]
    first = sorted(candidates)[0]
    return [first], first


def _discover_hf_gguf_files(
    org: str,
    repo: str,
    rev: str,
    *,
    token: str | None = None,
) -> tuple[list[str], str | None, int]:
    """Query HF models API at the pinned revision to list .gguf files."""
    q_org = urllib.parse.quote(org, safe="-_.~")
    q_repo = urllib.parse.quote(repo, safe="-_.~")
    q_rev = urllib.parse.quote(rev, safe="-_.~")
    api_url = f"{_HF_BASE_URL.rstrip('/')}/api/models/{q_org}/{q_repo}/revision/{q_rev}"
    headers = _build_auth_headers(api_url, token)
    obj, meta_bytes = _fetch_json_optional(
        api_url,
        headers=headers,
        max_bytes=_MAX_CONFIG_BYTES,
        label="HF model listing",
    )
    if not isinstance(obj, dict):
        return [], None, 0
    siblings = obj.get("siblings")
    if not isinstance(siblings, list):
        return [], None, meta_bytes
    raw_ggufs: list[str] = []
    for item in siblings:
        if not isinstance(item, dict):
            continue
        rf = item.get("rfilename")
        if isinstance(rf, str) and rf.lower().endswith(".gguf"):
            try:
                raw_ggufs.append(_validate_relative_repo_path(rf, require_safetensors=False))
            except ValueError:
                continue
    if not raw_ggufs:
        return [], None, meta_bytes
    selected, auto_note = _select_default_gguf_files(sorted(raw_ggufs))
    return selected, auto_note, meta_bytes


def audit_remote_gguf(
    uri: str,
    *,
    token: str | None = None,
    fail_on_zero_scales: bool = False,
    workers: int = 4,
    max_full_tensor_bytes: int = 524_288,
    max_sample_bytes_per_window: int = 16_384,
) -> dict[str, Any]:
    """Zero-download HTTP 206 Range audit of remote GGUF header, tensor directory, norms, and block scales."""
    if workers < 1:
        raise ValueError(f"workers must be >= 1, got {workers}")

    shard_targets: list[tuple[str, str]] = []
    metadata_bytes_downloaded = 0
    auto_selected_file: str | None = None
    primary_resolved_url = ""

    if uri.startswith("hf://"):
        org, repo, rev, filename = parse_hf_uri(uri)
        if filename is not None:
            if not filename.lower().endswith(".gguf"):
                raise ValueError(f"Expected .gguf filename in remote GGUF URI, got: {uri}")
            url = _hf_resolve_url(org, repo, rev, filename)
            shard_targets = [(filename, url)]
            primary_resolved_url = url
        else:
            files, auto_selected_file, meta_b = _discover_hf_gguf_files(org, repo, rev, token=token)
            metadata_bytes_downloaded += meta_b
            if not files:
                raise RuntimeError(f"No .gguf files found in remote repository {uri}")
            shard_targets = [(f, _hf_resolve_url(org, repo, rev, f)) for f in files]
            primary_resolved_url = shard_targets[0][1]
    elif uri.startswith(("http://", "https://")):
        path_part = urllib.parse.urlsplit(uri).path
        shard_label = path_part.rsplit("/", 1)[-1] or "model.gguf"
        shard_targets = [(shard_label, uri)]
        primary_resolved_url = uri
    else:
        raise ValueError(f"Expected hf:// or http(s):// GGUF URI, got: {uri}")

    n_shards = len(shard_targets)
    shard_pool_workers = min(workers, n_shards)
    per_shard_range_workers = max(1, workers // shard_pool_workers)

    def _run_shard(item: tuple[str, str]) -> dict[str, Any]:
        s_name, s_url = item
        s_headers = _build_auth_headers(s_url, token)
        return _scan_remote_gguf_file(
            s_name,
            s_url,
            headers=s_headers,
            range_workers=per_shard_range_workers,
            max_full_tensor_bytes=max_full_tensor_bytes,
            max_sample_bytes_per_window=max_sample_bytes_per_window,
        )

    if shard_pool_workers > 1:
        with ThreadPoolExecutor(max_workers=shard_pool_workers) as pool:
            shard_results = list(pool.map(_run_shard, shard_targets))
    else:
        shard_results = [_run_shard(item) for item in shard_targets]

    # Aggregate deterministically across shards
    layout_errors: list[str] = []
    metadata_issues: list[str] = []
    unknown_tensors: list[dict[str, Any]] = []
    dtype_counts: dict[str, int] = {}
    shard_summaries: list[dict[str, Any]] = []
    nonfinite_detail: dict[str, dict[str, Any]] = {}
    invalid_scale_detail: dict[str, dict[str, Any]] = {}
    zero_scale_detail: dict[str, dict[str, Any]] = {}
    subnormal_scale_detail: dict[str, dict[str, Any]] = {}
    seen_detail_keys: set[str] = set()

    total_tensors = total_fully_scanned = total_sampled = 0
    total_quant_blocks = checked_quant_blocks = 0
    total_scale_elements = checked_scale_elements = 0
    total_requests = 0
    total_bytes_downloaded = metadata_bytes_downloaded
    all_file_bytes_known = True
    total_file_bytes_acc = 0
    total_nonfinite = total_nan = total_pos_inf = total_neg_inf = 0
    total_invalid_scales = total_zero_scales = total_subnormal_scales = 0

    for sr in shard_results:
        s_name = sr["file"]
        for err in sr["layout_errors"]:
            layout_errors.append(err if n_shards == 1 else f"{s_name}: {err}")
        for mi in sr["metadata_issues"]:
            metadata_issues.append(mi if n_shards == 1 else f"{s_name}: {mi}")
        unknown_tensors.extend(sr["unknown_tensors"])
        for dt, cnt in sr["dtype_counts"].items():
            dtype_counts[dt] = dtype_counts.get(dt, 0) + cnt

        shard_key_map: dict[str, str] = {}
        all_det_names = (
            set(sr["nonfinite_detail"])
            | set(sr["invalid_scale_detail"])
            | set(sr["zero_scale_detail"])
            | set(sr["subnormal_scale_detail"])
        )
        for tn in sorted(all_det_names):
            shard_key_map[tn] = _alloc_remote_detail_key(seen_detail_keys, s_name, tn)
        for tn, det in sr["nonfinite_detail"].items():
            nonfinite_detail[shard_key_map[tn]] = det
        for tn, det in sr["invalid_scale_detail"].items():
            invalid_scale_detail[shard_key_map[tn]] = det
        for tn, det in sr["zero_scale_detail"].items():
            zero_scale_detail[shard_key_map[tn]] = det
        for tn, det in sr["subnormal_scale_detail"].items():
            subnormal_scale_detail[shard_key_map[tn]] = det

        total_tensors += sr["tensor_count"]
        total_fully_scanned += sr["tensors_fully_scanned"]
        total_sampled += sr["tensors_sampled"]
        total_quant_blocks += sr["total_quant_blocks"]
        checked_quant_blocks += sr["checked_quant_blocks"]
        total_scale_elements += sr["total_scale_elements"]
        checked_scale_elements += sr["scale_elements"]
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

        shard_summaries.append(
            {
                "file": s_name,
                "resolved_url": sr["resolved_url"],
                "gguf_version": sr["gguf_version"],
                "architecture": sr["architecture"],
                "file_type": sr["file_type"],
                "file_bytes": sr["file_bytes"],
                "bytes_downloaded": sr["bytes_downloaded"],
                "downloaded_fraction": sr["downloaded_fraction"],
                "http_range_requests": sr["http_range_requests"],
                "header_sha256": sr["header_sha256"],
                "etag": sr["etag"],
                "if_match_sent": sr["if_match_sent"],
                "object_identity_verified": sr["object_identity_verified"],
                "tensor_count": sr["tensor_count"],
                "scanned_tensors": sr["scanned_tensors"],
                "tensors_fully_scanned": sr["tensors_fully_scanned"],
                "tensors_sampled": sr["tensors_sampled"],
                "layout_errors": sr["layout_errors"],
            }
        )

    reasons: list[str] = []
    info_notes: list[str] = []
    if layout_errors:
        status = "FAIL"
        reasons.append(f"{len(layout_errors)} remote GGUF layout error(s)")
    else:
        status = "PASS_PARTIAL"

    if total_nonfinite > 0:
        status = "FAIL"
        reasons.append(
            f"{total_nonfinite:,} nonfinite remote GGUF value(s)/super-block scale(s) across "
            f"{len(nonfinite_detail)} tensor(s) (nan={total_nan:,}, +inf={total_pos_inf:,}, -inf={total_neg_inf:,})"
        )
    if total_invalid_scales > 0:
        status = "FAIL"
        reasons.append(
            f"{total_invalid_scales:,} invalid NVFP4 unsigned UE4M3 scale(s) with sign bit set across "
            f"{len(invalid_scale_detail)} remote GGUF tensor(s)"
        )
    if total_zero_scales > 0:
        if fail_on_zero_scales:
            status = "FAIL"
        elif status == "PASS_PARTIAL":
            status = "WARN"
        reasons.append(
            f"{total_zero_scales:,} exact-zero super-block scale(s) across {len(zero_scale_detail)} remote GGUF tensor(s)"
        )
    if total_subnormal_scales > 0:
        info_notes.append(
            f"{total_subnormal_scales:,} finite subnormal super-block scale(s) across "
            f"{len(subnormal_scale_detail)} remote GGUF tensor(s) (informational; finite)"
        )
    if unknown_tensors:
        if status == "PASS_PARTIAL":
            status = "WARN"
        reasons.append(
            f"{len(unknown_tensors)} remote GGUF tensor(s) skipped without a supported value check"
        )
    if metadata_issues:
        if status == "PASS_PARTIAL":
            status = "WARN"
        reasons.append(f"{len(metadata_issues)} GGUF metadata issue(s): {metadata_issues[0]}")
    if auto_selected_file is not None:
        info_notes.append(
            f"auto-selected {auto_selected_file} from multi-file GGUF repository; "
            "specify hf://org/repo@rev/<file.gguf> to audit a specific quantization"
        )

    block_cov = (checked_quant_blocks / total_quant_blocks) if total_quant_blocks > 0 else 1.0
    coverage = (
        "FULL_REMOTE_SCALES_AND_FLOATS"
        if total_sampled == 0 and not layout_errors
        else "PARTIAL_HEADER_NORMS_AND_STRIDED_BLOCK_SCALES"
    )
    if total_sampled > 0:
        reasons.append(
            f"partial coverage: remote GGUF HTTP 206 Range scan verified 100% of header/layout/alignment, "
            f"fully scanned {total_fully_scanned:,} small/norm tensor(s), and strided-sampled "
            f"{checked_quant_blocks:,}/{total_quant_blocks:,} ({block_cov:.2%}) super-blocks across "
            f"{total_sampled:,} large tensor(s)"
        )
    else:
        reasons.append(
            f"partial coverage: remote GGUF HTTP 206 Range scan checked all {checked_quant_blocks:,} "
            f"super-block scales and float tensors (quantized value bits not decoded)"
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
    primary_meta = shard_results[0]["gguf_metadata"] if shard_results else {}
    primary_header_sha256 = (
        shard_summaries[0]["header_sha256"]
        if n_shards == 1 and shard_summaries
        else hashlib.sha256(
            "".join(f"{s['file']}:{s['header_sha256'] or ''}\n" for s in shard_summaries).encode("utf-8")
        ).hexdigest()
    )
    active_etag = shard_summaries[0]["etag"] if n_shards == 1 and shard_summaries else None

    return {
        "gate": "weights",
        "format": "gguf_remote",
        "experimental": True,
        "coverage": coverage,
        "status": status,
        "target": uri,
        "resolved_url": primary_resolved_url,
        "etag": active_etag,
        "object_identity_verified": object_identity_verified,
        "gguf_metadata": primary_meta,
        "auto_selected_file": auto_selected_file,
        "reasons": reasons,
        "info_notes": info_notes,
        "layout_errors": layout_errors,
        "unknown_tensors": unknown_tensors,
        "shards": shard_summaries,
        "summary": {
            "shards": n_shards,
            "tensor_count": total_tensors,
            "scanned_tensors": total_fully_scanned + total_sampled,
            "tensors_fully_scanned": total_fully_scanned,
            "tensors_sampled": total_sampled,
            "unknown_tensor_count": len(unknown_tensors),
            "dtype_counts": dtype_counts,
            "total_quant_blocks": total_quant_blocks,
            "checked_quant_blocks": checked_quant_blocks,
            "checked_4bit_groups": checked_quant_blocks,
            "block_coverage_fraction": round(block_cov, 6),
            "total_scale_elements": total_scale_elements,
            "scale_elements": checked_scale_elements,
            "http_range_requests": total_requests,
            "bytes_downloaded": total_bytes_downloaded,
            "metadata_bytes_downloaded": metadata_bytes_downloaded,
            "total_file_bytes": total_file_bytes,
            "downloaded_fraction": frac,
            "header_sha256": primary_header_sha256,
            "architecture": primary_meta.get("architecture"),
            "file_type": primary_meta.get("file_type"),
            "vocab_size": primary_meta.get("vocab_size"),
            "nonfinite_tensors": len(nonfinite_detail),
            "nonfinite_total": total_nonfinite,
            "nan_total": total_nan,
            "pos_inf_total": total_pos_inf,
            "neg_inf_total": total_neg_inf,
            "invalid_scales": total_invalid_scales,
            "invalid_scale_tensors": len(invalid_scale_detail),
            "zero_scales": total_zero_scales,
            "zero_scale_tensors": len(zero_scale_detail),
            "subnormal_scales": total_subnormal_scales,
            "subnormal_scale_tensors": len(subnormal_scale_detail),
        },
        "nonfinite_detail": nonfinite_detail,
        "invalid_scale_detail": invalid_scale_detail,
        "zero_scale_detail": zero_scale_detail,
        "subnormal_scale_detail": subnormal_scale_detail,
    }


def _is_remote_gguf_uri(uri: str) -> bool:
    if uri.startswith("hf://"):
        try:
            _org, _repo, _rev, filename = parse_hf_uri(uri)
        except ValueError:
            return False
        return bool(filename and filename.lower().endswith(".gguf"))
    if uri.startswith(("http://", "https://")):
        path_part = urllib.parse.urlsplit(uri).path
        return path_part.lower().endswith(".gguf")
    return False


def audit_remote_weights(
    uri: str,
    *,
    token: str | None = None,
    fail_on_zero_scales: bool = False,
    workers: int = 4,
) -> dict[str, Any]:
    """Dispatch remote hf:// or http(s):// URIs to safetensors or GGUF HTTP 206 Range auditors."""
    if _is_remote_gguf_uri(uri):
        return audit_remote_gguf(
            uri,
            token=token,
            fail_on_zero_scales=fail_on_zero_scales,
            workers=workers,
        )
    try:
        return audit_remote_safetensors(
            uri,
            token=token,
            fail_on_zero_scales=fail_on_zero_scales,
            workers=workers,
        )
    except RuntimeError as exc:
        # When a bare hf://org/repo[@rev] has neither safetensors index nor model.safetensors, check for GGUF files
        if uri.startswith("hf://") and "HTTP 404" in str(exc):
            org, repo, rev, filename = parse_hf_uri(uri)
            if filename is None:
                gguf_files, _auto, _mb = _discover_hf_gguf_files(org, repo, rev, token=token)
                if gguf_files:
                    return audit_remote_gguf(
                        uri,
                        token=token,
                        fail_on_zero_scales=fail_on_zero_scales,
                        workers=workers,
                    )
        raise
