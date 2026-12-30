"""Tests for optional llama.cpp memory budget & accounting audit."""

from __future__ import annotations

from quantcheck.memory import compare_llamacpp_memory_logs, parse_llamacpp_buffers

BASELINE_F16_LOG = """
load_tensors: CUDA0 model buffer size = 11074.82 MiB
llama_kv_cache: CUDA0 KV buffer size = 1280.00 MiB
llama_kv_cache: CUDA0 KV buffer size = 320.00 MiB
llama_memory_recurrent: CUDA0 RS buffer size = 63.09 MiB
llama_context: CUDA0 compute buffer size = 506.54 MiB
llama_context: CUDA_Host compute buffer size = 41.07 MiB
llama_context: CUDA_Host output buffer size = 0.95 MiB
"""

CANDIDATE_Q8_WITH_ROTATION_LOG = """
load_tensors: CUDA0 model buffer size = 11074.82 MiB
llama_kv_cache: CUDA0 KV buffer size = 680.00 MiB
llama_kv_cache: CUDA0 KV buffer size = 170.00 MiB
llama_kv_cache: CUDA0 rotation buffer size = 2.66 MiB
llama_kv_cache: CUDA0 rotation buffer size = 2.50 MiB
llama_memory_recurrent: CUDA0 RS buffer size = 63.09 MiB
llama_context: CUDA0 compute buffer size = 506.54 MiB
llama_context: CUDA_Host compute buffer size = 41.07 MiB
llama_context: CUDA_Host output buffer size = 0.95 MiB
"""


def test_auxiliary_rotation_buffers_are_info_not_false_fail() -> None:
    res = compare_llamacpp_memory_logs(BASELINE_F16_LOG, CANDIDATE_Q8_WITH_ROTATION_LOG)
    assert res["status"] == "PASS"
    assert res["summary"]["gpu_named_total_mib"] == 12499.61
    assert res["summary"]["auxiliary_gpu_categories_mib"] == {"rotation": 5.16}
    assert len(res["info_notes"]) == 1
    comp = res["comparison"]
    assert comp["kv_delta_mib"] == -750.0
    assert comp["non_kv_offset_mib"] == 5.16
    assert comp["net_gpu_delta_mib"] == -744.84


def test_explicit_vram_budget_exceeded_fails() -> None:
    res = parse_llamacpp_buffers(CANDIDATE_Q8_WITH_ROTATION_LOG, budget_mib=12495.0)
    assert res["status"] == "FAIL"
    assert "exceeds budget" in res["reasons"][0]
