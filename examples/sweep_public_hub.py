#!/usr/bin/env python3
"""Reproduce the quantcheck v0.7.0 zero-download HTTP 206 Range census across 35 pinned 2026 Hugging Face repositories."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from quantcheck.html_report import render_html_report
from quantcheck.sweep import render_sweep_markdown, run_sweep

PINNED_2026_TARGETS: tuple[str, ...] = (
    # NVFP4
    "hf://nvidia/Qwen3.6-35B-A3B-NVFP4@1355db6a052410cfd62085d94b58866fd0f2c3c5",
    "hf://nvidia/Gemma-4-26B-A4B-NVFP4@a19cfe00be84568a6867111c9a68c9c44fdcffe6",
    "hf://unsloth/Qwen3.6-27B-NVFP4@ccdaab7e68af2409599b8949a8f2685703c9bae5",
    "hf://unsloth/Qwen3.8-27B-NVFP4@f0b7c9e722f5565102fff8481c99e4d86ae099c7",
    "hf://ornith-ai/Ornith-1.5-35B-A3B-NVFP4@94e431d9cc47fa1986a7a1a4e9a80f7f118b03aa",
    "hf://nvidia/Qwen3-32B-NVFP4@16426c6eb87be9e27c14cc9fb318f9c7a5f8588c",
    # MXFP4
    "hf://openai/gpt-oss-20b@6cee5e81ee83917806bbde320786a8fb61efebee",
    "hf://openai/gpt-oss-120b@b5c939de8f754692c1647ca79fbf85e8c1e70f8a",
    "hf://mlx-community/gpt-oss-20b-MXFP4-Q8@773a7da77e569019bb0fd17a554b263738d669a3",
    "hf://amd/MiniMax-M3-MXFP4@b83d14e3d64bf373a207f3c2a7e9f0b0f1e7fc3a",
    # FP8
    "hf://deepseek-ai/DeepSeek-V3.2@a7e62ac04ecb2c0a54d736dc46601c5606cf10a6",
    "hf://Qwen/Qwen3.8-27B-FP8@c3a462cc3d38cf351f3b26cbd763469eeb74ef81",
    "hf://Qwen/Qwen3.6-35B-A3B-FP8@c653bba46dfa06e9658dcc0b0dc87fe4685f14a2",
    "hf://Qwen/Qwen3-32B-FP8@aa55da1ecc13d006e8b8e4f54579b1ea8c3db2df",
    "hf://Qwen/Qwen3-30B-A3B-FP8@d206ba732169f29bb77fbf80fc2c4b81d4d30782",
    "hf://Qwen/Qwen3-14B-FP8@9a283b4a5efbc09ce247e0ae5b02b744739e525a",
    "hf://Qwen/Qwen3-4B-Instruct-2507-FP8@8591804019c8b22094c3b5b4454e0edc05dffc98",
    "hf://RedHatAI/gemma-4-26B-A4B-it-FP8-dynamic@24225d6fc3613bb4367d1b48953d2c35722c9135",
    "hf://Lightricks/LTX-2.3-fp8/ltx-2.3-22b-distilled-fp8.safetensors@91eda216f820e5ecb3d17dc9fe3b7cdaf56b587d",
    "hf://Kijai/WanVideo_comfy_fp8_scaled/Bindweave/Wan2_1-I2V-14B-Bindweave_fp8_scaled_KJ.safetensors@033a4e487f60220b3d6e469599a6aebc46e13cee",
    "hf://black-forest-labs/FLUX.2-klein-4b-fp8/flux-2-klein-4b-fp8.safetensors@5b4408e59397a4a37ccb46afe426d8ed86379441",
    # MLX
    "hf://lmstudio-community/Qwen4-35B-A3B-MLX-4bit@6a3a6ed7b4200b658fb10b690d869272e93cb598",
    "hf://lmstudio-community/Qwen3.8-27B-MLX-4bit@6067b15cf581666a4aecf6af3afaba4bb5efc20c",
    "hf://mlx-community/Qwen2.5-Coder-7B-Instruct-4bit@019cc73c45c770444708a6dd8690c66243cc5c80",
    "hf://mlx-community/Llama-3.2-1B-Instruct-4bit@08231374eeacb049a0eade7922910865b8fce912",
    "hf://mlx-community/Qwen3-0.6B-4bit@73e3e38d981303bc594367cd910ea6eb48349da8",
    "hf://mlx-community/parakeet-tdt-0.6b-v3@ed2b7e8c15f9aaa0b5772e2efb986255eaef7e15",
    # Remote GGUF (HTTP 206 Range)
    "hf://unsloth/Qwen4-35B-A3B-GGUF@e1bd2361e113c6445bcacb4f1f9c8b99e46a2dda/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf",
    "hf://ego-ai/Gemma-4-31B-Persona-Voice-GGUF@9791d4282fa7ccd5ef5b24818fbcf7b20f8c50e2/Gemma-4-31B-Persona-Voice-Q4_K_M.gguf",
    "hf://unsloth/Qwen3.8-Flash-Next-GGUF@f5d175de2cf7f720d45d6064019a81fcf056e986/MTP/mtp-Qwen3.8-Flash-Next-Q4_K_M.gguf",
    "hf://unsloth/Qwen3.6-35B-A3B-GGUF@a483e9e6cbd595906af30beda3187c2663a1118c/Qwen3.6-35B-A3B-MXFP4_MOE.gguf",
    "hf://unsloth/gemma-4-26B-A4B-it-GGUF@c099eb48e663fd284577b04978a94ffccb261841/gemma-4-26B-A4B-it-MXFP4_MOE.gguf",
    "hf://unsloth/Qwen3-0.6B-GGUF@50968a4468ef4233ed78cd7c3de230dd1d61a56b/Qwen3-0.6B-UD-IQ1_M.gguf",
    "hf://ggml-org/gemma-3-1b-it-GGUF@f9c28bcd85737ffc5aef028638d3341d49869c27/gemma-3-1b-it-Q4_K_M.gguf",
    "hf://bartowski/Llama-3.2-1B-Instruct-GGUF@067b946cf014b7c697f3654f621d577a3e3afd1c/Llama-3.2-1B-Instruct-IQ4_XS.gguf",
)


def main() -> int:
    ap = argparse.ArgumentParser(description="Run the pinned 2026 Hugging Face Hub integrity sweep.")
    ap.add_argument("--workers", type=int, default=8, help="Parallel worker threads (default 8).")
    ap.add_argument("--json-out", type=Path, default=Path("live_hub_sweep_v070.json"))
    ap.add_argument("--md-out", type=Path, default=Path("live_hub_sweep_v070.md"))
    ap.add_argument("--html-out", type=Path, default=Path("live_hub_sweep_v070.html"))
    args = ap.parse_args()

    report = run_sweep(PINNED_2026_TARGETS, workers=args.workers)
    args.json_out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    md = render_sweep_markdown(report)
    args.md_out.write_text(md, encoding="utf-8")
    args.html_out.write_text(render_html_report(report), encoding="utf-8")
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
