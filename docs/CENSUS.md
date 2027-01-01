# Hub census (`v0.7.0`)

A scan of 35 public model repositories on the Hugging Face Hub, each pinned to a commit, using HTTP Range requests so only the scales, biases, norms and headers are read. Every verdict here is therefore `PASS_PARTIAL` or `WARN`, never `PASS`.

Running [`examples/sweep_public_hub.py`](../examples/sweep_public_hub.py) (`quantcheck sweep`) against `35` pinned public Hugging Face repositories spanning **NVFP4** (`6`), **MXFP4** (`4`), **FP8** (`11`), **MLX** (`6`), and **remote HTTP `206` GGUF** (`8`) read **`33.77 GB`** of the **`1,533.67 GB`** those files hold, over HTTP `206` Range requests. That is `2.20%` of the bytes. The other `97.80%`, mostly packed weight bodies and large non-scale float tensors, was not read and not checked. What was read covers `416` shards and `564,736` tensors, including `9,359,292,755` NVFP4 `UE4M3` scales, `17,816,587,776` MXFP4 `E8M0` scales, and `2,592,509` GGUF super-blocks across `85.16 GB` of remote GGUFs. Each file is pinned with `ETag` + `If-Match`, and every response is checked against its `Content-Range`.

In the parts it read, `quantcheck` found `0` nonfinite values and `0` invalid NVFP4 `UE4M3` negative sign bits across the `35` checkpoints (`27` `PASS_PARTIAL`, `8` `WARN`, `0` `FAIL`, `0` `ERROR`). The findings, as that run recorded them:

- **`nvidia/Qwen3.6-35B-A3B-NVFP4` (`1355db6a`), whole zero rows vs. partial zero blocks:** Out of `15,134,707` exact-zero `UE4M3` scales across `1,034` tensors (`2,052,977,142` scale elements), `zero_scale_forensics` classified **`15,133,952` (`99.995%`)** as whole zero rows or whole zero columns across `1,032` tensors, the pattern dead neurons leave: `118,186` whole zero rows (`15,127,808` scales across `515/515` bit-for-bit symmetric `gate_proj`/`up_proj` expert pairs, `0` asymmetric pairs; led by Layer 0 Expert 25 at `419/512` = `81.84%`) plus `3` whole zero columns (`6,144` scales on `down_proj` in Layer 0 Expert 25 and Layer 1 Expert 214 where all 16 consecutive intermediate neurons in an NVFP4 block are dead), with **`10` cross-layer identical exact-row-index fingerprint pairs** separated by `+12` layers (`layers 8..11 == 20..23` and `layers 13..18 == 25..30`). The remaining **`755` (`0.005%`) partial zero blocks** inside active rows sit in just `2` tensors: `model.language_model.layers.13.mlp.experts.71.gate_proj.weight_scale` (`379` partial blocks across `6` rows) and `up_proj.weight_scale` (`376` partial blocks across `5` rows), alongside `1,570` finite subnormal scales across `6` tensors. The scan reads the quantized file only, so it does not show whether those rows are also zero in the unquantized model.
- **`ornith-ai/Ornith-1.5-35B-A3B-NVFP4` (`94e431d9`), Subnormal-Clamped Dead-Neuron Fingerprint + Missing Static KV Scales:** Contains `0` exact-zero scales but **`15,136,273` finite `UE4M3` subnormal scales across `1,037` tensors** matching `nvidia/Qwen3.6-35B-A3B-NVFP4`'s exact dead-neuron per-expert counts (`53,632` on L0 E25, `49,280` on L0 E113, `47,488` on L1 E214, `46,592` on L0 E252) which is what clamping exact-zero scales to a positive subnormal would produce, plus `1` `config.json` contract warning (`missing_kv_cache_scales`: declares static FP8 `kv_cache_scheme` with `dynamic=false, num_bits=8` while `k_scale`/`v_scale` tensors are absent from all `94,393` tensors).
- **`nvidia/Gemma-4-26B-A4B-NVFP4` (`a19cfe00`), Missing Static FP8 KV-Cache Scales:** `config.json` declares static FP8 `kv_cache_scheme` (`dynamic=false, num_bits=8`), yet `0` `k_scale`/`v_scale` tensors exist across all `47,033` tensors (`missing_kv_cache_scales`, in contrast to `nvidia/Qwen3-32B-NVFP4` which includes all `128` `k_scale`/`v_scale` tensors and passes with `0` contract issues).
- **Remote HTTP `206` GGUF scans (`8` files, `85.16 GB` total -> `260.01 MB` read, `99.69%` skipped, `2,592,509` super-blocks checked):** Caught `318` exact-zero `Q8_0` scales across `3` `ssm_beta_alpha.weight` tensors on `unsloth/Qwen4-35B-A3B-GGUF` (`UD-Q4_K_M` shard 1; `49.26 MB` read of `23.66 GB`, `99.79%` skipped) and `64` exact-zero `Q8_0` scales in `blk.1.attn_qkv.weight` on `unsloth/Qwen3.6-35B-A3B-GGUF` (`MXFP4_MOE`; `47.35 MB` read of `21.71 GB`, `99.78%` skipped); `ego-ai/Gemma-4-31B-Persona-Voice-GGUF` (`18.69 GB` -> `41.55 MB`), `unsloth/gemma-4-26B-A4B-it-GGUF` (`16.55 GB` -> `33.05 MB`), `unsloth/Qwen3.8-Flash-Next-GGUF`, `unsloth/Qwen3-0.6B-GGUF` (`UD-IQ1_M`), `ggml-org/gemma-3-1b-it-GGUF`, and `bartowski/Llama-3.2-1B-Instruct-GGUF` (`IQ4_XS`) all came back `PASS_PARTIAL` with `0` nonfinite values and `0` zero scales in the blocks sampled.
- **Additional `WARN` findings:** `mlx-community/Qwen2.5-Coder-7B-Instruct-4bit` (`019cc73c`: `133,167` finite FP16 subnormal scales in `model.embed_tokens.scales`, `133,167 / 8,515,584`), `Qwen/Qwen3-4B-Instruct-2507-FP8` (`85918040`: `1,155` subnormal scales across `7` tensors + tied `lm_head.*`), and `RedHatAI/gemma-4-26B-A4B-it-FP8-dynamic` (`24225d6f`: tied `lm_head.*`). Meanwhile, `deepseek-ai/DeepSeek-V3.2` (`163` shards, `689.48 GB` -> `191.55 MB`, `99.97%` skipped) and `amd/MiniMax-M3-MXFP4` (`59` shards, `242.67 GB` -> `13.03 GB`, `94.63%` skipped, `13,010,927,616` AMD Quark `E8M0` scales) came back `PASS_PARTIAL` with `0` nonfinite values and `0` contract issues.

<!-- LIVE_SWEEP_TABLE_START -->
| Pinned Target | Format | Shards | Tensors | Read / Total | Skipped | Verdict | Findings |
|---|---|---:|---:|---|---:|---|---|
| `nvidia/Qwen3.6-35B-A3B-NVFP4@1355db6a052410cfd62085d94b58866fd0f2c3c5` | NVFP4 | 3 | 124,468 | 2.09 GB / 23.42 GB | 91.06% | `WARN` | `UE4M3` (2,052,977,142 scales); 15,134,707 zeros (118,186 whole rows, 3 cols, 755 partial); 1,570 subnormals (6 tensors) |
| `nvidia/Gemma-4-26B-A4B-NVFP4@a19cfe00be84568a6867111c9a68c9c44fdcffe6` | NVFP4 | 2 | 47,033 | 1.44 GB / 18.79 GB | 92.33% | `WARN` | `UE4M3` (1,427,485,440 scales); 1 contract (`missing_kv_cache_scales`) |
| `unsloth/Qwen3.6-27B-NVFP4@ccdaab7e68af2409599b8949a8f2685703c9bae5` | NVFP4 | 5 | 1,968 | 946.30 MB / 23.42 GB | 95.96% | `PASS_PARTIAL` | `UE4M3` (937,765,744 scales); 0 nonfinite |
| `unsloth/Qwen3.8-27B-NVFP4@f0b7c9e722f5565102fff8481c99e4d86ae099c7` | NVFP4 | 2 | 1,968 | 946.28 MB / 23.42 GB | 95.96% | `PASS_PARTIAL` | `UE4M3` (937,765,744 scales); 0 nonfinite |
| `ornith-ai/Ornith-1.5-35B-A3B-NVFP4@94e431d9cc47fa1986a7a1a4e9a80f7f118b03aa` | NVFP4 | 3 | 94,393 | 2.09 GB / 23.42 GB | 91.09% | `WARN` | `UE4M3` (2,052,946,301 scales); 1 contract (`missing_kv_cache_scales`); 15,136,273 subnormals (1,037 tensors) |
| `nvidia/Qwen3-32B-NVFP4@16426c6eb87be9e27c14cc9fb318f9c7a5f8588c` | NVFP4 | 5 | 2,179 | 1.95 GB / 20.67 GB | 90.55% | `PASS_PARTIAL` | `UE4M3` (1,950,352,384 scales); 0 nonfinite |
| `openai/gpt-oss-20b@6cee5e81ee83917806bbde320786a8fb61efebee` | MXFP4 | 3 | 459 | 597.96 MB / 13.76 GB | 95.65% | `PASS_PARTIAL` | `U8→E8M0` (597,196,800 scales); 0 nonfinite |
| `openai/gpt-oss-120b@b5c939de8f754692c1647ca79fbf85e8c1e70f8a` | MXFP4 | 15 | 687 | 3.58 GB / 65.25 GB | 94.51% | `PASS_PARTIAL` | `U8→E8M0` (3,583,180,800 scales); 0 nonfinite |
| `mlx-community/gpt-oss-20b-MXFP4-Q8@773a7da77e569019bb0fd17a554b263738d669a3` | MXFP4 | 3 | 775 | 710.40 MB / 12.08 GB | 94.12% | `PASS_PARTIAL` | `U8→E8M0` (625,282,560 scales); 0 nonfinite |
| `amd/MiniMax-M3-MXFP4@b83d14e3d64bf373a207f3c2a7e9f0b0f1e7fc3a` | MXFP4 | 59 | 45,475 | 13.03 GB / 242.67 GB | 94.63% | `PASS_PARTIAL` | `U8→E8M0` (13,010,927,616 scales); 0 nonfinite |
| `deepseek-ai/DeepSeek-V3.2@a7e62ac04ecb2c0a54d736dc46601c5606cf10a6` | FP8 | 163 | 92,425 | 191.55 MB / 689.48 GB | 99.97% | `PASS_PARTIAL` | 0 nonfinite, 0 zero/subnormal scales |
| `Qwen/Qwen3.8-27B-FP8@c3a462cc3d38cf351f3b26cbd763469eeb74ef81` | FP8 | 66 | 1,606 | 9.57 MB / 30.87 GB | 99.97% | `PASS_PARTIAL` | 0 nonfinite, 0 zero/subnormal scales |
| `Qwen/Qwen3.6-35B-A3B-FP8@c653bba46dfa06e9658dcc0b0dc87fe4685f14a2` | FP8 | 42 | 64,196 | 30.63 MB / 37.46 GB | 99.92% | `PASS_PARTIAL` | 0 nonfinite, 0 zero/subnormal scales |
| `Qwen/Qwen3-32B-FP8@aa55da1ecc13d006e8b8e4f54579b1ea8c3db2df` | FP8 | 7 | 1,155 | 5.40 MB / 34.32 GB | 99.98% | `PASS_PARTIAL` | 0 nonfinite, 0 zero/subnormal scales |
| `Qwen/Qwen3-30B-A3B-FP8@d206ba732169f29bb77fbf80fc2c4b81d4d30782` | FP8 | 7 | 37,491 | 16.41 MB / 32.45 GB | 99.95% | `PASS_PARTIAL` | 0 nonfinite, 0 zero/subnormal scales |
| `Qwen/Qwen3-14B-FP8@9a283b4a5efbc09ce247e0ae5b02b744739e525a` | FP8 | 4 | 723 | 2.61 MB / 16.33 GB | 99.98% | `PASS_PARTIAL` | 0 nonfinite, 0 zero/subnormal scales |
| `Qwen/Qwen3-4B-Instruct-2507-FP8@8591804019c8b22094c3b5b4454e0edc05dffc98` | FP8 | 1 | 651 | 917.0 KB / 5.19 GB | 99.98% | `WARN` | 1,155 subnormals (7 tensors); tied `lm_head` present |
| `RedHatAI/gemma-4-26B-A4B-it-FP8-dynamic@24225d6fc3613bb4367d1b48953d2c35722c9135` | FP8 | 1 | 24,199 | 38.58 MB / 28.64 GB | 99.87% | `WARN` | tied `lm_head` present |
| `Lightricks/LTX-2.3-fp8/ltx-2.3-22b-distilled-fp8.safetensors@91eda216f820e5ecb3d17dc9fe3b7cdaf56b587d` | FP8 | 1 | 8,871 | 50.34 MB / 29.53 GB | 99.83% | `PASS_PARTIAL` | 0 nonfinite, 0 zero/subnormal scales |
| `Kijai/WanVideo_comfy_fp8_scaled/Bindweave/Wan2_1-I2V-14B-Bindweave_fp8_scaled_KJ.safetensors@033a4e487f60220b3d6e469599a6aebc46e13cee` | FP8 | 1 | 1,788 | 22.43 MB / 17.26 GB | 99.87% | `PASS_PARTIAL` | 0 nonfinite, 0 zero/subnormal scales |
| `black-forest-labs/FLUX.2-klein-4b-fp8/flux-2-klein-4b-fp8.safetensors@5b4408e59397a4a37ccb46afe426d8ed86379441` | FP8 | 1 | 309 | 52.5 KB / 4.07 GB | >99.99% | `PASS_PARTIAL` | 0 nonfinite, 0 zero/subnormal scales |
| `lmstudio-community/Qwen4-35B-A3B-MLX-4bit@6a3a6ed7b4200b658fb10b690d869272e93cb598` | MLX 4-bit | 7 | 3,263 | 3.48 GB / 32.14 GB | 89.18% | `PASS_PARTIAL` | 0 nonfinite, 0 zero/subnormal scales |
| `lmstudio-community/Qwen3.8-27B-MLX-4bit@6067b15cf581666a4aecf6af3afaba4bb5efc20c` | MLX 4-bit | 3 | 2,180 | 1.69 GB / 16.05 GB | 89.49% | `PASS_PARTIAL` | 0 nonfinite, 0 zero/subnormal scales |
| `mlx-community/Qwen2.5-Coder-7B-Instruct-4bit@019cc73c45c770444708a6dd8690c66243cc5c80` | MLX 4-bit | 1 | 735 | 476.76 MB / 4.28 GB | 88.87% | `WARN` | 133,167 subnormals (1 tensor) |
| `mlx-community/Llama-3.2-1B-Instruct-4bit@08231374eeacb049a0eade7922910865b8fce912` | MLX 4-bit | 1 | 372 | 77.44 MB / 695.28 MB | 88.86% | `PASS_PARTIAL` | 0 nonfinite, 0 zero/subnormal scales |
| `mlx-community/Qwen3-0.6B-4bit@73e3e38d981303bc594367cd910ea6eb48349da8` | MLX 4-bit | 1 | 704 | 37.51 MB / 335.45 MB | 88.82% | `PASS_PARTIAL` | 0 nonfinite, 0 zero/subnormal scales |
| `mlx-community/parakeet-tdt-0.6b-v3@ed2b7e8c15f9aaa0b5772e2efb986255eaef7e15` | MLX | 1 | 697 | 3.40 MB / 2.51 GB | 99.86% | `PASS_PARTIAL` | 0 nonfinite, 0 zero/subnormal scales |
| `unsloth/Qwen4-35B-A3B-GGUF@e1bd2361e113c6445bcacb4f1f9c8b99e46a2dda/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf` | GGUF Remote | 1 | 911 | 49.26 MB / 23.66 GB | 99.79% | `WARN` | arch=`qwen4exp`, 532,823 blocks; 318 zero scales (3 tensors) |
| `ego-ai/Gemma-4-31B-Persona-Voice-GGUF@9791d4282fa7ccd5ef5b24818fbcf7b20f8c50e2/Gemma-4-31B-Persona-Voice-Q4_K_M.gguf` | GGUF Remote | 1 | 833 | 41.55 MB / 18.69 GB | 99.78% | `PASS_PARTIAL` | arch=`gemma4`, 110,594 blocks; 0 nonfinite |
| `unsloth/Qwen3.8-Flash-Next-GGUF@f5d175de2cf7f720d45d6064019a81fcf056e986/MTP/mtp-Qwen3.8-Flash-Next-Q4_K_M.gguf` | GGUF Remote | 1 | 34 | 12.21 MB / 2.79 GB | 99.56% | `PASS_PARTIAL` | arch=`qwen4exp`, 10,560 blocks; 0 nonfinite |
| `unsloth/Qwen3.6-35B-A3B-GGUF@a483e9e6cbd595906af30beda3187c2663a1118c/Qwen3.6-35B-A3B-MXFP4_MOE.gguf` | GGUF Remote | 1 | 733 | 47.35 MB / 21.71 GB | 99.78% | `WARN` | arch=`qwen35moe`, 480,266 blocks; 64 zero scales (1 tensor) |
| `unsloth/gemma-4-26B-A4B-it-GGUF@c099eb48e663fd284577b04978a94ffccb261841/gemma-4-26B-A4B-it-MXFP4_MOE.gguf` | GGUF Remote | 1 | 658 | 33.05 MB / 16.55 GB | 99.80% | `PASS_PARTIAL` | arch=`gemma4`, 343,490 blocks; 0 nonfinite |
| `unsloth/Qwen3-0.6B-GGUF@50968a4468ef4233ed78cd7c3de230dd1d61a56b/Qwen3-0.6B-UD-IQ1_M.gguf` | GGUF Remote | 1 | 310 | 37.64 MB / 220.75 MB | 82.95% | `PASS_PARTIAL` | arch=`qwen3`, 480,945 blocks; 0 nonfinite |
| `ggml-org/gemma-3-1b-it-GGUF@f9c28bcd85737ffc5aef028638d3341d49869c27/gemma-3-1b-it-Q4_K_M.gguf` | GGUF Remote | 1 | 340 | 23.80 MB / 806.06 MB | 97.05% | `PASS_PARTIAL` | arch=`gemma3`, 607,581 blocks; 0 nonfinite |
| `bartowski/Llama-3.2-1B-Instruct-GGUF@067b946cf014b7c697f3654f621d577a3e3afd1c/Llama-3.2-1B-Instruct-IQ4_XS.gguf` | GGUF Remote | 1 | 147 | 15.15 MB / 743.14 MB | 97.96% | `PASS_PARTIAL` | arch=`llama`, 26,250 blocks; 0 nonfinite |
<!-- LIVE_SWEEP_TABLE_END -->

## Checked again on the current code

- Adding up the table rows gives the same totals as the text: 35 rows, `416` shards, `564,736` tensors, `27` `PASS_PARTIAL` and `8` `WARN`, `9,359,292,755` NVFP4 and `17,816,587,776` MXFP4 scale elements, and `2,592,509` GGUF super-blocks. The size columns are rounded to two decimals, and they add up to `1,533.68 GB` of files and `33.77 GB` read. The Hub's own file listings at the pinned commits give `1,533,672,962,087` bytes for the `416` files, which is the `1,533.67 GB` in the text, and `85,164,745,696` bytes for the `8` GGUF files.
- On 2027-01-01 I re-ran 12 of the 35 rows with the current code: `Qwen3.8-27B-FP8`, `Qwen3-32B-FP8`, `Qwen3-14B-FP8`, `Qwen3-4B-Instruct-2507-FP8`, `FLUX.2-klein-4b-fp8`, `Llama-3.2-1B-Instruct-4bit`, `Qwen3-0.6B-4bit`, `Qwen2.5-Coder-7B-Instruct-4bit`, `parakeet-tdt-0.6b-v3`, `Qwen3-0.6B-UD-IQ1_M.gguf`, `gemma-3-1b-it-Q4_K_M.gguf` and `Llama-3.2-1B-Instruct-IQ4_XS.gguf`. All 12 gave the same verdict and tensor count as the table. The other 23 rows were not re-run.
- The newer check for finite but absurd scales and biases raised no warning on any of those 12.

## Run it yourself

Reproduce any single pinned scan or multi-repo census without downloading full checkpoints:

```sh
# Remote GGUF header + strided block-scale scan (reads ~49.3 MB of 23.66 GB via HTTP 206 Range)
quantcheck weights hf://unsloth/Qwen4-35B-A3B-GGUF@e1bd2361e113c6445bcacb4f1f9c8b99e46a2dda/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf

# Config-gated NVFP4 UE4M3 sign-bit + row-structured MoE dead-neuron analysis HTML dashboard
quantcheck weights hf://nvidia/Qwen3.6-35B-A3B-NVFP4@1355db6a052410cfd62085d94b58866fd0f2c3c5 \
  --html-out qwen36-nvfp4.html

# config.json <-> safetensors quantization contract verification (catches missing static FP8 KV scales)
quantcheck weights hf://nvidia/Gemma-4-26B-A4B-NVFP4@a19cfe00be84568a6867111c9a68c9c44fdcffe6

# 42-shard FP8 MoE repo (37.46 GB total, ~30.6 MB read via HTTP 206 Range)
quantcheck weights hf://Qwen/Qwen3.6-35B-A3B-FP8@c653bba46dfa06e9658dcc0b0dc87fe4685f14a2

# Parallel multi-repo Hub sweep (mixing safetensors and remote GGUF) with an HTML report
quantcheck sweep \
  hf://Qwen/Qwen3-14B-FP8@9a283b4a5efbc09ce247e0ae5b02b744739e525a \
  hf://nvidia/Gemma-4-26B-A4B-NVFP4@a19cfe00be84568a6867111c9a68c9c44fdcffe6 \
  hf://unsloth/Qwen3.6-35B-A3B-GGUF@a483e9e6cbd595906af30beda3187c2663a1118c/Qwen3.6-35B-A3B-MXFP4_MOE.gguf \
  --workers 6 --json-out sweep.json --md-out sweep.md --html-out sweep.html

# Re-run the full 35-repo census (reads about 34 GB)
python examples/sweep_public_hub.py --workers 6
```
