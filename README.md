# `quantcheck`

I found a loadable MLX GPTQ checkpoint containing `190,464` nonfinite scale and bias values. A second checkpoint kept nearly identical WikiText-103 perplexity (`32.37131954 → 32.37132035`) after two tied delimiter rows were modified, yet `30` of `64` no-thinking chat replies opened with `<think>` or `</think>`.

`quantcheck` grew out of investigating those failures. It is a portable pre-release integrity gate for quantized language models that separates release-blocking artifact checks from non-blocking runtime diagnostics and explicit deployment memory checks.

Live verification covers `Qwen/Qwen3-0.6B` (`c1899de`) local MLX behavioral gates on Apple Silicon (`MLX 0.33.0`, `mlx-lm 0.32.2`), native single-file GGUF verification on Unsloth's `Qwen3-0.6B-UD-IQ1_M.gguf` and mradermacher's `SmolLM2-135M-Instruct.i1-IQ1_M.gguf`, and a live `v0.7.0` zero-download HTTP `206` Range census across `35` pinned public 2026 Hugging Face repositories (`416` shards, `564,736` tensors, `1,533.67 GB` total across NVFP4, MXFP4, FP8, MLX, and remote GGUF checkpoints audited via `33.77 GB` transferred — `97.80%` skipped). Native GGUF v2/v3 scanning, remote `hf://` HTTP `206` Range safetensors/GGUF scanning, and OpenAI-compatible HTTP serving checks remain labeled `experimental` in JSON receipts to signal partial or format-specific coverage boundaries.

---

## What It Catches

1. **Silent nonfinite weights, scale defects & dead 4-bit groups (`quantcheck weights`, `quantcheck sweep`):**
   Stock `mlx-lm 0.32.2` GPTQ at batch size 8 wrote a loadable `335,451,112`-byte `model.safetensors` with `95,232` NaN scales, `95,232` −Inf biases across `layers.12`, `18`, and `22` `self_attn.o_proj`, and `98,304` collapsed constant-code 4-bit groups (all containing packed nibble `0`: `95,232` with nonfinite scales/biases and `3,072` column-0 groups whose scales stayed finite while NaN error propagation collapsed every packed nibble to `0`, decoding to constant nonzero `bias`). `quantcheck gate` short-circuits before importing or running MLX in `0.25 s` warm-cache (`0.47 s` cold scan). Casting `xf` to `mx.float32` at `mlx_lm/quant/gptq.py:47` fixes the batch-8 run end-to-end (`0` nonfinite, `0` dead groups, full gate `PASS`); see [`docs/mlx-gptq-nan-patch.md`](docs/mlx-gptq-nan-patch.md).

   **GGUF `IQ1_M` split-scale & subnormal separation (`v0.3.0`):** `IQ1_M` (ggml type `29`) splits its 16-bit FP16 super-block scale across the high nibbles of the final four little-endian 16-bit words (`ggml` layout). `quantcheck weights` extracts and scans those split scales (`Qwen3-0.6B-UD-IQ1_M.gguf`: `2,124,800 → 3,009,536` total scales checked, `+884,736` across `90` `IQ1_M` tensors; `SmolLM2-135M-Instruct.i1-IQ1_M.gguf`: `3,393,792 → 3,487,104`, `+93,312` across `27` `IQ1_M` tensors; all `65,536` 16-bit scale patterns verified bit-for-bit against word/scalar extraction with `0` finite-vs-nonfinite mismatches against native `ggml` decode across `16,777,216` decoded values), catches a controlled NaN at block `4092` of `blk.8.attn_k.weight` (`FAIL`, exit `2`), warns instead of silently passing on any registered layout without a value check, and cleanly separates `zero_scale_detail` (exact zeros only) from `subnormal_scale_detail` (finite subnormals only).

   **FP8 safetensors & modern GGUF (`MXFP4`, `NVFP4`, `TQ1_0`/`TQ2_0`/`PTQ1_0`, `Q1_0`/`Q2_0`, `F8_E4M3`) (`v0.5.0`):** `quantcheck` scans `F8_E4M3` (OCP E4M3FN: `0x7F`/`0xFF` NaN, no Inf), `F8_E5M2` (`0x7C`/`0xFC` ±Inf, `0x7D..0x7F`/`0xFD..0xFF` NaN), and `F8_E8M0` (`0xFF` NaN, no zero) across both local and remote `hf://` safetensors scans, and expands native GGUF coverage to all `37` `ggml_type` layouts in `ggml-org/llama.cpp` `533fce6b` (`I8`/`I16`/`I32`/`I64`, `TQ1_0`, `TQ2_0`, `PTQ1_0`, `Q1_0`, `Q2_0`, `MXFP4`, `NVFP4`, `F8_E4M3`). On synthetic fixtures and compiled `ggml-org/llama.cpp` `533fce6b4d613fcd1dc9ed64510d41608aee9cb7` (`ggml_validate_row_data()`), every block size, element size, and validation rule matched across `328,192 / 328,192` bit patterns (`MXFP4`, `F8_E4M3`, `TQ1_0`, `TQ2_0`, `Q1_0`, `Q2_0`, `PTQ1_0`) with `0` mismatches; for `NVFP4` (where `llama.cpp` `533fce6b` leaves an unimplemented `TODO` accepting all `256/256` scale bytes), `quantcheck` flags both `0x7F`/`0xFF` NaNs and `0x80..0xFE` invalid sign-bit scales (`invalid_scale_detail`).

   **2026 Hub scale conventions, config-gated MXFP4/NVFP4 safetensors, multi-shard remote `hf://` traversal, Hub sweeps & self-contained HTML reports (`v0.6.0`):**
   - Recognizes 2026 Hub scale tensor conventions (`.scales`, `.weight_scale`, `.weight_scale_inv`, `.weight_scale_2`, `.weight_global_scale`, `.input_global_scale`, `.input_scale`, `.scale`, `.scale_weight`, `.scale_input`, `.k_scale`, `.v_scale`, `.per_expert_scale`, and `_scales` such as OpenAI MXFP4 `down_proj_scales`/`gate_up_proj_scales`) without false positives on non-scale tensors (`rotary_emb.inv_freq`, `layernorm.weight`, `std_scale`).
   - **Config-gated `U8` OCP `E8M0` decoding:** When `config.json` explicitly declares MXFP4/E8M0 (`quant_method == "mxfp4"`, `mode == "mxfp4"`, `scale_format == "e8m0"`, or AMD Quark `global_quant_config.weight.scale_format == "e8m0"`), `U8` scale tensors decode as `F8_E8M0` (`0xFF` NaN, `0x00` `2^-127` subnormal); without explicit MXFP4 config, `U8` tensors are never misinterpreted as `E8M0`.
   - **Config-gated NVFP4 unsigned `UE4M3` validation:** When `config.json` explicitly declares NVFP4 (e.g. ModelOpt `NVFP4`/`W4A16_NVFP4`, compressed-tensors `nvfp4-pack-quantized`, or 4-bit float `group_size: 16`), `F8_E4M3` scale tensors are validated for negative sign-bit bytes (`0x80..0xFE` → `FAIL` in `invalid_scale_detail`, matching GGUF NVFP4 semantics) with `0` false positives across `9,359,292,755` live NVFP4 scale elements across `6` NVFP4 checkpoints (`nvidia/Qwen3.6-35B-A3B-NVFP4`, `nvidia/Gemma-4-26B-A4B-NVFP4`, `unsloth/Qwen3.6-27B-NVFP4`, `unsloth/Qwen3.8-27B-NVFP4`, `ornith-ai/Ornith-1.5-35B-A3B-NVFP4`, `nvidia/Qwen3-32B-NVFP4`).
   - **Zero-download multi-shard `hf://org/repo[@rev]` scanning:** Auto-fetches `config.json` (fail-safe on 404) and `model.safetensors.index.json` (validating `weight_map`, rejecting path traversal, detecting duplicate keys across shards and missing shards, and falling back to `model.safetensors` or auto-discovered `.gguf` files on 404), checks `tie_word_embeddings=true` + `lm_head.*` across shards, caches per-shard redirected CDN URLs (stripping `Authorization` on cross-origin hops), and scans every shard via bounded-thread HTTP `206` Range requests (`--workers`).
   - **`quantcheck sweep` & `--html-out`:** Audits lists of local or `hf://` checkpoints in parallel and renders self-contained, zero-CDN, XSS-hardened interactive HTML dashboards (`--html-out` on `weights`, `gate`, `fingerprint`, and `sweep`).

   **Remote HTTP-206 GGUF auditor, Row-Structured Dead-Neuron vs. Quantizer-Corruption MoE Forensics, and `config.json` <-> Safetensors Quantization Contract Verifier (`v0.7.0`):**
   - **Zero-download remote HTTP `206` GGUF auditing (`format="gguf_remote"`):** Point `quantcheck weights` or `quantcheck sweep` directly at `hf://org/repo@rev/file.gguf`, `https://.../model.gguf`, or a bare GGUF repo `hf://org/repo@rev`. `quantcheck` streams the GGUF v2/v3 header and tensor directory over adaptive HTTP `206` Range chunks (skipping large scalar metadata arrays without downloading them), validates every tensor's dimensions, `blk_elems` divisibility, `general.alignment` alignment, non-overlapping spans, payload bounds, and `general.architecture`/`tokenizer.ggml.*` metadata, enforces strict `ETag` + `If-Match` + `Content-Range` object-identity pinning (failing closed on HTTP `412 Precondition Failed` or HTTP `200`), fully audits small/1D norm/float/quantized tensors, and runs deterministic coalesced head+tail (+ midpoint on `>= 32 MiB` tensors) strided block-scale audits across all `37` `ggml_type` layouts (`Q4_K`, `Q8_0`, `Q6_K`, `Q4_0`, `IQ4_XS`, `IQ1_M`, `MXFP4`, `NVFP4`, `F16`/`BF16`/`F32`/`F64`/`F8_E4M3`, etc.) with explicit `checked_quant_blocks / total_quant_blocks` coverage reporting.
   - **Row-Structured Dead-Neuron vs. Quantizer-Corruption MoE Forensics (`zero_scale_forensics`):** On 2D (`[out_channels, in_blocks]`) and 3D (`[experts, out_channels, in_blocks]`) scale tensors with exact-zero scales, `quantcheck` partitions zeros into **`whole_zero_rows`** (entire output channels zeroed across every input block — base-model weight-decay dead neurons), **`whole_zero_cols`** (entire input-block columns zeroed across every output channel — e.g. `down_proj` when all 16 consecutive intermediate neurons in an NVFP4 group are dead), and **`partial_zero_blocks`** (isolated zero blocks inside active rows and columns — suspicious quantizer underflow/corruption). It groups MoE zero scales by `(layer, expert)`, verifies symmetric `gate_proj`/`up_proj` (and `w1`/`w3`) exact dead-row index matching, and detects cross-layer identical dead-row fingerprints and contiguous layer-shift runs (surfaced in JSON, CLI summaries, and the interactive HTML forensics dashboard).
   - **`config.json` <-> Safetensors Quantization Contract Verifier (`config_contract_issues`):** Inspects `config.json` `quantization_config`/`quantization` alongside safetensors headers on both local and remote `hf://` scans to catch missing declared scale tensors (FP8 `weight_scale_inv`/`weight_scale`, NVFP4 `weight_scale_2`/`weight_global_scale`, MXFP4 E8M0 scales, and static FP8 `kv_cache_scheme` `k_scale`/`v_scale`), block-size ratio mismatches (`NVFP4` 16 weights/scale, `MXFP4` 32 weights/scale across OpenAI/AMD Quark/MLX layouts, `MLX` `group_size`/`bits` with per-layer overrides, and FP8 `weight_block_size`), `modules_to_not_convert`/`ignore`/`exclude` contradictions (respecting `compressed-tensors` exact-module `ignore` semantics), and explicitly targeted modules left unquantized — achieving `0` false positives across `35` live 2026 Hub checkpoints while catching `2` real missing static FP8 KV-cache scale contracts on `nvidia/Gemma-4-26B-A4B-NVFP4` and `ornith-ai/Ornith-1.5-35B-A3B-NVFP4`.

2. **Multi-token KL drift & `<think>` leakage invisible to prose perplexity (`quantcheck kl`, `quantcheck chat`):**
   On a post-quantization sequence-tuned build (`Refined-Sequence`, `1,493` edited 4-bit codes in `<think>`/`</think>` tied rows relative to `GPTQ Refined`), 512-article WikiText-103 perplexity changed by `8.1 × 10⁻⁷`. Against unquantized BF16 across `387` continuation positions (`32` prompts), mean token-level forward KL rose `8.16×` (`8.155×` unrounded; `1.308683 / 0.160475`) vs. its `GPTQ Refined` parent (`0.1605 → 1.3087` nats, prompt-clustered 95% CI `[1.0851, 1.6176]`; opening-token KL `10.2465`, subsequent `355` positions `0.5030`), `30/64` no-thinking streamed replies started with `<think>` (`10`) or `</think>` (`20`), `7/64` (`10.9%`) looped, and `17/32` (`53.1%`) leaked on the built-in zero-overlap prompt suite.

3. **Prompt-unconstrained MCQ tail noise vs. BF16-relative order collapse (`quantcheck order`):**
   Unprefixed bare-letter MCQ prompts left even BF16 at `17.97%` median `{A,B,C,D}` probability mass (`680/2,376` both-right, `1,305` A/A on ARC-Easy). `quantcheck order` flags median letter mass `< 50%` as `UNCONSTRAINED_TAIL_NOISE` and scores paired forward/reversed accuracy with 95% Wilson CIs, tie bounds, and BF16-relative exact McNemar tests. Adding the constraining prefix `The correct answer is **` raised letter mass to `99.99%` and moved same-item ARC-Challenge (`1,406` Qs) both-right accuracy from `91 → 601` on `GPTQ Refined` and `377 → 605` on `Calibrated`.

4. **Hardware kernel drift, affine tie-break provenance, and multi-shard weight diffs separated as advisories (`quantcheck runtime`, `quantcheck fingerprint`):**
   Identical BF16 weights quantized with 4-bit group-64 affine settings diverge between MLX CPU (`std::rint`, ties-to-even, `scale = −9.5625`) and Metal (`round`, ties-away-from-zero, `scale = −8.5`) on `1,319,596 / 595,984,384` decoded values (`54,275` same-code value shifts; `6,463` code `8 → 9` shifts decoding to `0.0`), giving `0.0174` nats opening-token forward KL (`95% CI [0.0069, 0.0294]`, `~2.7–2.8%` of the magnitude of `0.62–0.65` nats opening-token 4-bit KLD) and `2/32` top-1 flips (`95% Wilson CI [1.7%, 20.2%]`). In `B=1` vs. `B=8` M5 Max batch controls, `B=1` right-padding (+8) showed `0/151,936` changed logits on prompt 0 while unpadded `B=1` vs. `B=8` shifted logits on unquantized BF16 itself (`max Δ = 0.625`). Reporting runtime drift and tie-break provenance as non-blocking advisories keeps hardware rounding separate from weight corruption.

   **Multi-shard comparison & scorecard reporting (`v0.4.0`):** `fingerprint --compare` and `gate --compare` index tensors across every local `.safetensors` shard on each side instead of comparing only shard `0`. Traversing tensors in the first checkpoint's file order with a bounded 4-shard per-side `memmap` cache cut `np.memmap` calls from `96 → 16` on an interleaved 48-layer / 8-shard layout while matching `16/16` resharded layout pairs (`56/128` changed decoded values) and detecting a controlled single-bit BF16 scale edit (`1` changed scale, `0` changed codes) in shard 2 via all `63` resulting same-code decoded-weight shifts on repacked public `Qwen3-0.6B-4bit` (`2,097,152` positions) and `Qwen3-14B-4bit` (`10,240` positions) fixtures (no defect in the published Hub models). Complete per-shard digests appear in `diff.shards_a` and `diff.shards_b`, and the `gate` Markdown scorecard reports changed codes, changed decoded values (`same code=...`), and bytewise-changed non-4-bit tensors separately so code or float changes are never masked when `changed_value_same_code == 0`.

Full experimental protocols, checkpoint provenance, and statistical tables are in [`docs/BENCHMARK_REPORT.md`](docs/BENCHMARK_REPORT.md) and [`docs/MODEL_CARD.md`](docs/MODEL_CARD.md).

Companion Hugging Face dataset: [`na-dev-12/llm-eval-quant-regressions`](https://huggingface.co/datasets/na-dev-12/llm-eval-quant-regressions) (8 configs, 4,957 rows, 5 synthetic binary fixtures; Apache-2.0 for original contributions and derived audits — see dataset `LICENSE` and card for per-subset terms) bundles the structured GGUF `IQ1_M` audit receipts, tiny synthetic safetensors/GGUF fixtures, and paired `evalcheck` regression tables.

---

## Live 2026 Frontier Hugging Face Hub Census (`v0.7.0`)

Running [`examples/sweep_public_hub.py`](examples/sweep_public_hub.py) (`quantcheck sweep`) live against `35` pinned public 2026 Hugging Face repositories spanning **NVFP4** (`6`), **MXFP4** (`4`), **FP8** (`11`), **MLX** (`6`), and **remote HTTP `206` GGUF** (`8`) audited **`1,533.67 GB`** (`1.53 TB`) of checkpoint weights (`416` shards, `564,736` tensors, `28,680,852,009` scale elements — including `9,359,292,755` NVFP4 `UE4M3` scales, `17,816,587,776` MXFP4 `E8M0` scales, and `2,592,509` GGUF super-blocks across `85.16 GB` of remote GGUFs) while transferring only **`33.77 GB`** across **`78,170`** HTTP `206` Range requests (**`97.80%`** of bytes skipped; `ETag` + `If-Match` + `Content-Range` total length verified on `35/35` targets and `model.safetensors.index.json` verified on `21/21` indexed repositories).

Across all `35` checkpoints, `quantcheck` found `0` nonfinite values and `0` invalid NVFP4 `UE4M3` negative sign bits (`27` `PASS_PARTIAL`, `8` `WARN`, `0` `FAIL`, `0` `ERROR`), and uncovered four high-signal real-world quantization & packaging findings:

- **`nvidia/Qwen3.6-35B-A3B-NVFP4` (`1355db6a`) — Row-Structured MoE Dead-Neuron vs. Partial-Block Forensics:** Out of `15,134,707` exact-zero `UE4M3` scales across `1,034` tensors (`2,052,977,142` scale elements), `zero_scale_forensics` proved **`15,133,952` (`99.995%`)** are structured dead neurons across `1,032` tensors: `118,186` whole zero rows (`15,127,808` scales across `515/515` bit-for-bit symmetric `gate_proj`/`up_proj` expert pairs, `0` asymmetric pairs; led by Layer 0 Expert 25 at `419/512` = `81.84%`) plus `3` whole zero columns (`6,144` scales on `down_proj` in Layer 0 Expert 25 and Layer 1 Expert 214 where all 16 consecutive intermediate neurons in an NVFP4 block are dead), with **`10` cross-layer identical exact-row-index fingerprint pairs** separated by `+12` layers (`layers 8..11 == 20..23` and `layers 13..18 == 25..30`). Crucially, forensics isolated the remaining **`755` (`0.005%`) partial zero blocks** inside active rows to just `2` tensors: `model.language_model.layers.13.mlp.experts.71.gate_proj.weight_scale` (`379` partial blocks across `6` rows) and `up_proj.weight_scale` (`376` partial blocks across `5` rows), alongside `1,570` finite subnormal scales across `6` tensors.
- **`ornith-ai/Ornith-1.5-35B-A3B-NVFP4` (`94e431d9`) — Subnormal-Clamped Dead-Neuron Fingerprint + Missing Static KV Scales:** Contains `0` exact-zero scales but **`15,136,273` finite `UE4M3` subnormal scales across `1,037` tensors** matching `nvidia/Qwen3.6-35B-A3B-NVFP4`'s exact dead-neuron per-expert counts (`53,632` on L0 E25, `49,280` on L0 E113, `47,488` on L1 E214, `46,592` on L0 E252) where exact-zero scales were clamped to positive subnormal, PLUS `1` `config.json` contract warning (`missing_kv_cache_scales`: declares static FP8 `kv_cache_scheme` with `dynamic=false, num_bits=8` while `k_scale`/`v_scale` tensors are absent from all `94,393` tensors).
- **`nvidia/Gemma-4-26B-A4B-NVFP4` (`a19cfe00`) — Missing Static FP8 KV-Cache Scales:** `config.json` declares static FP8 `kv_cache_scheme` (`dynamic=false, num_bits=8`), yet `0` `k_scale`/`v_scale` tensors exist across all `47,033` tensors (`missing_kv_cache_scales`, in contrast to `nvidia/Qwen3-32B-NVFP4` which includes all `128` `k_scale`/`v_scale` tensors and passes with `0` contract issues).
- **Remote HTTP `206` GGUF Audits (`8` files, `85.16 GB` total -> `260.01 MB` read, `99.69%` skipped, `2,592,509` super-blocks checked):** Caught `318` exact-zero `Q8_0` scales across `3` `ssm_beta_alpha.weight` tensors on `unsloth/Qwen4-35B-A3B-GGUF` (`UD-Q4_K_M` shard 1; `49.26 MB` read of `23.66 GB`, `99.79%` skipped) and `64` exact-zero `Q8_0` scales in `blk.1.attn_qkv.weight` on `unsloth/Qwen3.6-35B-A3B-GGUF` (`MXFP4_MOE`; `47.35 MB` read of `21.71 GB`, `99.78%` skipped); `ego-ai/Gemma-4-31B-Persona-Voice-GGUF` (`18.69 GB` -> `41.55 MB`), `unsloth/gemma-4-26B-A4B-it-GGUF` (`16.55 GB` -> `33.05 MB`), `unsloth/Qwen3.8-Flash-Next-GGUF`, `unsloth/Qwen3-0.6B-GGUF` (`UD-IQ1_M`), `ggml-org/gemma-3-1b-it-GGUF`, and `bartowski/Llama-3.2-1B-Instruct-GGUF` (`IQ4_XS`) all passed clean.
- **Additional `WARN` findings:** `mlx-community/Qwen2.5-Coder-7B-Instruct-4bit` (`019cc73c`: `133,167` finite FP16 subnormal scales in `model.embed_tokens.scales`, `133,167 / 8,515,584`), `Qwen/Qwen3-4B-Instruct-2507-FP8` (`85918040`: `1,155` subnormal scales across `7` tensors + tied `lm_head.*`), and `RedHatAI/gemma-4-26B-A4B-it-FP8-dynamic` (`24225d6f`: tied `lm_head.*`). Meanwhile, `deepseek-ai/DeepSeek-V3.2` (`163` shards, `689.48 GB` -> `191.55 MB`, `99.97%` skipped) and `amd/MiniMax-M3-MXFP4` (`59` shards, `242.67 GB` -> `13.03 GB`, `94.63%` skipped, `13,010,927,616` AMD Quark `E8M0` scales) passed with `0` nonfinite values and `0` contract issues.

<!-- LIVE_SWEEP_TABLE_START -->
| Pinned Target | Format | Shards | Tensors | Read / Total | Skipped | Verdict | Live Findings |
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

Reproduce any single pinned scan or multi-repo census without downloading full checkpoints:

```sh
# Zero-download remote GGUF header + strided block-scale audit (23.66 GB -> ~49.3 MB via HTTP 206 Range)
quantcheck weights hf://unsloth/Qwen4-35B-A3B-GGUF@e1bd2361e113c6445bcacb4f1f9c8b99e46a2dda/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf

# Config-gated NVFP4 UE4M3 sign-bit + row-structured MoE dead-neuron forensics HTML dashboard
quantcheck weights hf://nvidia/Qwen3.6-35B-A3B-NVFP4@1355db6a052410cfd62085d94b58866fd0f2c3c5 \
  --html-out qwen36-nvfp4-forensics.html

# config.json <-> safetensors quantization contract verification (catches missing static FP8 KV scales)
quantcheck weights hf://nvidia/Gemma-4-26B-A4B-NVFP4@a19cfe00be84568a6867111c9a68c9c44fdcffe6

# 42-shard FP8 MoE repo (37.46 GB total, ~30.6 MB read via HTTP 206 Range)
quantcheck weights hf://Qwen/Qwen3.6-35B-A3B-FP8@c653bba46dfa06e9658dcc0b0dc87fe4685f14a2

# Parallel multi-repo Hub sweep (mixing safetensors and remote GGUF) with interactive HTML dashboard
quantcheck sweep \
  hf://Qwen/Qwen3-14B-FP8@9a283b4a5efbc09ce247e0ae5b02b744739e525a \
  hf://nvidia/Gemma-4-26B-A4B-NVFP4@a19cfe00be84568a6867111c9a68c9c44fdcffe6 \
  hf://unsloth/Qwen3.6-35B-A3B-GGUF@a483e9e6cbd595906af30beda3187c2663a1118c/Qwen3.6-35B-A3B-MXFP4_MOE.gguf \
  --workers 6 --json-out sweep.json --md-out sweep.md --html-out sweep.html

# Reproduce the full 35-repo 2026 frontier census
python examples/sweep_public_hub.py --workers 6
```

---

## Install

Requires Python 3.10+. The core package depends only on `numpy` and ships a PEP 561 `py.typed` marker; offline safetensors/GGUF scanning, single/multi-shard HTTP `206` Range safetensors and GGUF scanning, Hub sweeps, self-contained HTML reports, OpenAI-compatible HTTP checks, offline trace grading, and `llama.cpp` memory audits run without MLX or a GPU.

Install directly from GitHub (do not run bare `pip install quantcheck`; the `quantcheck` name on PyPI belongs to an unrelated third-party package):

```sh
# Portable core install from GitHub (Linux / macOS / CI — NumPy only)
pip install "git+https://github.com/na-dev-12/quantcheck.git"

# Apple Silicon local MLX backend from GitHub (enables live kl / order / chat / runtime gates)
pip install "quantcheck[mlx] @ git+https://github.com/na-dev-12/quantcheck.git"

# Editable install from a local clone
pip install -e .
pip install -e ".[mlx]"
```

---

## GitHub Actions

Gate local `.safetensors` checkpoints, `.gguf` builds, multi-shard `hf://org/repo@<sha>` repositories, remote GGUF URLs, or Hub sweeps in CI in 5 lines:

```yaml
- uses: na-dev-12/quantcheck@v0.7.0
  with:
    target: hf://Qwen/Qwen3-14B-FP8@9a283b4a5efbc09ce247e0ae5b02b744739e525a
    html-out: quantcheck-report.html
```

The composite action targets POSIX runners (`ubuntu-latest` / `macos-latest`), installs `quantcheck` from the normalized local `$GITHUB_ACTION_PATH` into an isolated temporary virtual environment (never using the unrelated PyPI `quantcheck` package), passes all inputs strictly through `env:` variables without shell interpolation, and writes a Markdown summary to `$GITHUB_STEP_SUMMARY`. Optional inputs include `command` (`weights` default, `gate`, `fingerprint`, or `sweep`), `targets-file` (for `sweep`), `workers` (default `"4"`), `compare`, `fail-on-zero-scales`, `offline` (default `"true"` for `gate`), `json-out`, `md-out`, `html-out`, `step-summary`, `hf-token` (exported via `HF_TOKEN`, never on the CLI), `setup-python`, and `python-version`; outputs expose `status`, `exit-code`, `json-path`, `md-path`, and `html-path`.

---

## Quick Start

### Local safetensors + Apple Silicon MLX (verified on `Qwen/Qwen3-0.6B`)

```sh
# Full BF16-referenced gate with a constraining MCQ prefix (add --strict in CI to fail on WARN / PASS_PARTIAL)
quantcheck gate /path/to/quantized-ckpt \
  --ref /path/to/bf16-base \
  --prefix "The correct answer is **" \
  --strict \
  --json-out receipt.json \
  --md-out scorecard.md \
  --html-out report.html

# Sub-second zero-copy local safetensors scan (no MLX required)
quantcheck weights /path/to/quantized-ckpt --html-out weights.html

# Token-level forward KL on greedy BF16 continuations (prompt-clustered 95% CI)
quantcheck kl --ref /path/to/bf16-base --model /path/to/quantized-ckpt

# Paired forward/reversed MCQ check with prompt-validity floor & BF16 McNemar test
quantcheck order --model /path/to/quantized-ckpt --ref /path/to/bf16-base \
  --prefix "The correct answer is **"

# No-thinking control-token leakage, EOS stop health, and repetition loops
quantcheck chat --model /path/to/quantized-ckpt

# Non-blocking runtime batch control & tie-break / decoded-weight diff
quantcheck runtime --model /path/to/quantized-ckpt --ref /path/to/bf16-base
quantcheck fingerprint /path/to/quantized-ckpt --mlx-probe --compare /path/to/baseline-ckpt --html-out diff.html
```

Local `--compare` matches tensors across every safetensors file per checkpoint, validates `model.safetensors.index.json` when present (without opening paths outside discovered files), and detects shards replaced mid-comparison. Duplicate names or inconsistent file assignments stop `fingerprint` with exit 2, while `gate` records an advisory error. For every path and hash, read `shards_a` and `shards_b` under `diff` (or `runtime_diagnostics.fingerprint.diff` in `gate`), since the legacy `path_a`, `sha256_a`, `path_b` and `sha256_b` describe only file one.

### Portable & Remote Adapters (GGUF, Remote HTTP `206` GGUF, Multi-Shard `hf://` Range, Hub Sweeps & OpenAI HTTP)

JSON outputs from GGUF, remote Range, and OpenAI-compatible paths include `"experimental": true` to indicate partial-download or format-specific coverage boundaries.

```sh
# Native zero-copy GGUF v2/v3 tensor & scale scan (all 37 ggml_type layouts in llama.cpp 533fce6b: Q/K/IQ incl. IQ1_M, TQ/PTQ, MXFP4, NVFP4, F8_E4M3, F16/BF16/F32/F64, I8..I64)
quantcheck weights /path/to/model-Q4_K_M.gguf

# Zero-download remote GGUF header + strided block-scale audit via HTTP 206 Range (emits PASS_PARTIAL)
quantcheck weights hf://ego-ai/Gemma-4-31B-Persona-Voice-GGUF@9791d4282fa7ccd5ef5b24818fbcf7b20f8c50e2/Gemma-4-31B-Persona-Voice-Q4_K_M.gguf --workers 4

# Zero-download multi-shard or single-file remote safetensors scan via HTTP 206 Range (emits PASS_PARTIAL)
# Pin immutable commits with @<sha>; auto-reads config.json and model.safetensors.index.json when present.
quantcheck weights hf://Qwen/Qwen3-14B-FP8@9a283b4a5efbc09ce247e0ae5b02b744739e525a --workers 4

# Parallel multi-repo Hub sweep from a targets file with interactive HTML dashboard
quantcheck sweep --targets-file targets.txt --workers 6 --json-out sweep.json --md-out sweep.md --html-out sweep.html

# Behavioral gates against OpenAI-compatible servers (llama-server / vLLM / SGLang / Ollama)
quantcheck chat  --openai-url http://127.0.0.1:8080 --model my-model
quantcheck order --openai-url http://127.0.0.1:8080 --model my-model \
  --prefix "The correct answer is **"

# Optional opt-in deployment VRAM budget & accounting check
quantcheck memory run.log --baseline baseline.log --budget-mib 12600
```

---

## Verdict Semantics & Exit Codes

`quantcheck gate` tracks coverage across all four artifact gates (`weights`, `kl`, `order`, `chat`) and keeps `checkpoint_verdict` separate from opt-in `deployment_verdict` (`--memory-log` / `--budget-mib`):

| Status | Meaning | Default Exit | `--strict` Exit |
|---|---|---:|---:|
| `PASS` | All four artifact gates executed and passed | `0` | `0` |
| `PASS_PARTIAL` | Executed gates passed, but one or more gates were skipped, used unbound external traces, or ran with partial coverage (e.g. `--offline`, no `--ref`, GGUF/remote target, missing MLX) | `0` | `2` |
| `WARN` | Non-fatal warning (e.g. unconstrained prompt mass `< 50%`, duplicate `lm_head`, KL warn band, valid exact-zero or subnormal scale, `config.json` warning such as `missing_kv_cache_scales`, unscanned GGUF layout) | `0` | `2` |
| `FAIL` | Blocking artifact, structural quantization contract failure, or deployment budget failure | `2` | `2` |
| `ERROR` / `UNSUPPORTED` | Gate execution error, incompatible tokenizers, zero scannable remote tensors, or unrecognized status (fail-closed) | `2` | `2` |

Runtime diagnostics (`batch`, `fingerprint`) run inside exception guards so advisory errors never discard the artifact verdict or JSON receipt. When `weights` fails, `gate` short-circuits immediately without loading MLX or running downstream diagnostics.

---

## Gate Summary

| Layer | Command | Status | What It Checks |
|---|---|---|---|
| **Artifact Gate 1** | `quantcheck weights`, `sweep` | Verified on local MLX safetensors, 2 public `IQ1_M` GGUFs, synthetic FP8/GGUF fixtures, and 35 live pinned 2026 Hub repos (NVFP4/MXFP4/FP8/MLX/remote GGUF) | Bit-level NaN/+Inf/−Inf on float & FP8 safetensors (`F16`/`BF16`/`F32`/`F64`/`F8_E4M3`/`F8_E5M2`/`F8_E8M0`), config-gated MXFP4 `U8→F8_E8M0` scales (OpenAI/MLX/AMD Quark), config-gated NVFP4 `F8_E4M3→UE4M3` negative sign-bit detection (`invalid_scale_detail`), row-structured dead-neuron vs. partial-block MoE zero-scale forensics (`zero_scale_forensics`: whole zero rows, whole zero cols, partial zero blocks, `gate_proj`/`up_proj` exact-index symmetry, and cross-layer shift fingerprints), `config.json` <-> safetensors quantization contract verification (`config_contract_issues`), local and remote HTTP `206` GGUF v2/v3 scanning across all `37` `ggml_type` layouts in `llama.cpp` `533fce6b` (including split-scale `IQ1_M`, `MXFP4`, `NVFP4`, `TQ1_0`/`TQ2_0`/`PTQ1_0`, `Q1_0`/`Q2_0`, `F8_E4M3`, `I8..I64`), 14 Hub scale suffix conventions, separated exact-zero vs. finite subnormal tracking, split all-zero vs. non-zero-decoded constant-code 4-bit groups, layout span integrity, duplicate keys, and tied `lm_head` checks. Remote HTTP `206` scans validate `model.safetensors.index.json` / GGUF tensor directories, enforce exact `Content-Range` coordinates, `ETag` + `If-Match` pinning (rejecting HTTP `412` and HTTP `200`), scope `HF_TOKEN` to trusted HF HTTPS hosts with cross-origin auth stripping, and emit `PASS_PARTIAL` (or `UNSUPPORTED` if 0 eligible tensors exist). |
| **Artifact Gate 2** | `quantcheck kl` | Verified on `Qwen3-0.6B` MLX | Token-level forward $D_{\text{KL}}(P_{\text{ref}} \| Q_{\text{cand}})$ on greedy BF16 continuations with prompt-clustered 95% bootstrap CI, separate opening vs. subsequent summaries, tokenizer/vocab compatibility check, and strict RFC 8259 JSON (`allow_nan=False`). Thresholds outside `sub_2b` are unvalidated heuristics overrideable via `--max-mean-kl`. |
| **Artifact Gate 3** | `quantcheck order` | Verified on `Qwen3-0.6B` MLX & traces; `experimental` on OpenAI HTTP | Paired forward/reversed MCQ accuracy, 95% Wilson CIs, `< 50%` median letter-mass `UNCONSTRAINED_TAIL_NOISE` check, tie bounds (`first`/`last`/`unique`), and BF16-relative exact McNemar deltas. |
| **Artifact Gate 4** | `quantcheck chat` | Verified on `Qwen3-0.6B` MLX & traces; `experimental` on OpenAI HTTP | Dynamically discovered control/reasoning/tool tokens (`added_tokens_decoder`), `enable_thinking=False` leak rate + 95% Wilson CI, EOS stop count, and 3× repeating n-gram loops. |
| **Deployment Check** | `quantcheck memory` | Verified on `Qwen4-35B-A3B` `llama.cpp` logs | Opt-in `--budget-mib` and `> 2 MiB` self-accounting check (`deployment_verdict`); auxiliary GPU categories (e.g. `rotation`) log as `INFO`. |
| **Runtime Advisories** | `quantcheck runtime`, `fingerprint` | Verified on M5 Max / H200 / GB10 | Non-blocking `B=1` vs. `B=N` drift with BF16 control & right-padding check, 512-offset/row-count kernel probes, shard SHA-256 receipts, live CPU-vs-GPU tie-break witness, and multi-shard decoded-float32 vs. packed-code diff (`BF16`/`F16`/`F32`) with full per-shard provenance (`shards_a`/`shards_b`). |

---

## Scope Limits

- Live behavioral MLX multi-checkpoint validation covers one model family and size (`Qwen/Qwen3-0.6B` on Apple M5 Max), supplemented by H200 and DGX Spark GB10 kernel sweeps and `Qwen4-35B-A3B` `llama.cpp` memory logs.
- Scale-tier KL thresholds for `2B–14B` and `14B+` are unvalidated heuristic defaults until multi-scale Hub calibration runs; pass `--max-mean-kl` for explicit policy control.
- GGUF scale scanning checks super-block scales (`d`, `dmin`, `MXFP4` `E8M0`, and `NVFP4` `UE4M3` including invalid sign-bit scales in `invalid_scale_detail`) plus element-wise float/FP8 tensors (`F16`/`BF16`/`F32`/`F64`/`F8_E4M3`) and integer tensor byte spans (`I8`/`I16`/`I32`/`I64`). On remote HTTP `206` GGUF scans (`gguf_remote`), small/1D norm and float tensors are fetched in full while large quantized tensors are audited via deterministic boundary (+ midpoint on `>= 32 MiB` tensors) strided block windows with explicit `block_coverage_fraction`; run local `quantcheck weights` on disk when 100% of every super-block in a multi-GB GGUF must be inspected. For `IQ1_M`, scale scanning covers the 16-bit FP16 scale out of 448 bits per block (matching `ggml_validate_row_data` finiteness checks); compare file SHA-256 digests to catch arbitrary payload drift. In GGUF JSON output, `checked_quant_blocks` is the canonical super-block counter; `checked_4bit_groups` is retained as a legacy alias of `checked_quant_blocks` and does not imply 4-bit weights or value-bit checks. Finite GGUF subnormal scales (`FP16`/`F32`, `MXFP4` `0x00..0x01`, `NVFP4` `0x01..0x07`) are recorded in `subnormal_scale_detail` and `info_notes` without triggering `WARN`, whereas safetensors scale subnormals (including `F8_E4M3` `0x01..0x07` and `F8_E8M0` `0x00`) emit `WARN` (`exit 2` under `--strict`), and exact-zero super-block scales emit `WARN` (`exit 0` by default; `exit 2` under `--strict` or `--fail-on-zero-scales`, even when `ggml` accepts a valid zero block). Big-endian hosts remain untested.
- Local multi-shard `fingerprint --compare` and `gate --compare` scan every `.safetensors` file in each directory (expecting one checkpoint per directory, validating `model.safetensors.index.json` when present without opening index-supplied paths) and unpack MLX 4-bit triples (`U32` weights with `.scales`/`.biases`, 8 nibbles per word); non-4-bit MLX bitwidths are not separately decoded from `config.json`, and multi-GB throughput and peak RSS on 8B–70B+ sharded directories remain untested. The reusable GitHub Action requires POSIX runners (`ubuntu-latest` / `macos-latest`).
- Remote `hf://` safetensors scanning inspects headers, `config.json`, `model.safetensors.index.json`, and eligible float/scale/bias/norm tensors via HTTP `206` Range requests (emitting `PASS_PARTIAL` when clean), skipping packed integer/FP4 weight bodies and large non-scale float tensors (such as large `F8_E4M3` weight matrices). In our 35-model live Hub census (`1,533.67 GB` total), byte transfer ranged from `0.001%` (FP8 diffusion) and `0.02%–0.22%` (FP8 LLMs & large remote GGUFs) to `4.0%–9.5%` (NVFP4/MXFP4) and `10.5%–11.2%` (MLX 4-bit group-64). Run local `quantcheck weights` on disk when full packed weight bodies or large FP8 weight matrices must also be verified element-by-element.
- Passing `quantcheck` is a pre-upload integrity check, not a substitute for full generative coding, math, or long-context evaluation.

---

## Testing

```sh
pip install -e ".[dev]"
pytest -v
```

`110 passed, 2 skipped` (`112` total tests; the `2` skipped tests require local Apple Silicon MLX) plus `18/18` planted-bug mutations killed run in portable NumPy-only Linux CI across Python 3.10, 3.11, and 3.12, alongside an isolated wheel build test (verifying `LICENSE` and `py.typed`) and a live `test-action` job exercising `./` against clean/planted-NaN safetensors/GGUF fixtures and multi-target `sweep` dashboards.

## License

Copyright 2026 Nabil Azim. Licensed under the Apache License, Version 2.0 — see [LICENSE](LICENSE) and [NOTICE](NOTICE).
