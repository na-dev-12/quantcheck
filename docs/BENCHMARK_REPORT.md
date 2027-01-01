# Benchmark & Empirical Failure-Mode Report: `quantcheck` v0.7.0

## 1. Checkpoint Provenance & Study Cohort

Multi-checkpoint experiments measured `Qwen/Qwen3-0.6B` (BF16 parent, revision `c1899de`, `1,192,099,840` tensor bytes) across **nine quantized MLX checkpoints** (eight 4-bit builds + one mixed 4/6-bit build) on Apple M5 Max (`applegpu_g17s`, `MLX 0.33.0`, `mlx-lm 0.32.2`, `NumPy 2.6.0`, Python `3.12.16`), supplemented by H200 (`MLX 0.33.0` CUDA 13) and DGX Spark GB10 kernel sweeps and `Qwen4-35B-A3B UD-IQ2_XXS` (`llama.cpp b13810`) VRAM logs.

| Checkpoint | Precision / Size (Tensor Bytes) | Provenance / Recipe | Role in Study |
|---|---:|---|---|
| **BF16 Parent** | BF16 (`1,192,099,840`) | `Qwen/Qwen3-0.6B` (`c1899de`) | Unquantized reference control |
| **Community 4-bit** | 4-bit (`335,372,288`) | `mlx-community/Qwen3-0.6B-4bit` (`73e3e38`), RTN group-64 | Public Hub baseline (note: older Jinja `chat_template` hash, identical rendered prompt IDs) |
| **Stock Mixed 4/6** | Mixed 4/6 (`350,052,352`) | `mlx-lm` `mixed_4_6` predicate, group-64 | Higher-bit stock comparator |
| **Stock GPTQ (b=1)** | 4-bit (`335,372,288`) | `mlx-lm 0.32.2` GPTQ, 128 WikiText-2 train windows (512 tok, seed 123), `batch_size=1` | Healthy GPTQ baseline |
| **GPTQ Batch-8 (broken)** | 4-bit (`335,372,288`) | Identical `mlx-lm 0.32.2` GPTQ run at default `batch_size=8` (`gptq-initial`) | Silent nonfinite failure witness (`190,464` nonfinite) |
| **GPTQ Batch-8 + FP32 cast** | 4-bit (`335,372,288`) | Identical `batch_size=8` run with ONLY `docs/mlx-gptq-nan-patch.md` applied | Isolated 1-line upstream patch verification |
| **Refit (data-free)** | 4-bit (`335,372,288`) | Data-free scale/bias refit over RTN 4-bit | ARC-Easy & WikiText-2 ablation (excluded from live KL matrix) |
| **Calibrated** | 4-bit (`335,372,288`) | Activation-calibrated 4-bit scale/bias optimization on WikiText-2 windows | Primary calibrated comparator |
| **GPTQ Refined** | 4-bit (`335,372,288`) | Two-sweep coordinate/least-squares refinement over `Stock GPTQ (b=1)` keeping tied embeddings unchanged | Lowest WikiText-2 PPL checkpoint |
| **Refined-Sequence** *(rejected)* | 4-bit (`335,372,288`) | Post-quantization sequence-trained candidate derived from **`GPTQ Refined`** (`1,493` edited 4-bit codes across tied `<think>`/`</think>` embedding rows) | Rejected fine-tuning round demonstrating WikiText blindness |

*Selection-bias note:* Seven exploratory post-baseline fine-tuning rounds were tested and rejected during development; `Refined-Sequence` is one of those rejected rounds. Built-in 32-prompt (`DEFAULT_CHAT_PROBES`) and 24-question (`DEFAULT_MCQ_PROBES`) suites were authored independently after checkpoint creation to provide zero-overlap checks alongside the held-out 64-prompt chat suite and full ARC-Easy/ARC-Challenge/MMLU panels.

---

## 2. Empirical Evidence Across Five Failure Modes

### 2.1 Silent Nonfinite GPTQ Conversion, Group Cross-Tabulation & Isolated 1-Line Patch Proof (`quantcheck weights`)

Running stock `mlx-lm 0.32.2` GPTQ on `Qwen/Qwen3-0.6B` with 128 WikiText-2 train windows (512 tokens, seed 123) at default `batch_size=8` wrote a loadable `model.safetensors` (`335,451,112` file bytes, `704` tensors).

Running `quantcheck gate` on `gptq-initial` short-circuited before loading MLX (`0.25 s` warm-cache after removing post-failure MLX fingerprint execution; `0.47 s` cold weight scan), exiting `2` (`FAIL`) with:
- **`190,464` nonfinite BF16 values** across 6 tensors: `95,232` NaNs (`31,744 / 32,768` per `scales` tensor in `layers.12`, `18`, `22` `self_attn.o_proj`) and **`95,232` −Inf values** (`31,744 / 32,768` per `biases` tensor in those same three layers).
- **`98,304 / 9,312,256` (`1.0556%`) constant-code 4-bit groups with non-zero (or nonfinite) decoded weights** across the same three projections (`32,768` groups per layer = all 32 group columns × 1,024 rows). In `quantcheck weights`, "nonzero constant-code group" means a constant-code group whose decoded weight (`scale * code + bias`) is not identically zero (distinguishing collapsed groups from legitimately all-zero rows/blocks), even when the packed nibble itself is `0`. All `98,304` affected groups contained constant zero-valued packed nibbles (`0`): `3,072` retained finite quantization parameters (decoding to constant nonzero `bias`) and `95,232` contained nonfinite parameters.

**Exact reconciliation of the `98,304 − 95,232 = 3,072` group delta:**
Direct per-group cross-tabulation of `layers.12`, `18`, and `22` `self_attn.o_proj` (`1,024 × 32` groups per layer) shows:

| Group Columns (per layer) | Scale/Bias Status | Groups Across 3 Layers | Packed 4-Bit Codes | Mechanism in `mlx_lm/quant/gptq.py` |
|---|---|---:|---|---|
| **Column 0** (`i = 0..63`) | **100% Finite** (`s ∈ [-0.025, 0.036]`, `b ∈ [-0.326, 0.198]`) | **`3,072`** (`3 × 1,024`) | **All nibble `0`** (constant) | Scales/biases computed from clean `W[:, 0:64]` before column-0 `Hinv` NaN updates overwrite `W[:, 0:64]` with NaN; `quantize()` casts NaN to `uint32(0)`, collapsing all 64 weights in every column-0 group to constant `bias` even though scales stay finite. |
| **Columns 1–31** (`i = 64..2047`) | **100% Nonfinite** (`scales = NaN`, `biases = −Inf`) | **`95,232`** (`3 × 31 × 1,024`) | **All nibble `0`** (constant) | Cross-group error update `W[:, j:] -= err @ Hinv[i:j, j:]` poisons all remaining columns before `mx.quantize()` computes their scales/biases. |

This cross-tabulation shows both why constant-code collapse and nonfinite scales are correlated manifestations of the same `Hinv` NaN failure AND why scanning packed constant-code groups still detects corruption on the `3,072` column-0 groups whose float scales remained finite.

**Gram-matrix conditioning (`mlx_lm/quant/gptq.py:47–48`):**
`Catcher.__call__` computes `self.H = self.H + xf.T @ xf` while `xf` is `bfloat16` before promoting to `float32`. Table below reports the **post-damping** minimum float64 eigenvalue of the symmetric part of $H + \lambda I$ after adding 1% diagonal damping $\lambda = 0.01 \cdot \overline{\mathrm{diag}}(H)$:

| `self_attn.o_proj` Layer | 1% Damping $\lambda$ | Batch 8 BF16 Post-Damping Min Eig | Batch 1 BF16 Post-Damping Min Eig | Cast-to-FP32 Post-Damping Min Eig | Cholesky Finite (b=8 / b=1 / fp32) |
|---:|---:|---:|---:|---:|---|
| 0 (control) | 8.51 | +6.37 | +8.84 | +9.80 | True / True / True |
| 12 | 86.66 | **−71.33** (−0.82× $\lambda$) | +127.46 | +120.58 | **False** / True / True |
| 18 | 389.00 | **−251.78** (−0.65× $\lambda$) | +313.61 | +450.61 | **False** / True / True |
| 22 | 1,045.69 | **−1,482.01** (−1.42× $\lambda$) | +949.04 | +1,209.93 | **False** / True / True |

**Isolated verification of the 1-line upstream patch ([`mlx-gptq-nan-patch.md`](mlx-gptq-nan-patch.md)):**
Re-running the exact same `batch_size=8` GPTQ build with **only** the 1-line `xf = x.flatten(0, -2).astype(mx.float32)` cast (no symmetrization or other edits) completed all 196 layers in `89.55 s`, passed disk reload parity, and cleared the full `quantcheck gate --ref base --prefix "The correct answer is **"`:

| Batch-8 GPTQ Run | Reload Parity | Nonfinite / Dead Groups | Mean Token KL (387 tok, prompt-clustered 95% CI) | Prefixed Order Smoke (24 Qs) | Chat Leaks (32 Qs) | Gate Verdict |
|---|---|---:|---|---:|---:|---|
| **Stock `mlx-lm 0.32.2` (b=8)** | Failed (`layers.12.o_proj.scales`) | `190,464` / `98,304` | *Short-circuited (`0.25 s`)* | *Short-circuited* | *Short-circuited* | **`FAIL`** |
| **Stock `mlx-lm 0.32.2` (b=1)** | Passed | `0` / `0` | `0.1692` `[0.1285, 0.2197]` (`346/387`) | `17/24` (`0` A/A) | `0/32` (`0/64` held-out) | **`PASS`** |
| **Patched b=8 (1-line FP32 cast only)** | **Passed** | **`0` / `0`** | **`0.1595`** `[0.1273, 0.1935]` (`346/387`) | **`20/24`** (`0` A/A) | **`0/32`** (`0` loops) | **`PASS`** |

For upstream production hardening, pairing the 1-line cast with `H = 0.5 * (H + H.T)` and `mx.all(mx.isfinite(Hinv))` remains good defensive practice against rank-deficient custom calibration sets.

**Cross-format weight scanners (GGUF `IQ1_M` verified on two public files; `v0.5.0` FP8 & modern GGUF types verified on synthetic fixtures + pinned `llama.cpp` oracle; `v0.7.0` multi-shard remote `hf://` safetensors & GGUF Range scanner, row-structured MoE zero-scale analysis, and `config.json` contract verifier run across 35 pinned public Hub repositories whose files total `1,533.67 GB`, of which `33.77 GB` was read):**
- **GGUF v2/v3 (`src/quantcheck/gguf.py`, `experimental=True`):** Zero-copy chunked `memmap` scanner covering all `37` `ggml_type` layouts in `ggml-org/llama.cpp` `533fce6b`, FP16 super-block `d`/`dmin` scales (`Q1_0`, `Q2_0`, `Q4_0`..`Q8_0`, `Q2_K`–`Q6_K` including `Q6_K` `d` at offset `208`, `TQ1_0`/`TQ2_0`/`PTQ1_0`, `IQ*` including split-scale `IQ1_M`), `Q8_K` F32 `d`, `MXFP4` E8M0 `e`, `NVFP4` `UE4M3` `d[4]` (NaN + invalid sign-bit `invalid_scale_detail`), element-wise `F16`/`BF16`/`F32`/`F64`/`F8_E4M3`, and integer tensor spans (`I8`..`I64`). Any registered or unrecognized layout lacking a value check records an entry in `unknown_tensors` and emits `WARN` instead of silently passing.
  - **`IQ1_M` split-scale verification (ggml type `29`, 56-byte block, `d` split across the top nibble of each of the last four little-endian 16-bit words, least significant nibble first, `ggml` layout introduced by `ikawrakow`):**
    - Verified against two unmodified Apache-2.0 public checkpoints (matching Hub SHA-256 digests) and against native `ggml_validate_row_data` (`ggml-org/llama.cpp` `68ce80193ffd7c679953756ccc2c1d6486b7ad9d`, b13815) plus `gguf-py` (`6f307ed553de21f8b0164268d3d32fafea76cef9`):

| Public / Controlled GGUF File | Tensors (`IQ1_M`) | v0.2.0 Scales Checked | v0.3.0 Scales Checked | Native `ggml` Validation | `quantcheck weights --strict` (v0.2.0 → v0.3.0) |
|---|---:|---:|---:|---|---|
| `Qwen3-0.6B-UD-IQ1_M.gguf` (Unsloth `3f253058`, original) | `310` (`90`) | `2,124,800` | **`3,009,536`** (`+884,736`) | All `310` valid | `PASS` (`0`) → `PASS` (`0`) |
| `SmolLM2-135M-Instruct.i1-IQ1_M.gguf` (mradermacher `dc91499c`, original) | `272` (`27`) | `3,393,792` | **`3,487,104`** (`+93,312`) | All `272` valid | `PASS` (`0`) → `PASS` (`0`) |
| `Qwen3-0.6B-UD-IQ1_M.gguf` (NaN copy: byte `145,875,479` `0x16 → 0x76`, block `4092` `0x1f17 → 0x7f17`) | `310` (`90`) | `2,124,800` | **`3,009,536`** | `blk.8.attn_k.weight` block `4092` invalid (`256` NaNs in `gguf-py`) | `PASS` (`0`) → **`FAIL` (`2`)** (`blk.8.attn_k.weight`, `nan=1`) |
| `Qwen3-0.6B-UD-IQ1_M.gguf` (valid-zero copy: block `4092` high nibbles cleared to `0x0000`) | `310` (`90`) | `2,124,800` | **`3,009,536`** | All `310` valid (`256` finite zeros) | `PASS` (`0`) → **`WARN` (`2`)** (default `WARN` exits `0`) |

    - **Exhaustive bit-pattern & scalar verification:** `_iq1_m_scales` recovers all `65,536` 16-bit FP16 scale patterns bit-for-bit across random non-scale bits (`0` finite-vs-nonfinite mismatches against native `ggml` decode across `16,777,216` decoded values: `2,046` NaN, `1` `+Inf`, `1` `-Inf`, `2` zeros, `2,046` subnormals), and matched an independent scalar decoder across all `978,048` `IQ1_M` scales (`884,736` Qwen3 + `93,312` SmolLM2).
    - **Subnormal vs. exact-zero separation & schema semantics:** Unmodified `Qwen3-0.6B-UD-IQ1_M.gguf` contains `40,807` finite FP16 subnormal scales across `8` non-`IQ1_M` tensors (`token_embd.weight` `Q5_K`: `40,761`, plus `7` `IQ2_XXS`/`IQ3_S` tensors). v0.3.0 separates `zero_scale_detail` (exact zeros only) from `subnormal_scale_detail` (finite subnormals only) across GGUF, local safetensors, and remote Range scanners, preventing subnormal-only tensors from inflating exact-zero warning tensor counts (`1` tensor instead of `9`). In GGUF, finite subnormal scales are logged in `info_notes` without downgrading `PASS` to `WARN`, while exact-zero super-block scales emit `WARN` (`exit 0` ordinarily, `exit 2` under `--strict` or `--fail-on-zero-scales`). In GGUF summaries, `checked_quant_blocks` is the canonical super-block counter (`1,443,328 → 2,328,064` on Qwen3); `checked_4bit_groups` is retained strictly as a legacy alias of `checked_quant_blocks`. Coverage checks `16` of `448` bits per `IQ1_M` block (scale finiteness only).
- **Partial-download single-file & multi-shard remote `hf://` Range scanner (`src/quantcheck/remote.py`, `src/quantcheck/sweep.py`, `experimental=True`):** Auto-fetches `config.json` (fail-safe on 404) and `model.safetensors.index.json` (validating `weight_map`, rejecting path traversal/absolute/backslash paths before fetching any shard, detecting duplicate keys across shards, missing shards, missing/extra keys, and wrong-shard ownership, and falling back to `model.safetensors` on 404), checks `tie_word_embeddings=true` + `lm_head.*` across shards, and scans eligible float scales/biases/norms via bounded-thread HTTP `206` Range requests (`--workers`) while validating exact `Content-Range` coordinates, `ETag`/file-size stability, duplicate-key rejection, header-length bounds, and full header span layout; refuses HTTP `200` full downloads; emits `UNSUPPORTED` if zero eligible float tensors exist, otherwise `PASS_PARTIAL` (`coverage="PARTIAL_SCALES_AND_NORMS_ONLY"`). Local `audit_weights()` mirrors the same `model.safetensors.index.json` validation on multi-shard local directories (`summary.index_verified`) and resolves per-layer MLX quantization `mode` so local 2D MLX MXFP4 `U32` weights with `U8` E8M0 scales never falsely trigger affine 4-bit dead-group failures.
  - **`v0.7.0` 35-repo Hugging Face Hub census (`examples/sweep_public_hub.py` / `quantcheck sweep`):** Scanned `35` pinned public repositories spanning NVFP4 (`6`), MXFP4 (`4`), FP8 (`11`), MLX (`6`), and remote HTTP `206` GGUF (`8`) checkpoints (`416` shards, `564,736` tensors, `28,680,852,009` scale elements) by reading **`33.77 GB`** of the **`1,533.67 GB`** those files hold, across **`78,170`** HTTP `206` Range requests (**`97.80%`** of bytes skipped and not checked; `35/35` `ETag` + `If-Match` + `Content-Range` total lengths verified; `21/21` `model.safetensors.index.json` indices verified). Across all `35` targets: `0` nonfinite values, `0` invalid NVFP4 `UE4M3` negative sign bits across `9,359,292,755` NVFP4 scale elements (`27` `PASS_PARTIAL`, `8` `WARN`, `0` `FAIL`, `0` `ERROR`). Findings:
    - `nvidia/Qwen3.6-35B-A3B-NVFP4` (`1355db6a`): `zero_scale_forensics` partitioned `15,134,707` exact-zero `UE4M3` scales across `1,034` tensors into `15,133,952` (`99.995%`) structured dead-neuron scales (`118,186` whole zero rows across `515/515` bit-for-bit symmetric `gate_proj`/`up_proj` expert pairs + `3` whole zero columns on `down_proj`, plus `10` exact-index `+12`-shifted cross-layer fingerprint pairs `L8..11 == L20..23` and `L13..18 == L25..30`) and `755` (`0.005%`) isolated partial zero blocks confined to `layers.13.mlp.experts.71` (`gate_proj`: `379` across `6` rows; `up_proj`: `376` across `5` rows).
    - `ornith-ai/Ornith-1.5-35B-A3B-NVFP4` (`94e431d9`): `0` exact-zero scales but `15,136,273` finite `UE4M3` subnormal scales across `1,037` tensors matching `Qwen3.6-35B-A3B-NVFP4`'s exact dead-neuron per-expert counts, plus `1` contract warning (`missing_kv_cache_scales`).
    - `nvidia/Gemma-4-26B-A4B-NVFP4` (`a19cfe00`): `1` contract warning (`missing_kv_cache_scales`, declares static FP8 `kv_cache_scheme` with `0` `k_scale`/`v_scale` tensors across `47,033` tensors).
    - Remote HTTP `206` GGUF (`8` files, `85.16 GB` total -> `260.01 MB` read, `2,592,509` super-blocks checked): caught `318` exact-zero `Q8_0` scales across `3` `ssm_beta_alpha.weight` tensors on `unsloth/Qwen4-35B-A3B-GGUF` (`UD-Q4_K_M` shard 1) and `64` exact-zero `Q8_0` scales on `unsloth/Qwen3.6-35B-A3B-GGUF` (`MXFP4_MOE`). The full 35-repo table is in [`CENSUS.md`](CENSUS.md). The raw JSON from that run is not in this repository.

---

### 2.2 Mean Token-Level Forward KL on Greedy Reference Continuations (`quantcheck kl`)

For each of the 32 built-in prompts (`16` task families), the unquantized BF16 reference generates a greedy continuation capped at 16 tokens (`387` total target positions = `32` opening tokens + `355` subsequent tokens). `quantcheck kl` computes the token-weighted average forward KL across all positions on that single greedy trajectory per prompt (**mean token-level forward KL on greedy reference continuations**, distinct from Monte Carlo sequence-distribution KL over sampled histories).

Confidence intervals below use **prompt-clustered ratio bootstrap** (`32` prompt clusters, `2,000` replicates, seed `42`), preserving intra-prompt correlation rather than treating tokens as independent draws. Opening tokens (`32` positions) and subsequent tokens (`355` positions) are reported separately:

| Checkpoint | Gate Status | All 387 Tokens Mean KL [Cluster 95% CI] ↓ | All Top-1 / 387 ↑ | Opening 32 Tokens Mean KL [95% CI] | Subsequent 355 Tokens Mean KL [Cluster 95% CI] | Opening Share of Total KL |
|---|---|---:|---:|---:|---:|---:|
| **Calibrated** | **`PASS`** | **`0.1309`** `[0.0927, 0.1794]` | `347/387` (`89.7%`) | `0.2928` `[0.1124, 0.5820]` | **`0.1163`** `[0.0826, 0.1564]` | 18.5% |
| **GPTQ Batch-8 + FP32 cast** | **`PASS`** | **`0.1595`** `[0.1273, 0.1935]` | `346/387` (`89.4%`) | `0.4103` `[0.2333, 0.6014]` | `0.1369` `[0.1069, 0.1694]` | 21.3% |
| **GPTQ Refined** | **`PASS`** | **`0.1605`** `[0.1261, 0.2004]` | **`349/387` (`90.2%`)** | `0.3746` `[0.2137, 0.5571]` | `0.1412` `[0.1057, 0.1803]` | 19.3% |
| **Stock Mixed 4/6** | **`PASS`** | `0.1685` `[0.1253, 0.2215]` | `344/387` (`88.9%`) | `0.4063` `[0.2078, 0.6394]` | `0.1470` `[0.1021, 0.2066]` | 19.9% |
| **Stock GPTQ (b=1)** | **`PASS`** | `0.1692` `[0.1285, 0.2197]` | `346/387` (`89.4%`) | `0.4355` `[0.2283, 0.6716]` | `0.1452` `[0.1072, 0.1890]` | 21.3% |
| **Community 4-bit** | **`PASS`** | `0.2251` `[0.1709, 0.2865]` | `333/387` (`86.0%`) | `0.6479` `[0.3477, 0.9904]` | `0.1870` `[0.1325, 0.2561]` | 23.8% |
| **Refined-Sequence** *(parent: GPTQ Refined)* | **`FAIL`** | **`1.3087`** `[1.0851, 1.6176]` | **`298/387` (`77.0%`)** | **`10.2465`** `[8.7976, 11.7410]` | **`0.5030`** `[0.3982, 0.6163]` | **64.7%** |

Key takeaways:
- Relative to its actual parent **`GPTQ Refined`** (`0.1605` nats), `Refined-Sequence` (`1.3087` nats) increased mean token KL by **`8.16×`** (`8.155×` unrounded; `1.308683 / 0.160475`) (and **`10.0×`** relative to `Calibrated`'s `0.1309`). Opening tokens accounted for `64.7%` of `Refined-Sequence`'s total KL, while subsequent 355 positions still diverged `3.56×` vs. `GPTQ Refined` (`0.5030` vs. `0.1412` nats).
- On the separate 32-prompt opening-token set drawn from the held-out 64-prompt chat suite, opening KL was `0.3076` (`Calibrated`), `0.4808` (`Mixed 4/6`), `0.7413` (`Stock GPTQ`), `0.7439` (`GPTQ Refined`), `0.7453` (`Community`), and `8.0277` (`Refined-Sequence`).
- Scale-tier thresholds (`sub_2b`: `0.35 / 1.00` nats; `mid_2b_14b_heuristic`: `0.15 / 0.45`; `large_14b_plus_heuristic`: `0.08 / 0.25`) have only been empirically checked on `0.6B`; larger tiers are unvalidated heuristic defaults and can be overridden via `--max-mean-kl`.

---

### 2.3 WikiText-2, Unprefixed ARC-Easy Stress Test, and Same-Item Prefix Controls (`quantcheck order`)

#### A. WikiText-2 & Unprefixed Bare-Letter ARC-Easy (2,376 Paired Items, Invalid-Prompt Stress Test)

| Checkpoint | WikiText-2 Test PPL ↓ | ARC-Easy Both-Right / 2,376 | ARC-Easy A-Twice / 2,365 | Δ Both-Right vs BF16 (Gains / Losses, Two-Sided Exact McNemar $p$) |
|---|---:|---:|---:|---|
| **BF16 Parent** | 28.236 | 680 (28.6%) | 1,305 (55.2%) | *Reference (`17.97%` live letter mass → `<50%` `UNCONSTRAINED_TAIL_NOISE`)* |
| **Community 4-bit** | 33.044 | 960 (40.4%) | 170 (7.2%) | `+11.78 pp` (413 / 133, $p = 2.25 \times 10^{-34}$) |
| **Stock Mixed 4/6** | 31.593 | 1,102 (46.4%) | 246 (10.4%) | `+17.76 pp` (505 / 83, $p = 9.89 \times 10^{-75}$) |
| **Stock GPTQ (b=1)** | 29.889 | 638 (26.9%) | 1,329 (56.2%) | `−1.77 pp` (153 / 195, nominal $p = 0.0278$; non-significant after Bonferroni across 6 comparisons) |
| **Refit (data-free)** | 33.033 | 1,113 (46.8%) | 257 (10.9%) | `+18.22 pp` (517 / 84, $p = 5.24 \times 10^{-77}$) |
| **Calibrated** | 31.647 | **1,165 (49.0%)** | 414 (17.5%) | `+20.41 pp` (544 / 59, $p = 2.83 \times 10^{-99}$) |
| **GPTQ Refined** | **29.606** *(58/60 test articles < Stock GPTQ)* | **478 (20.1%)** | **1,679 (71.0%)** | **`−8.50 pp`** (74 / 276, $p = 1.59 \times 10^{-28}$; `0.79%` live letter mass) |

Because the unprefixed prompt puts only `17.97%` median probability mass on `{A,B,C,D}` even for unquantized BF16 (below `quantcheck order`'s `50%` validity floor), the `478` vs. `1,165` split reflects an invalid-prompt stress test measuring sensitivity of tail formatting probabilities rather than general reasoning accuracy.

#### B. Same-Item Paired Prefix Controls (`The correct answer is **`)

Testing the **same items** with and without the five-token assistant prefix (`The correct answer is **`) isolates the prompt effect directly (BF16 was not evaluated on the 1,406-item ARC-Challenge or 560-item MMLU panels; those panels compare `GPTQ Refined` vs. `Calibrated` on identical items):

| Panel (Identical Items With vs. Without Prefix) | `GPTQ Refined` Unprefixed | `GPTQ Refined` Prefixed | `Calibrated` Unprefixed | `Calibrated` Prefixed | Prefixed Difference |
|---|---:|---:|---:|---:|---|
| **ARC-Challenge (`1,406` Qs, both-right)** | `91 / 1,406` (6.5%) | **`601 / 1,406`** (42.7%) | `377 / 1,406` (26.8%) | **`605 / 1,406`** (43.0%) | `−0.28 pp` (observed) |
| **MMLU 16-subject slice (`560` Qs, 35/subject, both-right)** | `22 / 560` (3.9%) | **`124 / 560`** (22.1%; `+18.21 pp` `[15.00, 21.43]`, 106 gains / 4 losses) | `74 / 560` (13.2%) | **`131 / 560`** (23.4%) | `−1.25 pp` `[-4.29, +1.96]` |
| **Live built-in smoke (`24` Qs, `99.99%` letter mass)** | `16 / 24` (`0.79%` mass) | **`19 / 24`** (`0` A/A) vs. BF16 `20/24` | `15 / 24` (`45.9%` mass) | **`17 / 24`** (`0` A/A) | Smoke only ($N=24$ underpowered; 4-item diff two-sided exact McNemar $p \ge 0.125$) |

On the unprefixed 24-item smoke probe, `Refined-Sequence` collapsed to `0/24` both-right and `24/24` A/A (`0.001%` median letter mass, top token `</think>`, McNemar $p = 1.53 \times 10^{-5}$ vs. BF16's `17/24`) because Qwen3's `enable_thinking=False` chat template injects `<think>\n\n</think>\n\n` immediately before the assistant turn, routing every prompt directly through the two modified tied embedding rows.

---

### 2.4 Chat-Mode Control-Token Leakage & Repetition Loops (`quantcheck chat`)

`quantcheck chat` dynamically discovers reasoning/control/tool tokens from `tokenizer.added_tokens_decoder` and scans `stream_generate(..., enable_thinking=False)` (`max_tokens=16`):

| Checkpoint | Teacher-Forced Chat NLL (64 Qs) | First-Token NLL | Leading Tags / 64 (Held-Out Suite) [95% Wilson CI] | Any Tag / 64 | Repetition Loops / 64 | EOS Stops / 64 | Built-In Zero-Overlap 32-Prompt Leaks |
|---|---:|---:|---|---:|---:|---:|---|
| **Calibrated** | 2.565 | 8.181 | `0/64` `[0.0%, 5.7%]` (`PASS`) | `0` | `0` | `31` | n/a |
| **Stock Mixed 4/6** | n/a | n/a | `0/64` `[0.0%, 5.7%]` (`PASS`) | `0` | `0` | `25` | n/a |
| **Stock GPTQ (b=1)** | n/a | n/a | `0/64` `[0.0%, 5.7%]` (`PASS`) | `0` | `0` | `30` | n/a |
| **GPTQ Batch-8 + FP32 cast** | n/a | n/a | n/a | n/a | n/a | n/a | `0/32` (`0` loops, `PASS`) |
| **Community 4-bit** | n/a | n/a | `0/64` `[0.0%, 5.7%]` (`PASS`) | `0` | `1` | `23` | n/a |
| **GPTQ Refined** | 2.872 | 9.401 | `0/64` `[0.0%, 5.7%]` (`PASS`) | `0` | `0` | `30` | n/a |
| **Refined-Sequence** | **3.824** | **13.856** | **`30/64`** `[35.2%, 58.9%]` (**`FAIL`**: `10` `<think>`, `20` `</think>`) | **`32`** | **`7`** (`10.9%`, **`FAIL`**) | `10` | **`17/32`** (`53.1%`, `4` `<think>`, `13` `</think>`, 12/16 families) |

On 512 WikiText-103 articles (`523,264` next-token targets containing zero `<think>`/`</think>` tokens), `Refined-Sequence` moved perplexity from `32.37131954` to `32.37132035` (`ΔPPL = 8.1 × 10⁻⁷`, mean loss `+2.50 × 10⁻⁸` nats, paired 95% CI `[+2.18 × 10⁻⁸, +3.05 × 10⁻⁸]`). That is a statistically distinguishable but practically negligible perplexity change (mediated by tied delimiter rows in softmax normalization) despite severe chat-mode degradation, demonstrating that conventional prose-perplexity acceptance thresholds miss this failure mode.

---

### 2.5 Batch-Size & Row-Count Kernel Drift With BF16 Control (`quantcheck runtime`)

- **H200 (`MLX 0.33.0` CUDA 13 row-count sweep):** Repeating an identical hidden vector `7` vs. `8` rows shifted logits on `15,921 / 49,152` displays and flipped `122` choices (`3` unique-winner flips; `119` tie-assisted).
- **M5 Max (24-order batch-vs-single sweep across 297 questions):** Batched vs. single-request execution flipped `177 / 7,128` choices on `GPTQ Refined`.
- **DGX Spark GB10 (512-offset cancellation sweep):** Cancelling inputs spaced `512` indices apart produced `+2⁻¹⁷ = +0.00000762939453125` at 1 and 7 rows vs. `0` at offsets `511`/`513` and `0` at 8 rows (and `0` on M5 Max).
- **Live M5 Max `quantcheck runtime` WITH BF16 control (16 MCQ prompts + prompt-0 full-vocab control across `151,936` logits):**
  - On prompt 0 (`151,936` vocabulary logits), `B=1` unpadded vs. `B=1` right-padded (+8) produced **`0 / 151,936`** changed logits (`max Δ = 0.0`) across all tested models, no padding-mask leakage observed under this configuration (not a universal guarantee across other lengths or attention implementations).
  - Unpadded `B=1` vs. `B=8` shifted `141,565–149,112 / 151,936` logits on prompt 0; across the 16-prompt MCQ suite, **BF16 itself showed `max Δ = 0.625`** (`Calibrated`/`Mixed`/`Community`/`Refined`: `0.50`, `Stock GPTQ`: `0.75`, `Refined-Sequence`: `1.0625`; `0` strict `>0.25`-margin flips across all models). Reporting batch drift as a non-blocking `ADVISORY` avoids treating normal hardware reduction-order drift as checkpoint corruption (though downstream KL/order/chat gates themselves can still be affected near ties).

---

### 2.6 Cross-Device Affine Tie-Break Divergence & Opening-Token KLD (`quantcheck fingerprint`)

- **64-weight analytical witness (`[-58.5, 76.5, 40.5] + 61 zeros`), reproduced live (`MLX 0.33.0`):** CPU (`std::rint`, ties-to-even) gives `scale = −9.5625`, col 2 `code 4 → 38.25`, col 3 `code 8 → 0.0`; Metal (`round`, ties-away-from-zero) gives `scale = −8.5`, col 2 `code 4 → 42.5`, col 3 `code 9 → 0.0`.
- **Full `Qwen/Qwen3-0.6B` census (`197` matrices, `595,984,384` positions):** `1,271,784` codes changed (`0.2134%`), `1,319,596` decoded float32 weights changed (`0.2214%`), reconciling exactly as `1,271,784 − 6,463 + 54,275 = 1,319,596` (`54,275` same-code value shifts; `6,463` code `8 → 9` shifts both decoding to `0.0`; `189,252` CPU-only zeros vs. `7,562` Metal-only zeros).
- **Live `Stock GPTQ` vs. `GPTQ Refined` diff:** `7,820,262` codes changed while **`341,382,483` weights changed decoded float32 value with the exact same 4-bit code** (via `5,254,677` scale and `5,318,389` bias refits).
- **Live downstream opening-token KL (in-memory CPU-quant vs. Metal-quant of `Qwen3-0.6B`, both inferred on Metal, 32 built-in chat prompts, opening position only):**
  - `D_KL(CPU-quant || Metal-quant)` mean = **`0.0174` nats** (`95% bootstrap CI [0.0069, 0.0294]`, median `0.0023`), with **`2/32` (`6.25%`, 95% Wilson CI `[1.7%, 20.2%]`)** top-1 greedy flips.
  - On the same 32 opening-token prompts, `D_KL(BF16 || CPU-quant)` was `0.6479` nats and `D_KL(BF16 || Metal-quant)` was `0.6229` nats. Because KL divergence is asymmetric and non-additive, `0.0174` nats is not an additive error share, but corresponds to `~2.7–2.8%` of the magnitude of those matched opening-token 4-bit KL divergences.
- **Multi-shard decoded-weight diff & scorecard verification (`v0.4.0`):**
  - Prior to `v0.4.0`, `fingerprint --compare` hashed every shard in a checkpoint directory but compared only shard `0`, and `gate` Markdown scorecards omitted code and float-tensor change counts.
  - Indexing all local `.safetensors` shards by tensor name with duplicate-name rejection, `model.safetensors.index.json` ownership validation when present (never opening index-supplied paths), mid-comparison file-replacement detection (`_ShardSet.check()`), `data_offsets` bounds checks, first-side file-order traversal, and a bounded 4-shard per-side `lru_cache` of `np.memmap` views:
    - Matched `16/16` layout pairs (vs. `1/16` previously) across single-file, one-layer-per-file, reversed layer order, and separate `.weight`/`.scales`/`.biases` files (`56/128` changed decoded values).
    - Cut `np.memmap` constructor calls from `96 → 16` on an interleaved 48-layer / 8-shard-per-side layout (`56` on mismatched interleaved-vs-consecutive layouts), while capping live cached mappings (`<= 8` across 12 shards per side in unit tests) and releasing all references on return.
    - Detected a controlled single-bit BF16 scale edit (`1` changed scale, `0` changed codes) in shard `2` via all `63` resulting same-code decoded-weight shifts on repacked public weight fixtures extracted from `mlx-community/Qwen3-0.6B-4bit` (`73e3e38`, two full attention projections, `2,097,152` positions, scale `efbb → eebb`) and `mlx-community/Qwen3-14B-4bit` (`a4d9b2d`, two key-projection rows, `10,240` positions, scale `963b → 973b`); both unmodified public checkpoints had zero defects.
    - Emits full per-shard digests in `diff.shards_a` and `diff.shards_b` (keeping `path_a`/`sha256_a`/`path_b`/`sha256_b` as legacy shard-0 fields) and surfaces `changed codes`, `changed values (same code=...)`, and `other tensors changed bytewise` separately on the `gate` Markdown scorecard.

---

### 2.7 Opt-In Deployment VRAM Budget & Accounting (`quantcheck memory`)

On `Qwen4-35B-A3B UD-IQ2_XXS` (`llama.cpp b13810`, H200, `-c 65536`), switching KV cache from F16 to Q8_0 shrank `KV` buffers by `750 MiB` while two auxiliary `rotation` buffers added `+5.16 MiB` (`2.66 + 2.50 MiB`), netting `−744.84 MiB` (`13,244.45 → 12,499.61 MiB`). Auxiliary categories log as `INFO`; explicit `--budget-mib` violations or `> 2 MiB` self-accounting mismatches set `deployment_verdict = "FAIL"` (kept separate from `checkpoint_verdict`).

---

## 3. Automated Test & Packaging Verification

- **Apple Silicon `[mlx,dev]` (`v0.4.0` baseline, Python 3.12.16):** **`83/83` passing** across 12 test modules (including live MLX tie-break and kernel probes, pre-MLX short-circuit regression test, incomplete-coverage & unbound-trace `PASS_PARTIAL` / `--strict` fail-closed tests, strict RFC 8259 JSON nonfinite KL serialization, prompt-clustered bootstrap & `<2`-cluster `null` CI guard, full-vocab & `enable_thinking`-aware tokenizer compatibility rejection, host-scoped `HF_TOKEN` / cross-origin redirect auth stripping / HTTP `206` coordinate / `ETag` / HTTP `200` rejection, `Q6_K`/`Q8_K`/`IQ1_M` (all `65,536` patterns + 168-byte v2/v3 chunk boundary)/`BF16`/`F64`/unscanned-layout/zero-alignment GGUF tests, separated exact-zero vs. subnormal scale tensor counts across GGUF/local/remote scanners, all `16/16` multi-shard diff layouts, `rows > 2048` chunk boundary + scorecard rendering, duplicate/missing/truncated shard rejection, `model.safetensors.index.json` ownership validation & replaced-shard TOCTOU rejection, bounded `memmap` cache reuse/eviction, symmetric non-quant dtype/shape mismatch & quantized geometry guards, FP16 scale tests, Markdown pipe/newline/backtick/HTML-tag escaping checks, reusable `action.yml` security & Python 3.10 syntax checks, and CLI `--` / argument validation).
- **FP8 safetensors & modern GGUF validation (`v0.5.0`, synthetic fixtures + pinned `llama.cpp` oracle):**
  - Closed the silent FP8 bypass in local `weights.py` and remote HTTP `206` `remote.py` (`F8_E4M3`, `F8_E5M2`, `F8_E8M0`, plus `.weight_scale_2` scale detection) and added GGUF v2/v3 validation for `I8`/`I16`/`I32`/`I64`, `TQ1_0`, `TQ2_0`, `PTQ1_0`, `Q1_0`, `Q2_0`, `MXFP4`, `NVFP4`, and `F8_E4M3`, plus consistent unique detail keys across duplicate tensor names and `invalid_scales` reporting in both `gate` and `action.yml` summaries.
  - Cross-checked all `37/37` `GGML_TYPES` layouts (`name`, `blck_size`, `type_size`) and `328,192 / 328,192` validation bit patterns (`256` `MXFP4` + `256` `F8_E4M3` + `5 × 65,536` `TQ1_0`/`TQ2_0`/`Q1_0`/`Q2_0`/`PTQ1_0`) against compiled `ggml-org/llama.cpp` `533fce6b4d613fcd1dc9ed64510d41608aee9cb7` (`ggml_validate_row_data()`) with `0` mismatches, plus `NVFP4` `UE4M3` NaN (`0x7F`/`0xFF`) and invalid sign-bit (`0x80..0xFE`) checks where `llama.cpp` `533fce6b` leaves a `TODO`.
- **Portable non-MLX suite (`v0.7.0`, Python 3.12.16):** **`110 passed, 2 skipped`** (`112` total tests; the `2` skipped tests require local Apple Silicon MLX). A mutation check that plants bugs and confirms the tests catch them now lives in `scripts/mutation_check.py` and runs in CI; its count is on the [front page](../README.md). The `v0.7.0` tests cover local/remote MXFP4/NVFP4/FP8 scanning, path traversal, HTTP `200` refusal, cross-origin auth stripping, `If-Match` header enforcement, duplicate shard keys, HTML XSS escaping, GGUF `NVFP4` sign-bit validation, remote HTTP `206` GGUF strided tail-NaN and overlap checks, zero-scale MoE row/col analysis, and `config.json` quantization contract checks. Covers Hub scale conventions, config-gated MXFP4 `U8→F8_E8M0` (OpenAI/MLX/AMD Quark) and NVFP4 `F8_E4M3→UE4M3`, local 2D MLX MXFP4 mode gating, local & remote `model.safetensors.index.json` validation, remote HTTP `206` GGUF header/directory/strided block-scale scanning, row-structured MoE dead-neuron vs. partial-block analysis, `config.json` <-> safetensors contract verification, multi-target `quantcheck sweep`, self-contained, HTML-escaped `--html-out` reports, PEP 561 `py.typed` packaging, CLI operational error JSON output, and `action.yml` worker/summary hardening. GitHub Actions CI runs editable tests on Python `3.10`, `3.11`, and `3.12`, the isolated wheel build job (`LICENSE` and `py.typed` verified inside wheel), and the `test-action` job exercising local safetensors, GGUF, multi-shard `--compare`, and `command: sweep` with `targets-file`, `workers`, `md-out`, and `html-out`.
