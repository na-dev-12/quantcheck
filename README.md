# `quantcheck`

I found a loadable MLX GPTQ checkpoint containing `190,464` nonfinite scale and bias values. A second checkpoint kept nearly identical WikiText-103 perplexity (`32.37131954 → 32.37132035`) after two tied delimiter rows were modified, yet `30` of `64` no-thinking chat replies opened with `<think>` or `</think>`.

`quantcheck` grew out of investigating those failures. It is a portable pre-release integrity gate for quantized language models that separates release-blocking artifact checks from non-blocking runtime diagnostics and explicit deployment memory checks.

Live verification covers `Qwen/Qwen3-0.6B` (`c1899de`) local MLX behavioral gates on Apple Silicon (`MLX 0.33.0`, `mlx-lm 0.32.2`), native single-file GGUF verification on Unsloth's `Qwen3-0.6B-UD-IQ1_M.gguf` and mradermacher's `SmolLM2-135M-Instruct.i1-IQ1_M.gguf`, and a live `v0.6.0` zero-download HTTP `206` Range sweep across `14` pinned public Hugging Face repositories (`66` shards, `268,380` tensors, `205.74 GB` total across FP8, NVFP4, MXFP4, and MLX 4-bit checkpoints audited via `6.48 GB` transferred — `96.85%` skipped). Native GGUF v2/v3 scanning, remote `hf://` HTTP `206` Range scanning, and OpenAI-compatible HTTP serving checks remain labeled `experimental` in JSON receipts to signal partial or format-specific coverage boundaries.

---

## What It Catches

1. **Silent nonfinite weights, scale defects & dead 4-bit groups (`quantcheck weights`, `quantcheck sweep`):**
   Stock `mlx-lm 0.32.2` GPTQ at batch size 8 wrote a loadable `335,451,112`-byte `model.safetensors` with `95,232` NaN scales, `95,232` −Inf biases across `layers.12`, `18`, and `22` `self_attn.o_proj`, and `98,304` collapsed constant-code 4-bit groups (all containing packed nibble `0`: `95,232` with nonfinite scales/biases and `3,072` column-0 groups whose scales stayed finite while NaN error propagation collapsed every packed nibble to `0`, decoding to constant nonzero `bias`). `quantcheck gate` short-circuits before importing or running MLX in `0.25 s` warm-cache (`0.47 s` cold scan). Casting `xf` to `mx.float32` at `mlx_lm/quant/gptq.py:47` fixes the batch-8 run end-to-end (`0` nonfinite, `0` dead groups, full gate `PASS`); see [`docs/mlx-gptq-nan-patch.md`](docs/mlx-gptq-nan-patch.md).

   **GGUF `IQ1_M` split-scale & subnormal separation (`v0.3.0`):** `IQ1_M` (ggml type `29`) splits its 16-bit FP16 super-block scale across the high nibbles of the final four little-endian 16-bit words (`ggml` layout). `quantcheck weights` extracts and scans those split scales (`Qwen3-0.6B-UD-IQ1_M.gguf`: `2,124,800 → 3,009,536` total scales checked, `+884,736` across `90` `IQ1_M` tensors; `SmolLM2-135M-Instruct.i1-IQ1_M.gguf`: `3,393,792 → 3,487,104`, `+93,312` across `27` `IQ1_M` tensors; all `65,536` 16-bit scale patterns verified bit-for-bit against word/scalar extraction with `0` finite-vs-nonfinite mismatches against native `ggml` decode across `16,777,216` decoded values), catches a controlled NaN at block `4092` of `blk.8.attn_k.weight` (`FAIL`, exit `2`), warns instead of silently passing on any registered layout without a value check, and cleanly separates `zero_scale_detail` (exact zeros only) from `subnormal_scale_detail` (finite subnormals only).

   **FP8 safetensors & modern GGUF (`MXFP4`, `NVFP4`, `TQ1_0`/`TQ2_0`/`PTQ1_0`, `Q1_0`/`Q2_0`, `F8_E4M3`) (`v0.5.0`):** `quantcheck` scans `F8_E4M3` (OCP E4M3FN: `0x7F`/`0xFF` NaN, no Inf), `F8_E5M2` (`0x7C`/`0xFC` ±Inf, `0x7D..0x7F`/`0xFD..0xFF` NaN), and `F8_E8M0` (`0xFF` NaN, no zero) across both local and remote `hf://` safetensors scans, and expands native GGUF coverage to all `37` `ggml_type` layouts in `ggml-org/llama.cpp` `533fce6b` (`I8`/`I16`/`I32`/`I64`, `TQ1_0`, `TQ2_0`, `PTQ1_0`, `Q1_0`, `Q2_0`, `MXFP4`, `NVFP4`, `F8_E4M3`). On synthetic fixtures and compiled `ggml-org/llama.cpp` `533fce6b4d613fcd1dc9ed64510d41608aee9cb7` (`ggml_validate_row_data()`), every block size, element size, and validation rule matched across `328,192 / 328,192` bit patterns (`MXFP4`, `F8_E4M3`, `TQ1_0`, `TQ2_0`, `Q1_0`, `Q2_0`, `PTQ1_0`) with `0` mismatches; for `NVFP4` (where `llama.cpp` `533fce6b` leaves an unimplemented `TODO` accepting all `256/256` scale bytes), `quantcheck` flags both `0x7F`/`0xFF` NaNs and `0x80..0xFE` invalid sign-bit scales (`invalid_scale_detail`).

   **2026 Hub scale conventions, config-gated MXFP4/NVFP4 safetensors, multi-shard remote `hf://` traversal, Hub sweeps & self-contained HTML reports (`v0.6.0`):**
   - Recognizes 2026 Hub scale tensor conventions (`.scales`, `.weight_scale`, `.weight_scale_inv`, `.weight_scale_2`, `.weight_global_scale`, `.input_global_scale`, `.input_scale`, `.scale`, `.scale_weight`, `.scale_input`, `.k_scale`, `.v_scale`, `.per_expert_scale`, and `_scales` such as OpenAI MXFP4 `down_proj_scales`/`gate_up_proj_scales`) without false positives on non-scale tensors (`rotary_emb.inv_freq`, `layernorm.weight`, `std_scale`).
   - **Config-gated `U8` OCP `E8M0` decoding:** When `config.json` explicitly declares MXFP4/E8M0 (`quant_method == "mxfp4"`, `mode == "mxfp4"`, or `scale_format == "e8m0"`), `U8` scale tensors decode as `F8_E8M0` (`0xFF` NaN, `0x00` `2^-127` subnormal); without explicit MXFP4 config, `U8` tensors are never misinterpreted as `E8M0`.
   - **Config-gated NVFP4 unsigned `UE4M3` validation:** When `config.json` explicitly declares NVFP4 (e.g. ModelOpt `NVFP4`/`W4A16_NVFP4`, compressed-tensors `nvfp4-pack-quantized`, or 4-bit float `group_size: 16`), `F8_E4M3` scale tensors are validated for negative sign-bit bytes (`0x80..0xFE` → `FAIL` in `invalid_scale_detail`, matching GGUF NVFP4 semantics) with `0` false positives across `4,418,228,326` live NVFP4 scale elements on `nvidia/Gemma-4-26B-A4B-NVFP4`, `nvidia/Qwen3.6-35B-A3B-NVFP4`, and `unsloth/Qwen3.8-27B-NVFP4`.
   - **Zero-download multi-shard `hf://org/repo[@rev]` scanning:** Auto-fetches `config.json` (fail-safe on 404) and `model.safetensors.index.json` (validating `weight_map`, rejecting path traversal, detecting duplicate keys across shards and missing shards, and falling back to `model.safetensors` on 404), checks `tie_word_embeddings=true` + `lm_head.*` across shards, and scans every shard via bounded-thread HTTP `206` Range requests (`--workers`).
   - **`quantcheck sweep` & `--html-out`:** Audits lists of local or `hf://` checkpoints in parallel and renders self-contained, zero-CDN, XSS-hardened interactive HTML dashboards (`--html-out` on `weights`, `gate`, `fingerprint`, and `sweep`).

2. **Multi-token KL drift & `<think>` leakage invisible to prose perplexity (`quantcheck kl`, `quantcheck chat`):**
   On a post-quantization sequence-tuned build (`Refined-Sequence`, `1,493` edited 4-bit codes in `<think>`/`</think>` tied rows relative to `GPTQ Refined`), 512-article WikiText-103 perplexity changed by `8.1 × 10⁻⁷`. Against unquantized BF16 across `387` continuation positions (`32` prompts), mean token-level forward KL rose `8.16×` (`8.155×` from unrounded means) vs. its `GPTQ Refined` parent (`0.1605 → 1.3087` nats, prompt-clustered 95% CI `[1.0851, 1.6176]`; opening-token KL `10.2465`, subsequent `355` positions `0.5030`), `30/64` no-thinking streamed replies started with `<think>` (`10`) or `</think>` (`20`), `7/64` (`10.9%`) looped, and `17/32` (`53.1%`) leaked on the built-in zero-overlap prompt suite.

3. **Prompt-unconstrained MCQ tail noise vs. BF16-relative order collapse (`quantcheck order`):**
   Unprefixed bare-letter MCQ prompts left even BF16 at `17.97%` median `{A,B,C,D}` probability mass (`680/2,376` both-right, `1,305` A/A on ARC-Easy). `quantcheck order` flags median letter mass `< 50%` as `UNCONSTRAINED_TAIL_NOISE` and scores paired forward/reversed accuracy with 95% Wilson CIs, tie bounds, and BF16-relative exact McNemar tests. Adding the constraining prefix `The correct answer is **` raised letter mass to `99.99%` and moved same-item ARC-Challenge (`1,406` Qs) both-right accuracy from `91 → 601` on `GPTQ Refined` and `377 → 605` on `Calibrated`.

4. **Hardware kernel drift, affine tie-break provenance, and multi-shard weight diffs separated as advisories (`quantcheck runtime`, `quantcheck fingerprint`):**
   Identical BF16 weights quantized with 4-bit group-64 affine settings diverge between MLX CPU (`std::rint`, ties-to-even, `scale = −9.5625`) and Metal (`round`, ties-away-from-zero, `scale = −8.5`) on `1,319,596 / 595,984,384` decoded values (`54,275` same-code value shifts; `6,463` code `8 → 9` shifts decoding to `0.0`), giving `0.0174` nats opening-token forward KL (`95% CI [0.0069, 0.0294]`, `~2.7–2.8%` of the magnitude of `0.62–0.65` nats opening-token 4-bit KLD) and `2/32` top-1 flips (`95% Wilson CI [1.7%, 20.2%]`). In `B=1` vs. `B=8` M5 Max batch controls, `B=1` right-padding (+8) showed `0/151,936` changed logits on prompt 0 while unpadded `B=1` vs. `B=8` shifted logits on unquantized BF16 itself (`max Δ = 0.625`). Reporting runtime drift and tie-break provenance as non-blocking advisories keeps hardware rounding separate from weight corruption.

   **Multi-shard comparison & scorecard reporting (`v0.4.0`):** `fingerprint --compare` and `gate --compare` index tensors across every local `.safetensors` shard on each side instead of comparing only shard `0`. Traversing tensors in the first checkpoint's file order with a bounded 4-shard per-side `memmap` cache cut `np.memmap` calls from `96 → 16` on an interleaved 48-layer / 8-shard layout while matching `16/16` resharded layout pairs (`56/128` changed decoded values) and detecting a controlled single-bit BF16 scale edit (`1` changed scale, `0` changed codes) in shard 2 via all `63` resulting same-code decoded-weight shifts on repacked public `Qwen3-0.6B-4bit` (`2,097,152` positions) and `Qwen3-14B-4bit` (`10,240` positions) fixtures (no defect in the published Hub models). Complete per-shard digests appear in `diff.shards_a` and `diff.shards_b`, and the `gate` Markdown scorecard reports changed codes, changed decoded values (`same code=...`), and bytewise-changed non-4-bit tensors separately so code or float changes are never masked when `changed_value_same_code == 0`.

Full experimental protocols, checkpoint provenance, and statistical tables are in [`docs/BENCHMARK_REPORT.md`](docs/BENCHMARK_REPORT.md) and [`docs/MODEL_CARD.md`](docs/MODEL_CARD.md).

Companion Hugging Face dataset: [`nabilbw/llm-eval-quant-regressions`](https://huggingface.co/datasets/nabilbw/llm-eval-quant-regressions) (8 configs, 4,957 rows, 5 synthetic binary fixtures; see the dataset card for per-subset license terms) bundles the structured GGUF `IQ1_M` audit receipts, tiny synthetic safetensors/GGUF fixtures, and paired `evalcheck` regression tables.

---

## Live 2026 Hugging Face Hub Sweep (`v0.6.0`)

Running `quantcheck sweep --workers 6` live against `14` pinned public Hugging Face repositories spanning FP8, NVFP4, MXFP4, and MLX 4-bit checkpoints audited **`205.74 GB`** of checkpoint weights (`66` shards, `268,380` tensors, `5,808,311,654` scale elements) in **`76.94 s`** while transferring only **`6.48 GB`** across **`2,401`** HTTP `206` Range requests (**`96.85%`** of bytes skipped; `ETag` + `Content-Range` total length verified on `14/14` targets and `model.safetensors.index.json` verified on `10/10` indexed repositories).

Across all `14` checkpoints, `quantcheck` found `0` nonfinite values and `0` invalid NVFP4 `UE4M3` negative sign bits (`10` `PASS_PARTIAL`, `4` `WARN`). Every `PASS_PARTIAL` reflects partial HTTP `206` Range coverage (scales, biases, norms, and small float tensors inspected; packed weight bodies and large non-scale float tensors skipped). Every `WARN` surfaced a concrete, reproducible numerical or packaging property to verify before deployment—not silent NaN corruption:

- **`mlx-community/Qwen2.5-Coder-7B-Instruct-4bit` (`019cc73c`):** `133,167` finite FP16 subnormal scales concentrated in `model.embed_tokens.scales` (`133,167 / 8,515,584`, `1.56%` of embedding scale groups; `0` nonfinite; `476.76 MB` read of `4.28 GB`, `88.87%` skipped).
- **`nvidia/Qwen3.6-35B-A3B-NVFP4` (`1355db6a`):** `15,134,707` exact-zero `UE4M3` scales across `1,034` MoE expert `weight_scale` tensors (e.g. `model.language_model.layers.0.mlp.experts.25.gate_proj.weight_scale`: `53,632 / 65,536` zeros) plus `1,570` finite `UE4M3` subnormal scales across `6` expert tensors (`0` nonfinite, `0` invalid sign bits across `2,052,977,142` scale elements; `2.09 GB` read of `23.42 GB`, `91.06%` skipped). Exact-zero expert scales warrant verification against source sparsity rather than assuming corruption.
- **`Qwen/Qwen3-4B-Instruct-2507-FP8` (`85918040`):** `1,155` finite FP16 subnormal `weight_scale_inv` scales across `7` tensors (led by `model.layers.1.mlp.up_proj.weight_scale_inv`: `512 / 1,520`) plus `tie_word_embeddings=true` with `lm_head.*` present (`917.0 KB` read of `5.19 GB`, `99.98%` skipped in `0.72 s`).
- **`RedHatAI/gemma-4-26B-A4B-it-FP8-dynamic` (`24225d6f`):** `tie_word_embeddings=true` declared in `config.json` while `lm_head.*` is still stored in `model.safetensors` (`0` nonfinite/zero/subnormal scales; `38.58 MB` read of `28.64 GB`, `99.87%` skipped in `9.07 s`).

<!-- LIVE_SWEEP_TABLE_START -->
| Pinned Target | Format | Shards | Tensors | Read / Total | Skipped | Verdict | Live Findings |
|---|---|---:|---:|---|---:|---|---|
| `RedHatAI/gemma-4-26B-A4B-it-FP8-dynamic@24225d6fc3613bb4367d1b48953d2c35722c9135` | FP8 | 1 | 24,199 | 38.58 MB / 28.64 GB | 99.87% | `WARN` | `tie_word_embeddings=true` + `lm_head.*` present; 0 nonfinite |
| `black-forest-labs/FLUX.2-klein-4b-fp8/flux-2-klein-4b-fp8.safetensors@5b4408e59397a4a37ccb46afe426d8ed86379441` | FP8 | 1 | 309 | 52.5 KB / 4.07 GB | >99.99% | `PASS_PARTIAL` | 0 nonfinite, 0 zero/subnormal scales |
| `Qwen/Qwen3-4B-Instruct-2507-FP8@8591804019c8b22094c3b5b4454e0edc05dffc98` | FP8 | 1 | 651 | 917.0 KB / 5.19 GB | 99.98% | `WARN` | 1,155 subnormal scales (7 tensors); tied `lm_head` present |
| `Qwen/Qwen3-14B-FP8@9a283b4a5efbc09ce247e0ae5b02b744739e525a` | FP8 | 4 | 723 | 2.61 MB / 16.33 GB | 99.98% | `PASS_PARTIAL` | index verified; 0 nonfinite, 0 zero/subnormal scales |
| `Qwen/Qwen3.6-35B-A3B-FP8@c653bba46dfa06e9658dcc0b0dc87fe4685f14a2` | FP8 | 42 | 64,196 | 30.63 MB / 37.46 GB | 99.92% | `PASS_PARTIAL` | index verified across 42 shards; 0 nonfinite, 0 zero/subnormal scales |
| `Kijai/WanVideo_comfy_fp8_scaled/Bindweave/Wan2_1-I2V-14B-Bindweave_fp8_scaled_KJ.safetensors@033a4e487f60220b3d6e469599a6aebc46e13cee` | FP8 | 1 | 1,788 | 22.43 MB / 17.26 GB | 99.87% | `PASS_PARTIAL` | 480 `scale_weight` tensors clean; 0 nonfinite |
| `nvidia/Gemma-4-26B-A4B-NVFP4@a19cfe00be84568a6867111c9a68c9c44fdcffe6` | NVFP4 | 2 | 47,033 | 1.44 GB / 18.79 GB | 92.33% | `PASS_PARTIAL` | `UE4M3` gated; 1,427,485,440 scales clean (0 invalid sign bits) |
| `nvidia/Qwen3.6-35B-A3B-NVFP4@1355db6a052410cfd62085d94b58866fd0f2c3c5` | NVFP4 | 3 | 124,468 | 2.09 GB / 23.42 GB | 91.06% | `WARN` | `UE4M3` gated (0 invalid sign bits); 15,134,707 zero scales (1,034 tensors), 1,570 subnormal scales (6 tensors) |
| `unsloth/Qwen3.8-27B-NVFP4@f0b7c9e722f5565102fff8481c99e4d86ae099c7` | NVFP4 | 2 | 1,968 | 946.28 MB / 23.42 GB | 95.96% | `PASS_PARTIAL` | `UE4M3` gated; 937,765,744 scales clean (0 invalid sign bits) |
| `openai/gpt-oss-20b@6cee5e81ee83917806bbde320786a8fb61efebee` | MXFP4 | 3 | 459 | 597.96 MB / 13.76 GB | 95.65% | `PASS_PARTIAL` | `U8→F8_E8M0` gated; 597,196,800 scales clean |
| `mlx-community/gpt-oss-20b-MXFP4-Q8@773a7da77e569019bb0fd17a554b263738d669a3` | MXFP4 | 3 | 775 | 710.40 MB / 12.08 GB | 94.12% | `PASS_PARTIAL` | `U8→F8_E8M0` + `BF16` mixed; 625,282,560 scales clean |
| `mlx-community/Llama-3.2-1B-Instruct-4bit@08231374eeacb049a0eade7922910865b8fce912` | MLX 4-bit | 1 | 372 | 77.44 MB / 695.28 MB | 88.86% | `PASS_PARTIAL` | index verified; 0 nonfinite, 0 zero/subnormal scales |
| `mlx-community/Qwen2.5-Coder-7B-Instruct-4bit@019cc73c45c770444708a6dd8690c66243cc5c80` | MLX 4-bit | 1 | 735 | 476.76 MB / 4.28 GB | 88.87% | `WARN` | 133,167 subnormal FP16 scales in `model.embed_tokens.scales` |
| `mlx-community/Qwen3-0.6B-4bit@73e3e38d981303bc594367cd910ea6eb48349da8` | MLX 4-bit | 1 | 704 | 37.51 MB / 335.45 MB | 88.82% | `PASS_PARTIAL` | index verified; 0 nonfinite, 0 zero/subnormal scales |
<!-- LIVE_SWEEP_TABLE_END -->

Reproduce any single pinned scan or multi-repo sweep without downloading full checkpoints:

```sh
# 42-shard FP8 MoE repo (37.46 GB total, ~30.6 MB read via HTTP 206 Range)
quantcheck weights hf://Qwen/Qwen3.6-35B-A3B-FP8@c653bba46dfa06e9658dcc0b0dc87fe4685f14a2

# Config-gated NVFP4 UE4M3 sign-bit & scale audit (3 shards, 124,468 tensors)
quantcheck weights hf://nvidia/Qwen3.6-35B-A3B-NVFP4@1355db6a052410cfd62085d94b58866fd0f2c3c5

# Config-gated MXFP4 U8 E8M0 scale audit (3 shards, down_proj_scales / gate_up_proj_scales)
quantcheck weights hf://openai/gpt-oss-20b@6cee5e81ee83917806bbde320786a8fb61efebee

# Single-model interactive HTML report showing the 133,167 FP16 subnormal scales finding
quantcheck weights hf://mlx-community/Qwen2.5-Coder-7B-Instruct-4bit@019cc73c45c770444708a6dd8690c66243cc5c80 \
  --html-out qwen25-coder-7b.html

# Parallel multi-repo Hub sweep with JSON, Markdown, and self-contained interactive HTML dashboard
quantcheck sweep \
  hf://Qwen/Qwen3-14B-FP8@9a283b4a5efbc09ce247e0ae5b02b744739e525a \
  hf://nvidia/Gemma-4-26B-A4B-NVFP4@a19cfe00be84568a6867111c9a68c9c44fdcffe6 \
  hf://openai/gpt-oss-20b@6cee5e81ee83917806bbde320786a8fb61efebee \
  --workers 6 --json-out sweep.json --md-out sweep.md --html-out sweep.html
```

---

## Install

Requires Python 3.10+. The core package depends only on `numpy`; offline safetensors/GGUF scanning, single/multi-shard HTTP `206` Range scanning, Hub sweeps, self-contained HTML reports, OpenAI-compatible HTTP checks, offline trace grading, and `llama.cpp` memory audits run without MLX or a GPU.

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

Gate local `.safetensors` checkpoints, `.gguf` builds, multi-shard `hf://org/repo@<sha>` repositories, or Hub sweeps in CI in 5 lines:

```yaml
- uses: na-dev-12/quantcheck@v0.6.0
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

### Portable & Remote Adapters (GGUF, Multi-Shard `hf://` Range, Hub Sweeps & OpenAI HTTP)

JSON outputs from GGUF, remote Range, and OpenAI-compatible paths include `"experimental": true` to indicate partial-download or format-specific coverage boundaries.

```sh
# Native zero-copy GGUF v2/v3 tensor & scale scan (all 37 ggml_type layouts in llama.cpp 533fce6b: Q/K/IQ incl. IQ1_M, TQ/PTQ, MXFP4, NVFP4, F8_E4M3, F16/BF16/F32/F64, I8..I64)
quantcheck weights /path/to/model-Q4_K_M.gguf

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
| `WARN` | Non-fatal warning (e.g. unconstrained prompt mass `< 50%`, duplicate `lm_head`, KL warn band, valid exact-zero or subnormal scale, unscanned GGUF layout) | `0` | `2` |
| `FAIL` | Blocking artifact or deployment budget failure | `2` | `2` |
| `ERROR` / `UNSUPPORTED` | Gate execution error, incompatible tokenizers, zero scannable remote tensors, or unrecognized status (fail-closed) | `2` | `2` |

Runtime diagnostics (`batch`, `fingerprint`) run inside exception guards so advisory errors never discard the artifact verdict or JSON receipt. When `weights` fails, `gate` short-circuits immediately without loading MLX or running downstream diagnostics.

---

## Gate Summary

| Layer | Command | Status | What It Checks |
|---|---|---|---|
| **Artifact Gate 1** | `quantcheck weights`, `sweep` | Verified on local MLX safetensors, 2 public `IQ1_M` GGUFs, synthetic FP8/GGUF fixtures, and 14 live pinned Hub repos (FP8/NVFP4/MXFP4/MLX 4-bit) | Bit-level NaN/+Inf/−Inf on float & FP8 safetensors (`F16`/`BF16`/`F32`/`F64`/`F8_E4M3`/`F8_E5M2`/`F8_E8M0`), config-gated MXFP4 `U8→F8_E8M0` scales, config-gated NVFP4 `F8_E4M3→UE4M3` negative sign-bit detection (`invalid_scale_detail`), GGUF tensors/super-block scales across all `37` `ggml_type` layouts in `llama.cpp` `533fce6b` (including split-scale `IQ1_M`, `MXFP4`, `NVFP4`, `TQ1_0`/`TQ2_0`/`PTQ1_0`, `Q1_0`/`Q2_0`, `F8_E4M3`, `I8..I64`), 14 Hub scale suffix conventions, separated exact-zero vs. finite subnormal tracking, split all-zero vs. non-zero-decoded constant-code 4-bit groups, layout span integrity, duplicate keys, and tied `lm_head` checks. Multi-shard remote `hf://` Range scans validate `model.safetensors.index.json` (rejecting path traversal, duplicates, and missing shards), verify exact `Content-Range` coordinates and `ETag` + total length per shard, scope `HF_TOKEN` to trusted HF HTTPS hosts with cross-origin auth stripping, refuse HTTP `200`, and emit `PASS_PARTIAL` (or `UNSUPPORTED` if 0 eligible tensors exist). |
| **Artifact Gate 2** | `quantcheck kl` | Verified on `Qwen3-0.6B` MLX | Token-level forward $D_{\text{KL}}(P_{\text{ref}} \| Q_{\text{cand}})$ on greedy BF16 continuations with prompt-clustered 95% bootstrap CI, separate opening vs. subsequent summaries, tokenizer/vocab compatibility check, and strict RFC 8259 JSON (`allow_nan=False`). Thresholds outside `sub_2b` are unvalidated heuristics overrideable via `--max-mean-kl`. |
| **Artifact Gate 3** | `quantcheck order` | Verified on `Qwen3-0.6B` MLX & traces; `experimental` on OpenAI HTTP | Paired forward/reversed MCQ accuracy, 95% Wilson CIs, `< 50%` median letter-mass `UNCONSTRAINED_TAIL_NOISE` check, tie bounds (`first`/`last`/`unique`), and BF16-relative exact McNemar deltas. |
| **Artifact Gate 4** | `quantcheck chat` | Verified on `Qwen3-0.6B` MLX & traces; `experimental` on OpenAI HTTP | Dynamically discovered control/reasoning/tool tokens (`added_tokens_decoder`), `enable_thinking=False` leak rate + 95% Wilson CI, EOS stop count, and 3× repeating n-gram loops. |
| **Deployment Check** | `quantcheck memory` | Verified on `Qwen4-35B-A3B` `llama.cpp` logs | Opt-in `--budget-mib` and `> 2 MiB` self-accounting check (`deployment_verdict`); auxiliary GPU categories (e.g. `rotation`) log as `INFO`. |
| **Runtime Advisories** | `quantcheck runtime`, `fingerprint` | Verified on M5 Max / H200 / GB10 | Non-blocking `B=1` vs. `B=N` drift with BF16 control & right-padding check, 512-offset/row-count kernel probes, shard SHA-256 receipts, live CPU-vs-GPU tie-break witness, and multi-shard decoded-float32 vs. packed-code diff (`BF16`/`F16`/`F32`) with full per-shard provenance (`shards_a`/`shards_b`). |

---

## Scope Limits

- Live behavioral MLX multi-checkpoint validation covers one model family and size (`Qwen/Qwen3-0.6B` on Apple M5 Max), supplemented by H200 and DGX Spark GB10 kernel sweeps and `Qwen4-35B-A3B` `llama.cpp` memory logs.
- Scale-tier KL thresholds for `2B–14B` and `14B+` are unvalidated heuristic defaults until multi-scale Hub calibration runs; pass `--max-mean-kl` for explicit policy control.
- GGUF scale scanning checks super-block scales (`d`, `dmin`, `MXFP4` `E8M0`, and `NVFP4` `UE4M3` including invalid sign-bit scales in `invalid_scale_detail`) plus element-wise float/FP8 tensors (`F16`/`BF16`/`F32`/`F64`/`F8_E4M3`) and integer tensor byte spans (`I8`/`I16`/`I32`/`I64`). For `IQ1_M`, that covers the 16-bit FP16 scale out of 448 bits per block (matching `ggml_validate_row_data` finiteness checks); compare file SHA-256 digests to catch arbitrary payload drift. In GGUF JSON output, `checked_quant_blocks` is the canonical super-block counter; `checked_4bit_groups` is retained as a legacy alias of `checked_quant_blocks` and does not imply 4-bit weights or value-bit checks. Finite GGUF subnormal scales (`FP16`/`F32`, `MXFP4` `0x00..0x01`, `NVFP4` `0x01..0x07`) are recorded in `subnormal_scale_detail` and `info_notes` without triggering `WARN`, whereas safetensors scale subnormals (including `F8_E4M3` `0x01..0x07` and `F8_E8M0` `0x00`) emit `WARN` (`exit 2` under `--strict`), and exact-zero super-block scales emit `WARN` (`exit 0` by default; `exit 2` under `--strict` or `--fail-on-zero-scales`, even when `ggml` accepts a valid zero block). Big-endian hosts and live multi-shard split GGUF files are untested.
- Local multi-shard `fingerprint --compare` and `gate --compare` scan every `.safetensors` file in each directory (expecting one checkpoint per directory, validating `model.safetensors.index.json` when present without opening index-supplied paths) and unpack MLX 4-bit triples (`U32` weights with `.scales`/`.biases`, 8 nibbles per word); non-4-bit MLX bitwidths are not separately decoded from `config.json`, and multi-GB throughput and peak RSS on 8B–70B+ sharded directories remain untested. The reusable GitHub Action requires POSIX runners (`ubuntu-latest` / `macos-latest`).
- Remote `hf://` scanning inspects headers, `config.json`, `model.safetensors.index.json`, and eligible float/scale/bias/norm tensors via HTTP `206` Range requests (emitting `PASS_PARTIAL` when clean), skipping packed integer/FP4 weight bodies and large non-scale float tensors (such as large `F8_E4M3` weight matrices). In our 14-model live Hub sweep, byte transfer ranged from `0.001%` (FP8 diffusion) and `0.02%–0.13%` (FP8 LLMs) to `4.0%–8.9%` (NVFP4/MXFP4) and `11.1%–11.2%` (MLX 4-bit group-64). Run local `quantcheck weights` on disk when full packed weight bodies or large FP8 weight matrices must also be verified element-by-element.
- Passing `quantcheck` is a pre-upload integrity check, not a substitute for full generative coding, math, or long-context evaluation.

---

## Testing

```sh
pip install -e ".[dev]"
pytest -v
```

`105 passed, 2 skipped` (`107` total tests; the `2` skipped tests require local Apple Silicon MLX) run in portable NumPy-only Linux CI across Python 3.10, 3.11, and 3.12, alongside an isolated wheel build test and a live `test-action` job exercising `./` against clean/planted-NaN safetensors/GGUF fixtures and multi-target `sweep` dashboards.

## License

Apache-2.0. See [`LICENSE`](LICENSE).
