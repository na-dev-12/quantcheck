# `quantcheck`

I found a loadable MLX GPTQ checkpoint containing `190,464` nonfinite scale and bias values. A second checkpoint kept nearly identical WikiText-103 perplexity (`32.37131954 → 32.37132035`) after two tied delimiter rows were modified, yet `30` of `64` no-thinking chat replies opened with `<think>` or `</think>`.

`quantcheck` grew out of investigating those failures. It is a portable pre-release integrity gate for quantized language models that separates release-blocking artifact checks from non-blocking runtime diagnostics and explicit deployment memory checks.

Live multi-checkpoint evaluation currently covers `Qwen/Qwen3-0.6B` (`c1899de`) on Apple Silicon (`MLX 0.33.0`, `mlx-lm 0.32.2`), plus live single-file GGUF verification on Unsloth's `Qwen3-0.6B-UD-IQ1_M.gguf` and mradermacher's `SmolLM2-135M-Instruct.i1-IQ1_M.gguf`. Native GGUF v2/v3 scanning, single-file remote `hf://` HTTP `206` Range scanning, and OpenAI-compatible HTTP serving checks remain `experimental` until validated across larger multi-shard Hub repositories.

---

## What It Catches

1. **Silent nonfinite weights & dead 4-bit groups (`quantcheck weights`):**
   Stock `mlx-lm 0.32.2` GPTQ at batch size 8 wrote a loadable `335,451,112`-byte `model.safetensors` with `95,232` NaN scales, `95,232` −Inf biases across `layers.12`, `18`, and `22` `self_attn.o_proj`, and `98,304` collapsed constant-code 4-bit groups (all containing packed nibble `0`: `95,232` with nonfinite scales/biases and `3,072` column-0 groups whose scales stayed finite while NaN error propagation collapsed every packed nibble to `0`, decoding to constant nonzero `bias`). `quantcheck gate` short-circuits before importing or running MLX in `0.25 s` warm-cache (`0.47 s` cold scan). Casting `xf` to `mx.float32` at `mlx_lm/quant/gptq.py:47` fixes the batch-8 run end-to-end (`0` nonfinite, `0` dead groups, full gate `PASS`); see [`docs/mlx-gptq-nan-patch.diff`](docs/mlx-gptq-nan-patch.diff).

   **GGUF `IQ1_M` split-scale & subnormal separation (`v0.3.0`):** `IQ1_M` (ggml type `29`) splits its 16-bit FP16 super-block scale across the high nibbles of the final four little-endian 16-bit words (`ggml` layout). `quantcheck weights` extracts and scans those split scales (`Qwen3-0.6B-UD-IQ1_M.gguf`: `2,124,800 → 3,009,536` total scales checked, `+884,736` across `90` `IQ1_M` tensors; `SmolLM2-135M-Instruct.i1-IQ1_M.gguf`: `3,393,792 → 3,487,104`, `+93,312` across `27` `IQ1_M` tensors; all `65,536` 16-bit scale patterns verified bit-for-bit against word/scalar extraction with `0` finite-vs-nonfinite mismatches against native `ggml` decode across `16,777,216` decoded values), catches a controlled NaN at block `4092` of `blk.8.attn_k.weight` (`FAIL`, exit `2`), warns instead of silently passing on any registered layout without a value check, and cleanly separates `zero_scale_detail` (exact zeros only) from `subnormal_scale_detail` (finite subnormals only).

   **FP8 safetensors & modern GGUF (`MXFP4`, `NVFP4`, `TQ1_0`/`TQ2_0`/`PTQ1_0`, `Q1_0`/`Q2_0`, `F8_E4M3`) (`v0.5.0`):** Previously, `weights` and remote HTTP `206` scanning registered `F8_E4M3` and `F8_E5M2` in `DTYPE_WIDTH` but skipped scanning their values, allowing NaN/Inf FP8 checkpoints to pass silently. `v0.5.0` scans `F8_E4M3` (OCP E4M3FN: `0x7F`/`0xFF` NaN, no Inf), `F8_E5M2` (`0x7C`/`0xFC` ±Inf, `0x7D..0x7F`/`0xFD..0xFF` NaN), and `F8_E8M0` (`0xFF` NaN, no zero) across both local and remote `hf://` safetensors scans (plus `.weight_scale_2`), and expands native GGUF coverage to all `37` `ggml_type` layouts in `ggml-org/llama.cpp` `533fce6b` (`I8`/`I16`/`I32`/`I64`, `TQ1_0`, `TQ2_0`, `PTQ1_0`, `Q1_0`, `Q2_0`, `MXFP4`, `NVFP4`, `F8_E4M3`). On synthetic fixtures and compiled `ggml-org/llama.cpp` `533fce6b4d613fcd1dc9ed64510d41608aee9cb7` (`ggml_validate_row_data()`), every block size, element size, and validation rule matched across `328,192 / 328,192` bit patterns (`MXFP4`, `F8_E4M3`, `TQ1_0`, `TQ2_0`, `Q1_0`, `Q2_0`, `PTQ1_0`) with `0` mismatches; for `NVFP4` (where `llama.cpp` `533fce6b` currently leaves an unimplemented `TODO` accepting all `256/256` scale bytes), `quantcheck` flags both `0x7F`/`0xFF` NaNs and `0x80..0xFE` invalid sign-bit scales (`invalid_scale_detail`). Live Hub validation on public FP8, MXFP4, and NVFP4 models is pending.

2. **Multi-token KL drift & `<think>` leakage invisible to prose perplexity (`quantcheck kl`, `quantcheck chat`):**
   On a post-quantization sequence-tuned build (`Refined-Sequence`, `1,493` edited 4-bit codes in `<think>`/`</think>` tied rows relative to `GPTQ Refined`), 512-article WikiText-103 perplexity changed by `8.1 × 10⁻⁷`. Against unquantized BF16 across `387` continuation positions (`32` prompts), mean token-level forward KL rose `8.15×` vs. its `GPTQ Refined` parent (`0.1605 → 1.3087` nats, prompt-clustered 95% CI `[1.0851, 1.6176]`; opening-token KL `10.2465`, subsequent `355` positions `0.5030`), `30/64` no-thinking streamed replies started with `<think>` (`10`) or `</think>` (`20`), `7/64` (`10.9%`) looped, and `17/32` (`53.1%`) leaked on the built-in zero-overlap prompt suite.

3. **Prompt-unconstrained MCQ tail noise vs. BF16-relative order collapse (`quantcheck order`):**
   Unprefixed bare-letter MCQ prompts left even BF16 at `17.97%` median `{A,B,C,D}` probability mass (`680/2,376` both-right, `1,305` A/A on ARC-Easy). `quantcheck order` flags median letter mass `< 50%` as `UNCONSTRAINED_TAIL_NOISE` and scores paired forward/reversed accuracy with 95% Wilson CIs, tie bounds, and BF16-relative exact McNemar tests. Adding the constraining prefix `The correct answer is **` raised letter mass to `99.99%` and moved same-item ARC-Challenge (`1,406` Qs) both-right accuracy from `91 → 601` on `GPTQ Refined` and `377 → 605` on `Calibrated`.

4. **Hardware kernel drift, affine tie-break provenance, and multi-shard weight diffs separated as advisories (`quantcheck runtime`, `quantcheck fingerprint`):**
   Identical BF16 weights quantized with 4-bit group-64 affine settings diverge between MLX CPU (`std::rint`, ties-to-even, `scale = −9.5625`) and Metal (`round`, ties-away-from-zero, `scale = −8.5`) on `1,319,596 / 595,984,384` decoded values (`54,275` same-code value shifts; `6,463` code `8 → 9` shifts decoding to `0.0`), giving `0.0174` nats opening-token forward KL (`95% CI [0.0069, 0.0294]`, `~2.7–2.8%` of the magnitude of `0.62–0.65` nats opening-token 4-bit KLD) and `2/32` top-1 flips (`95% Wilson CI [1.7%, 20.2%]`). In `B=1` vs. `B=8` M5 Max batch controls, `B=1` right-padding (+8) showed `0/151,936` changed logits on prompt 0 while unpadded `B=1` vs. `B=8` shifted logits on unquantized BF16 itself (`max Δ = 0.625`). Reporting runtime drift and tie-break provenance as non-blocking advisories keeps hardware rounding separate from weight corruption.

   **Multi-shard comparison & scorecard reporting (`v0.4.0`):** `fingerprint --compare` and `gate --compare` now index tensors across every local `.safetensors` shard on each side instead of comparing only shard `0`. Traversing tensors in the first checkpoint's file order with a bounded 4-shard per-side `memmap` cache cut `np.memmap` calls from `96 → 16` on an interleaved 48-layer / 8-shard layout while matching `16/16` resharded layout pairs (`56/128` changed decoded values) and detecting a controlled single-bit BF16 scale edit (`1` changed scale, `0` changed codes) in shard 2 via all `63` resulting same-code decoded-weight shifts on repacked public `Qwen3-0.6B-4bit` (`2,097,152` positions) and `Qwen3-14B-4bit` (`10,240` positions) fixtures (no defect in the published Hub models). Complete per-shard digests appear in `diff.shards_a` and `diff.shards_b`, and the `gate` Markdown scorecard reports changed codes, changed decoded values (`same code=...`), and bytewise-changed non-4-bit tensors separately so code or float changes are never masked when `changed_value_same_code == 0`.

Full experimental protocols, checkpoint provenance, and statistical tables are in [`docs/BENCHMARK_REPORT.md`](docs/BENCHMARK_REPORT.md) and [`docs/MODEL_CARD.md`](docs/MODEL_CARD.md).

Companion Hugging Face dataset: [`nabilbw/llm-eval-quant-regressions`](https://huggingface.co/datasets/nabilbw/llm-eval-quant-regressions) (Apache-2.0; 8 configs, 4,933 rows, 5 synthetic binary fixtures) bundles the structured MLX/GPTQ/GGUF `IQ1_M` audit receipts, Gram conditioning diagnostics, tiny synthetic safetensors/GGUF fixtures, and paired `evalcheck` regression tables.

---

## Install

Requires Python 3.10+. The core package depends only on `numpy`; offline safetensors/GGUF scanning, HTTP `206` Range scanning, OpenAI-compatible HTTP checks, offline trace grading, and `llama.cpp` memory audits run without MLX or a GPU.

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

Gate local `.safetensors` checkpoints, `.gguf` builds, or single-file `hf://` shards in CI in 5 lines:

```yaml
- uses: na-dev-12/quantcheck@v0.5.0
  with:
    target: ./model-Q4_K_M.gguf
    strict: "true"
```

The composite action targets POSIX runners (`ubuntu-latest` / `macos-latest`), installs `quantcheck` from the normalized local `$GITHUB_ACTION_PATH` into an isolated temporary virtual environment (never using the unrelated PyPI `quantcheck` package), passes all inputs strictly through `env:` variables without shell interpolation, and writes a Markdown summary to `$GITHUB_STEP_SUMMARY`. Optional inputs include `command` (`weights` default, `gate`, or `fingerprint`), `compare`, `fail-on-zero-scales`, `offline` (default `"true"` for `gate`), `json-out`, `md-out`, `step-summary`, `hf-token` (exported via `HF_TOKEN`, never on the CLI), `setup-python`, and `python-version`; outputs expose `status`, `exit-code`, `json-path`, and `md-path`.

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
  --md-out scorecard.md

# Sub-second zero-copy local safetensors scan (no MLX required)
quantcheck weights /path/to/quantized-ckpt

# Token-level forward KL on greedy BF16 continuations (prompt-clustered 95% CI)
quantcheck kl --ref /path/to/bf16-base --model /path/to/quantized-ckpt

# Paired forward/reversed MCQ check with prompt-validity floor & BF16 McNemar test
quantcheck order --model /path/to/quantized-ckpt --ref /path/to/bf16-base \
  --prefix "The correct answer is **"

# No-thinking control-token leakage, EOS stop health, and repetition loops
quantcheck chat --model /path/to/quantized-ckpt

# Non-blocking runtime batch control & tie-break / decoded-weight diff
quantcheck runtime --model /path/to/quantized-ckpt --ref /path/to/bf16-base
quantcheck fingerprint /path/to/quantized-ckpt --mlx-probe --compare /path/to/baseline-ckpt
```

Local `--compare` matches tensors across every safetensors file per checkpoint, validates `model.safetensors.index.json` when present (without opening paths outside discovered files), and detects shards replaced mid-comparison. Duplicate names or inconsistent file assignments stop `fingerprint` with exit 2, while `gate` records an advisory error. For every path and hash, read `shards_a` and `shards_b` under `diff` (or `runtime_diagnostics.fingerprint.diff` in `gate`), since the legacy `path_a`, `sha256_a`, `path_b` and `sha256_b` describe only file one.

### Experimental adapters (GGUF verified on 2 public `IQ1_M` files + synthetic fixtures; remote & HTTP unit-tested on mocks)

JSON outputs from these paths include `"experimental": true`. Live validation across 8B–70B+ multi-shard Hugging Face repositories is pending.

```sh
# Native zero-copy GGUF v2/v3 tensor & scale scan (all 37 ggml_type layouts in llama.cpp 533fce6b: Q/K/IQ incl. IQ1_M, TQ/PTQ, MXFP4, NVFP4, F8_E4M3, F16/BF16/F32/F64, I8..I64)
quantcheck weights /path/to/model-Q4_K_M.gguf

# Partial-download single-file remote safetensors scan via HTTP 206 Range (emits PASS_PARTIAL)
# Pin immutable commits with @<sha>; for sharded repos pass the explicit shard filename.
quantcheck weights hf://mlx-community/Qwen3-0.6B-4bit/model.safetensors@73e3e38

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
| `WARN` | Non-fatal warning (e.g. unconstrained prompt mass `< 50%`, duplicate `lm_head`, KL warn band, valid exact-zero scale, unscanned GGUF layout) | `0` | `2` |
| `FAIL` | Blocking artifact or deployment budget failure | `2` | `2` |
| `ERROR` / `UNSUPPORTED` | Gate execution error, incompatible tokenizers, zero scannable remote tensors, or unrecognized status (fail-closed) | `2` | `2` |

Runtime diagnostics (`batch`, `fingerprint`) run inside exception guards so advisory errors never discard the artifact verdict or JSON receipt. When `weights` fails, `gate` short-circuits immediately without loading MLX or running downstream diagnostics.

---

## Gate Summary

| Layer | Command | Status | What It Checks |
|---|---|---|---|
| **Artifact Gate 1** | `quantcheck weights` | Verified on local MLX safetensors, 2 public `IQ1_M` GGUFs, and synthetic FP8/GGUF fixtures; `experimental` for general GGUF & remote HTTP Range | Bit-level NaN/+Inf/−Inf on float & FP8 safetensors (`F16`/`BF16`/`F32`/`F64`/`F8_E4M3`/`F8_E5M2`/`F8_E8M0`) & GGUF tensors/super-block scales across all `37` `ggml_type` layouts in `llama.cpp` `533fce6b` (including split-scale `IQ1_M`, `MXFP4`, `NVFP4` `invalid_scale_detail`, `TQ1_0`/`TQ2_0`/`PTQ1_0`, `Q1_0`/`Q2_0`, `F8_E4M3`, `I8..I64`), separated exact-zero (`zero_scale_detail`) vs. finite subnormal (`subnormal_scale_detail`) tracking, unscanned GGUF layout warnings, split all-zero vs. non-zero-decoded constant-code 4-bit groups (`BF16`/`F16`/`F32` scales), layout span integrity, duplicate keys, duplicate `lm_head`. Remote Range scans verify exact `Content-Range` coordinates, record whether `ETag` + total length verified object identity across requests, scope `HF_TOKEN` to trusted HF HTTPS hosts with cross-origin auth stripping, refuse HTTP `200`, and emit `PASS_PARTIAL` (or `UNSUPPORTED` if 0 float/FP8 tensors exist). |
| **Artifact Gate 2** | `quantcheck kl` | Verified on `Qwen3-0.6B` MLX | Token-level forward $D_{\text{KL}}(P_{\text{ref}} \| Q_{\text{cand}})$ on greedy BF16 continuations with prompt-clustered 95% bootstrap CI, separate opening vs. subsequent summaries, tokenizer/vocab compatibility check, and strict RFC 8259 JSON (`allow_nan=False`). Thresholds outside `sub_2b` are unvalidated heuristics overrideable via `--max-mean-kl`. |
| **Artifact Gate 3** | `quantcheck order` | Verified on `Qwen3-0.6B` MLX & traces; `experimental` on OpenAI HTTP | Paired forward/reversed MCQ accuracy, 95% Wilson CIs, `< 50%` median letter-mass `UNCONSTRAINED_TAIL_NOISE` check, tie bounds (`first`/`last`/`unique`), and BF16-relative exact McNemar deltas. |
| **Artifact Gate 4** | `quantcheck chat` | Verified on `Qwen3-0.6B` MLX & traces; `experimental` on OpenAI HTTP | Dynamically discovered control/reasoning/tool tokens (`added_tokens_decoder`), `enable_thinking=False` leak rate + 95% Wilson CI, EOS stop count, and 3× repeating n-gram loops. |
| **Deployment Check** | `quantcheck memory` | Verified on `Qwen4-35B-A3B` `llama.cpp` logs | Opt-in `--budget-mib` and `> 2 MiB` self-accounting check (`deployment_verdict`); auxiliary GPU categories (e.g. `rotation`) log as `INFO`. |
| **Runtime Advisories** | `quantcheck runtime`, `fingerprint` | Verified on M5 Max / H200 / GB10 | Non-blocking `B=1` vs. `B=N` drift with BF16 control & right-padding check, 512-offset/row-count kernel probes, shard SHA-256 receipts, live CPU-vs-GPU tie-break witness, and multi-shard decoded-float32 vs. packed-code diff (`BF16`/`F16`/`F32`) with full per-shard provenance (`shards_a`/`shards_b`). |

---

## Scope Limits

- Live multi-checkpoint validation covers one model family and size (`Qwen/Qwen3-0.6B` on Apple M5 Max), supplemented by H200 and DGX Spark GB10 kernel sweeps and `Qwen4-35B-A3B` `llama.cpp` memory logs.
- Scale-tier KL thresholds for `2B–14B` and `14B+` are unvalidated heuristic defaults until multi-scale Hub calibration runs; pass `--max-mean-kl` for explicit policy control.
- GGUF scale scanning checks super-block scales (`d`, `dmin`, `MXFP4` `E8M0`, and `NVFP4` `UE4M3` including invalid sign-bit scales in `invalid_scale_detail`) plus element-wise float/FP8 tensors (`F16`/`BF16`/`F32`/`F64`/`F8_E4M3`) and integer tensor byte spans (`I8`/`I16`/`I32`/`I64`). For `IQ1_M`, that covers the 16-bit FP16 scale out of 448 bits per block (matching `ggml_validate_row_data` finiteness checks); compare file SHA-256 digests to catch arbitrary payload drift. In GGUF JSON output, `checked_quant_blocks` is the canonical super-block counter; `checked_4bit_groups` is retained as a legacy alias of `checked_quant_blocks` and does not imply 4-bit weights or value-bit checks. Finite GGUF subnormal scales (`FP16`/`F32`, `MXFP4` `0x00..0x01`, `NVFP4` `0x01..0x07`) are recorded in `subnormal_scale_detail` and `info_notes` without triggering `WARN`, whereas safetensors scale subnormals (including `F8_E4M3` `0x01..0x07` and `F8_E8M0` `0x00`) emit `WARN` (`exit 2` under `--strict`), and exact-zero super-block scales emit `WARN` (`exit 0` by default; `exit 2` under `--strict` or `--fail-on-zero-scales`, even when `ggml` accepts a valid zero block). Big-endian hosts and live multi-shard split GGUF / Hub FP8 / MXFP4 / NVFP4 models are untested.
- Local multi-shard `fingerprint --compare` and `gate --compare` scan every `.safetensors` file in each directory (expecting one checkpoint per directory, validating `model.safetensors.index.json` when present without opening index-supplied paths) and unpack MLX 4-bit triples (`U32` weights with `.scales`/`.biases`, 8 nibbles per word); non-4-bit MLX bitwidths are not separately decoded from `config.json`, and multi-GB throughput and peak RSS on 8B–70B+ sharded directories remain untested. The reusable GitHub Action requires POSIX runners (`ubuntu-latest` / `macos-latest`).
- Remote `hf://` scanning inspects a single safetensors file per call (default `model.safetensors`; multi-shard `model.safetensors.index.json` traversal is planned for a future release) and reads ~11.1% of bytes on a real group-64 checkpoint (scales + biases before norms/headers; `<5%` on the synthetic 256 KB unit-test fixture).
- Passing `quantcheck` is a pre-upload integrity check, not a substitute for full generative coding, math, or long-context evaluation.

---

## Testing

```sh
pip install -e ".[dev]"
pytest -v
```

`88 passed, 2 skipped` (`90` total tests; the `2` skipped tests require local Apple Silicon MLX) run in portable NumPy-only Linux CI across Python 3.10, 3.11, and 3.12, alongside an isolated wheel build test and a live `test-action` job exercising `./` against clean and planted-NaN safetensors/GGUF fixtures.

## License

Apache-2.0. See [`LICENSE`](LICENSE).
