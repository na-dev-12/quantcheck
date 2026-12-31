---
library_name: mlx
tags:
  - quantization
  - mlx
  - gguf
  - safetensors
  - evaluation
  - reproducibility
  - release-gate
  - qwen3
license: apache-2.0
---

# `quantcheck` (v0.7.0): Pre-Release Integrity Gate & BF16-Controlled Reference Study

This card summarizes checkpoint identities, measured gate outcomes, and release decisions from the `Qwen/Qwen3-0.6B` (`c1899de`) diagnostic study conducted with `quantcheck` on Apple M5 Max (`applegpu_g17s`, `MLX 0.33.0`, `mlx-lm 0.32.2`, `NumPy 2.6.0`, Python `3.12.16`), along with v0.3.0 GGUF `IQ1_M` verification on two public Apache-2.0 GGUF checkpoints, v0.5.0 FP8 (`F8_E4M3`/`F8_E5M2`/`F8_E8M0`) plus 37-layout GGUF (`MXFP4`, `NVFP4`, `TQ1_0`/`TQ2_0`/`PTQ1_0`, `Q1_0`/`Q2_0`, `F8_E4M3`, `I8..I64`) validation cross-checked against `ggml-org/llama.cpp` `533fce6b`, and the v0.7.0 live zero-download multi-shard `hf://` HTTP `206` Range census across `35` pinned public 2026 Hugging Face repositories (`416` shards, `564,736` tensors, `1,533.67 GB` total audited via `33.77 GB` transferred — `97.80%` skipped across `78,170` Range requests, covering NVFP4 `UE4M3`, MXFP4 `U8→F8_E8M0`, FP8, MLX, remote HTTP `206` GGUF, row-structured MoE zero-scale forensics, and `config.json` <-> safetensors contract verification). For full protocols, group cross-tabulations, GGUF receipts, live Hub census results, and hardware kernel sweeps, see [`BENCHMARK_REPORT.md`](BENCHMARK_REPORT.md).

---

## Live BF16-Controlled Matrix (`Qwen/Qwen3-0.6B` Checkpoints)

Mean token-level forward KL was computed across `387` teacher-forced continuation positions (`32` built-in 16-family prompts, greedy BF16 continuations capped at `16` tokens) with **prompt-clustered 95% bootstrap CIs** (`32` clusters, `2,000` replicates; `sub_2b` thresholds: `warn > 0.35`, `fail > 1.00` nats). Live MCQ smoke checks used `--prefix "The correct answer is **"` (`99.99%` median `{A,B,C,D}` probability mass); powered same-item comparisons come from ARC-Challenge (`1,406` Qs) and MMLU (`560` Qs).

| Checkpoint (Tensor Bytes) | `weights` | Mean Token KL vs BF16 (387 tok, Cluster 95% CI / Subseq 355 / Top-1) | `chat` (`enable_thinking=False`) | Prefixed Smoke (`24` Qs) | Runtime `batch` Advisory (`max Δ` vs BF16 `0.625`) | Release Decision |
|---|---|---|---|---|---|---|
| **BF16 Parent** (`1,192,099,840`) | `0` nonfinite | `0.0000` (ref) | — | `20/24` (`0` A/A) | `0/16` flips, `0.625` | Reference |
| **Calibrated** (`335,372,288`) | `PASS` | `PASS` **`0.1309`** `[0.093, 0.179]` / sub `0.1163` / `347/387` (`89.7%`) | `PASS` (`0/64` held-out, `0` loops) | `17/24` (`0` A/A) | `ADVISORY` (`0/16`, `0.50`) | **PASS** |
| **GPTQ Batch-8 + FP32 cast** (`335,372,288`) | `PASS` | `PASS` **`0.1595`** `[0.127, 0.194]` / sub `0.1369` / `346/387` (`89.4%`) | `PASS` (`0/32` built-in, `0` loops) | **`20/24`** (`0` A/A) | `ADVISORY` (`0/16`) | **PASS** *(isolated 1-line patch proof)* |
| **GPTQ Refined** (`335,372,288`) | `PASS` | `PASS` **`0.1605`** `[0.126, 0.200]` / sub `0.1412` / **`349/387` (`90.2%`)** | `PASS` (`0/64` held-out, `0` loops) | `19/24` (`0` A/A) | `ADVISORY` (`0/16`, `0.50`) | **PASS** *(prefixed)* |
| **Stock Mixed 4/6** (`350,052,352`) | `PASS` | `PASS` `0.1685` `[0.125, 0.222]` / sub `0.1470` / `344/387` (`88.9%`) | `PASS` (`0/64` held-out, `0` loops) | `15/24` (`0` A/A) | `ADVISORY` (`0/16`, `0.50`) | **PASS** |
| **Stock GPTQ (b=1)** (`335,372,288`) | `PASS` | `PASS` `0.1692` `[0.129, 0.220]` / sub `0.1452` / `346/387` (`89.4%`) | `PASS` (`0/64` held-out, `0` loops) | `17/24` (`0` A/A) | `ADVISORY` (`1/16` tie, `0` strict, `0.75`) | **PASS** |
| **Community 4-bit** (`335,372,288`) | `PASS` | `PASS` `0.2251` `[0.171, 0.287]` / sub `0.1870` / `333/387` (`86.0%`) | `PASS` (`0/64` held-out, `1` loop) | `16/24` (`0` A/A) | `ADVISORY` (`1/16` tie, `0` strict, `0.50`) | **PASS** |
| **Refined-Sequence** *(parent: GPTQ Refined)* | `PASS` | **`FAIL` `1.3087`** `[1.085, 1.618]` / open `10.2465` / sub `0.5030` / `298/387` | **`FAIL` (`30/64` tags, `7` loops; `17/32` built-in)** | `0/24`, `24/24` A/A *(unprefixed)* | `ADVISORY` (`0/16`, `1.06`) | **REJECT (`FAIL`)** |
| **GPTQ Batch-8** *(broken stock)* | **`FAIL` (`190,464` nonfinite, `98,304` dead)** | *Short-circuited (`0.25 s`)* | *Short-circuited* | *Short-circuited* | *Short-circuited* | **REJECT (`FAIL`)** |

*Additional evaluated build:* `Refit (data-free)` (`335,372,288` bytes) was included in the WikiText-2 (`33.033`) and unprefixed ARC-Easy (`1,113/2,376` both-right, `257` A/A) comparison table in [`BENCHMARK_REPORT.md`](BENCHMARK_REPORT.md).

*Statistical notes:*
- On the 24-item prefixed smoke probe, a 4-item difference (`19/24` vs. `15/24`) has two-sided exact McNemar $p \ge 0.125$; same-item prefixed comparison comes from ARC-Challenge (`1,406` Qs: `GPTQ Refined` `91 → 601`, `Calibrated` `377 → 605`) and MMLU (`560` Qs: `GPTQ Refined` `22 → 124`, `Calibrated` `74 → 131`).
- On the 192-item exact locker-code test (`16`-token cap), all evaluated models including unquantized BF16 scored `0/192`.
- In-memory CPU-quant vs. Metal-quant conversion of `Qwen3-0.6B` (inferred on Metal, 32 opening-token prompts) measured `0.0174` nats forward KL (`95% CI [0.0069, 0.0294]`, `~2.7–2.8%` of the magnitude of matched opening-token 4-bit KLD `0.62–0.65` nats) and `2/32` (`6.25%`, Wilson CI `[1.7%, 20.2%]`) top-1 flips.

---

## Usage

```sh
# Local safetensors + Apple Silicon MLX (install from GitHub, not PyPI)
pip install "quantcheck[mlx] @ git+https://github.com/na-dev-12/quantcheck.git"
quantcheck gate /path/to/mlx-checkpoint \
  --ref /path/to/bf16-base \
  --prefix "The correct answer is **" \
  --json-out receipt.json \
  --md-out scorecard.md

# NumPy-only adapters (GGUF, multi-shard hf:// HTTP 206 Range, sweeps, HTML reports, and OpenAI HTTP)
pip install "git+https://github.com/na-dev-12/quantcheck.git"
quantcheck weights /path/to/model-Q4_K_M.gguf --html-out weights.html
quantcheck weights hf://Qwen/Qwen3-14B-FP8@9a283b4a5efbc09ce247e0ae5b02b744739e525a --workers 4
quantcheck sweep --targets-file targets.txt --workers 6 --json-out sweep.json --md-out sweep.md --html-out sweep.html
quantcheck chat  --openai-url http://127.0.0.1:8080 --model my-model
quantcheck order --openai-url http://127.0.0.1:8080 --model my-model --prefix "The correct answer is **"
```

Or drop the reusable GitHub Action into CI:

```yaml
- uses: na-dev-12/quantcheck@v0.7.0
  with:
    target: hf://Qwen/Qwen3-14B-FP8@9a283b4a5efbc09ce247e0ae5b02b744739e525a
    html-out: quantcheck-report.html
```

---

## Upstream Patch for `mlx-lm` Batch-8 GPTQ NaNs

In `mlx_lm/quant/gptq.py` (`mlx-lm 0.32.2`, lines 47–48; standalone file at [`mlx-gptq-nan-patch.md`](mlx-gptq-nan-patch.md)):

```diff
--- a/mlx_lm/quant/gptq.py
+++ b/mlx_lm/quant/gptq.py
@@ -44,7 +44,7 @@
         self.H = mx.array(0.0)
 
     def __call__(self, x, *args, **kwargs):
-        xf = x.flatten(0, -2)
+        xf = x.flatten(0, -2).astype(mx.float32)
         self.H = self.H + xf.T @ xf
         return self.module(x, *args, **kwargs)
```

Verified in isolation on the exact failing `batch_size=8` `Qwen3-0.6B` calibration set (`190,464 → 0` nonfinite values, `98,304 → 0` dead groups, reload parity passed, full `quantcheck gate` `PASS`). For upstream PR submission, pairing with `H = 0.5 * (H + H.T)` and an `isfinite(Hinv)` assertion is recommended for custom calibration corpora.

---

## Prior Art, Scope Limits, and Licensing

- **Prior art:** MLX CPU vs. Metal tie-breaking (`std::rint` vs. `round`) is documented in MLX (`mlx/backend/cpu/quantized.cpp`, `mlx/backend/metal/kernels/quantized.h`) and [Turbospark](https://github.com/whit3rabbit/turbospark). Batch-size nondeterminism is documented by [Thinking Machines](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/) and MLX issues [#4819](https://github.com/ml-explore/mlx/issues/4819) and [#5234](https://github.com/ml-explore/mlx/issues/5234).
- **Scope limits:** Live MLX behavioral checkpoint audits ran on `Qwen/Qwen3-0.6B` on one Apple M5 Max; live GGUF `IQ1_M` verification ran on `Qwen3-0.6B-UD-IQ1_M.gguf` and `SmolLM2-135M-Instruct.i1-IQ1_M.gguf`; live multi-shard remote `hf://` HTTP `206` Range scanning (`quantcheck weights` / `quantcheck sweep`) was verified on `35` pinned public 2026 Hub repositories (`1,533.67 GB` total across NVFP4, MXFP4, FP8, MLX, and remote GGUF; `110 passed, 2 skipped` / `112` total automated tests + `18/18` mutations killed in portable CI). Scale tiers beyond `sub_2b` are unvalidated heuristic defaults. Multi-shard remote `hf://` Range scans (safetensors and GGUF) remain `PASS_PARTIAL` (`experimental: true`) because packed weight bodies, large non-scale float matrices, or unsampled GGUF interior blocks are skipped, and OpenAI-compatible HTTP serving adapters remain `experimental`.
- **License:** `quantcheck` is Apache-2.0 (`https://github.com/na-dev-12/quantcheck/blob/main/LICENSE`) with zero bundled weights or benchmark text. `Qwen/Qwen3-0.6B` (`c1899de`) and `mlx-community/Qwen3-0.6B-4bit` (`73e3e38`) list Apache-2.0; if converted weights are hosted separately, follow Apache-2.0 Section 4.
