# Usage reference

Everything past the front page: install variants, the GitHub Action, every command, what the verdicts mean, and the limits of each check.

## Install

Requires Python 3.10+. The core package depends only on `numpy` and ships a PEP 561 `py.typed` marker; offline safetensors/GGUF scanning, single/multi-shard HTTP `206` Range safetensors and GGUF scanning, Hub sweeps, self-contained HTML reports, OpenAI-compatible HTTP checks, offline trace grading, and `llama.cpp` memory scans run without MLX or a GPU.

The name `quantcheck` on PyPI belongs to a different project, so install from GitHub:

```sh
# Core install (Linux, macOS, CI; NumPy only)
pip install "git+https://github.com/na-dev-12/quantcheck.git"

# Apple Silicon with the MLX backend (for the kl, order, chat and runtime commands)
pip install "quantcheck[mlx] @ git+https://github.com/na-dev-12/quantcheck.git"

# Editable install from a local clone
pip install -e .
pip install -e ".[mlx]"
```

## Short verdicts

`quantcheck weights TARGET` prints the full JSON report. Add `--summary` to print a few lines instead, and `--json-out FILE` to keep the JSON as well. `quantcheck demo` scans three tiny built-in files and needs no network.

## GitHub Actions

Gate local `.safetensors` checkpoints, `.gguf` builds, multi-shard `hf://org/repo@<sha>` repositories, remote GGUF URLs, or Hub sweeps in CI in 4 lines:

```yaml
- uses: na-dev-12/quantcheck@v0.7.0
  with:
    target: hf://Qwen/Qwen3-14B-FP8@9a283b4a5efbc09ce247e0ae5b02b744739e525a
    html-out: quantcheck-report.html
```

The composite action targets POSIX runners (`ubuntu-latest` / `macos-latest`), installs `quantcheck` from the normalized local `$GITHUB_ACTION_PATH` into an isolated temporary virtual environment (never using the unrelated PyPI `quantcheck` package), passes all inputs strictly through `env:` variables without shell interpolation, and writes a Markdown summary to `$GITHUB_STEP_SUMMARY`. Optional inputs include `command` (`weights` default, `gate`, `fingerprint`, or `sweep`), `targets-file` (for `sweep`), `workers` (default `"4"`), `compare`, `fail-on-zero-scales`, `offline` (default `"true"` for `gate`), `json-out`, `md-out`, `html-out`, `step-summary`, `hf-token` (exported via `HF_TOKEN`, never on the CLI), `setup-python`, and `python-version`; outputs expose `status`, `exit-code`, `json-path`, `md-path`, and `html-path`.

## Commands

### Local safetensors + Apple Silicon MLX (verified on `Qwen/Qwen3-0.6B`)

```sh
# Full BF16-referenced gate with a constraining MCQ prefix (add --strict in CI to fail on WARN / PASS_PARTIAL)
quantcheck gate /path/to/quantized-ckpt \
  --ref /path/to/bf16-base \
  --prefix "The correct answer is **" \
  --strict \
  --json-out gate.json \
  --md-out scorecard.md \
  --html-out report.html

# Local safetensors scan, memory-mapped (no MLX required)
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

### GGUF, remote files, Hub sweeps and OpenAI-compatible servers

JSON outputs from GGUF, remote Range, and OpenAI-compatible paths include `"experimental": true` to indicate partial-download or format-specific coverage boundaries.

```sh
# Native zero-copy GGUF v2/v3 tensor & scale scan (all 37 ggml_type layouts in llama.cpp 533fce6b: Q/K/IQ incl. IQ1_M, TQ/PTQ, MXFP4, NVFP4, F8_E4M3, F16/BF16/F32/F64, I8..I64)
quantcheck weights /path/to/model-Q4_K_M.gguf

# Remote GGUF header + strided block-scale scan via HTTP 206 Range (emits PASS_PARTIAL)
quantcheck weights hf://ego-ai/Gemma-4-31B-Persona-Voice-GGUF@9791d4282fa7ccd5ef5b24818fbcf7b20f8c50e2/Gemma-4-31B-Persona-Voice-Q4_K_M.gguf --workers 4

# Multi-shard or single-file remote safetensors scan via HTTP 206 Range (emits PASS_PARTIAL)
# Pin immutable commits with @<sha>; auto-reads config.json and model.safetensors.index.json when present.
quantcheck weights hf://Qwen/Qwen3-14B-FP8@9a283b4a5efbc09ce247e0ae5b02b744739e525a --workers 4

# Parallel multi-repo Hub sweep from a targets file with an HTML report
quantcheck sweep --targets-file targets.txt --workers 6 --json-out sweep.json --md-out sweep.md --html-out sweep.html

# Behavioral gates against OpenAI-compatible servers (llama-server / vLLM / SGLang / Ollama)
quantcheck chat  --openai-url http://127.0.0.1:8080 --model my-model
quantcheck order --openai-url http://127.0.0.1:8080 --model my-model \
  --prefix "The correct answer is **"

# Optional opt-in deployment VRAM budget & accounting check
quantcheck memory run.log --baseline baseline.log --budget-mib 12600
```

## Verdicts and exit codes

`quantcheck gate` tracks coverage across all four artifact gates (`weights`, `kl`, `order`, `chat`) and keeps `checkpoint_verdict` separate from opt-in `deployment_verdict` (`--memory-log` / `--budget-mib`):

| Status | Meaning | Default Exit | `--strict` Exit |
|---|---|---:|---:|
| `PASS` | All four artifact gates executed and passed | `0` | `0` |
| `PASS_PARTIAL` | Executed gates passed, but one or more gates were skipped, used unbound external traces, or ran with partial coverage (e.g. `--offline`, no `--ref`, GGUF/remote target, missing MLX) | `0` | `2` |
| `WARN` | Non-fatal warning (e.g. unconstrained prompt mass `< 50%`, duplicate `lm_head`, KL warn band, valid exact-zero or subnormal scale, a finite scale or bias far outside its tensor's range, a file with nothing to check, an unknown dtype, `fingerprint --compare` finding that two checkpoints differ, `config.json` warning such as `missing_kv_cache_scales`, unscanned GGUF layout) | `0` | `2` |
| `FAIL` | Blocking artifact, structural quantization contract failure, or deployment budget failure | `2` | `2` |
| `ERROR` / `UNSUPPORTED` | Gate execution error, a model file that cannot be parsed, incompatible tokenizers, zero scannable remote tensors, or unrecognized status (fail-closed) | `2` | `2` |

Runtime diagnostics (`batch`, `fingerprint`) run inside exception guards so advisory errors never discard the artifact verdict or JSON report. When `weights` fails, `gate` short-circuits immediately without loading MLX or running downstream diagnostics.

## What each command checks

| Layer | Command | Status | What It Checks |
|---|---|---|---|
| **Artifact Gate 1** | `quantcheck weights`, `sweep` | Verified on local MLX safetensors, 2 public `IQ1_M` GGUFs, synthetic FP8/GGUF fixtures, and 35 pinned Hub repos (NVFP4/MXFP4/FP8/MLX/remote GGUF) | Bit-level NaN/+Inf/−Inf on float & FP8 safetensors (`F16`/`BF16`/`F32`/`F64`/`F8_E4M3`/`F8_E5M2`/`F8_E8M0`), config-gated MXFP4 `U8→F8_E8M0` scales (OpenAI/MLX/AMD Quark), config-gated NVFP4 `F8_E4M3→UE4M3` negative sign-bit detection (`invalid_scale_detail`), row-structured dead-neuron vs. partial-block MoE zero-scale analysis (`zero_scale_forensics`: whole zero rows, whole zero cols, partial zero blocks, `gate_proj`/`up_proj` exact-index symmetry, and cross-layer shift fingerprints), `config.json` <-> safetensors quantization contract verification (`config_contract_issues`), local and remote HTTP `206` GGUF v2/v3 scanning across all `37` `ggml_type` layouts in `llama.cpp` `533fce6b` (including split-scale `IQ1_M`, `MXFP4`, `NVFP4`, `TQ1_0`/`TQ2_0`/`PTQ1_0`, `Q1_0`/`Q2_0`, `F8_E4M3`, `I8..I64`), 14 Hub scale suffix conventions, separated exact-zero vs. finite subnormal tracking, a warning for finite scales and MLX biases more than 1,000,000 times their tensor's median or above 1e15, split all-zero vs. non-zero-decoded constant-code 4-bit groups, layout span integrity, duplicate keys, and tied `lm_head` checks. Remote HTTP `206` scans validate `model.safetensors.index.json` / GGUF tensor directories, enforce exact `Content-Range` coordinates, `ETag` + `If-Match` pinning (rejecting HTTP `412` and HTTP `200`), scope `HF_TOKEN` to trusted HF HTTPS hosts with cross-origin auth stripping, and emit `PASS_PARTIAL` (or `UNSUPPORTED` if 0 eligible tensors exist). |
| **Artifact Gate 2** | `quantcheck kl` | Verified on `Qwen3-0.6B` MLX | Token-level forward $D_{\text{KL}}(P_{\text{ref}} \| Q_{\text{cand}})$ on greedy BF16 continuations with prompt-clustered 95% bootstrap CI, separate opening vs. subsequent summaries, tokenizer/vocab compatibility check, and strict RFC 8259 JSON (`allow_nan=False`). Thresholds outside `sub_2b` are unvalidated heuristics overrideable via `--max-mean-kl`. |
| **Artifact Gate 3** | `quantcheck order` | Verified on `Qwen3-0.6B` MLX & traces; `experimental` on OpenAI HTTP | Paired forward/reversed MCQ accuracy, 95% Wilson CIs, `< 50%` median letter-mass `UNCONSTRAINED_TAIL_NOISE` check, tie bounds (`first`/`last`/`unique`), and BF16-relative exact McNemar deltas. |
| **Artifact Gate 4** | `quantcheck chat` | Verified on `Qwen3-0.6B` MLX & traces; `experimental` on OpenAI HTTP | Dynamically discovered control/reasoning/tool tokens (`added_tokens_decoder`), `enable_thinking=False` leak rate + 95% Wilson CI, EOS stop count, and 3× repeating n-gram loops. |
| **Deployment Check** | `quantcheck memory` | Verified on `Qwen4-35B-A3B` `llama.cpp` logs | Opt-in `--budget-mib` and `> 2 MiB` self-accounting check (`deployment_verdict`); auxiliary GPU categories (e.g. `rotation`) log as `INFO`. |
| **Runtime Advisories** | `quantcheck runtime`, `fingerprint` | Verified on M5 Max / H200 / GB10 | Non-blocking `B=1` vs. `B=N` drift with BF16 control & right-padding check, 512-offset/row-count kernel probes, shard SHA-256 digests, CPU-vs-GPU tie-break witness, and multi-shard decoded-float32 vs. packed-code diff (`BF16`/`F16`/`F32`) with full per-shard provenance (`shards_a`/`shards_b`). |

## Scope limits

- Behavioral MLX multi-checkpoint validation covers one model family and size (`Qwen/Qwen3-0.6B` on Apple M5 Max), supplemented by H200 and DGX Spark GB10 kernel sweeps and `Qwen4-35B-A3B` `llama.cpp` memory logs.
- Scale-tier KL thresholds for `2B–14B` and `14B+` are unvalidated heuristic defaults until multi-scale Hub calibration runs; pass `--max-mean-kl` for explicit policy control.
- GGUF scale scanning checks super-block scales (`d`, `dmin`, `MXFP4` `E8M0`, and `NVFP4` `UE4M3` including invalid sign-bit scales in `invalid_scale_detail`) plus element-wise float/FP8 tensors (`F16`/`BF16`/`F32`/`F64`/`F8_E4M3`) and integer tensor byte spans (`I8`/`I16`/`I32`/`I64`). On remote HTTP `206` GGUF scans (`gguf_remote`), small/1D norm and float tensors are fetched in full while large quantized tensors are scanned via deterministic boundary (+ midpoint on `>= 32 MiB` tensors) strided block windows with explicit `block_coverage_fraction`; run local `quantcheck weights` on disk when 100% of every super-block in a multi-GB GGUF must be inspected. For `IQ1_M`, scale scanning covers the 16-bit FP16 scale out of 448 bits per block (matching `ggml_validate_row_data` finiteness checks); compare file SHA-256 digests to catch arbitrary payload drift. In GGUF JSON output, `checked_quant_blocks` is the canonical super-block counter; `checked_4bit_groups` is retained as a legacy alias of `checked_quant_blocks` and does not imply 4-bit weights or value-bit checks. Finite GGUF subnormal scales (`FP16`/`F32`, `MXFP4` `0x00..0x01`, `NVFP4` `0x01..0x07`) are recorded in `subnormal_scale_detail` and `info_notes` without triggering `WARN`, whereas safetensors scale subnormals (including `F8_E4M3` `0x01..0x07` and `F8_E8M0` `0x00`) emit `WARN` (`exit 2` under `--strict`), and exact-zero super-block scales emit `WARN` (`exit 0` by default; `exit 2` under `--strict` or `--fail-on-zero-scales`, even when `ggml` accepts a valid zero block). Big-endian hosts remain untested.
- Local multi-shard `fingerprint --compare` and `gate --compare` scan every `.safetensors` file in each directory (expecting one checkpoint per directory, validating `model.safetensors.index.json` when present without opening index-supplied paths) and unpack MLX 4-bit triples (`U32` weights with `.scales`/`.biases`, 8 nibbles per word); non-4-bit MLX bitwidths are not separately decoded from `config.json`, and multi-GB throughput and peak RSS on 8B–70B+ sharded directories remain untested. The reusable GitHub Action requires POSIX runners (`ubuntu-latest` / `macos-latest`).
- Remote `hf://` safetensors scanning inspects headers, `config.json`, `model.safetensors.index.json`, and eligible float/scale/bias/norm tensors via HTTP `206` Range requests (emitting `PASS_PARTIAL` when clean), skipping packed integer/FP4 weight bodies and large non-scale float tensors (such as large `F8_E4M3` weight matrices). In my 35-repo Hub census (`1,533.67 GB` of files), the share of bytes read ranged from `0.001%` (FP8 diffusion) and `0.02%–0.22%` (FP8 LLMs & large remote GGUFs) to `4.0%–9.5%` (NVFP4/MXFP4) and `10.5%–11.2%` (MLX 4-bit group-64). The four remote GGUF files under 3 GB sit outside those ranges, at `0.44%` to `17.05%`. Run local `quantcheck weights` on disk when full packed weight bodies or large FP8 weight matrices must also be verified element-by-element.
- Passing `quantcheck` is a pre-upload integrity check, not a substitute for full generative coding, math, or long-context evaluation.

## Tests and CI

```sh
pip install -e ".[dev]"
pytest -v
python scripts/mutation_check.py
```

The suite runs in portable NumPy-only Linux CI across Python 3.10, 3.11, and 3.12. The `2` skipped tests require local Apple Silicon MLX. The mutation check runs on Python 3.12: it plants one bug at a time in a temporary copy of the package and fails if the tests still pass. CI also runs an isolated wheel build test (verifying `LICENSE` and `py.typed`) and a `test-action` job exercising `./` against clean/planted-NaN safetensors/GGUF fixtures and multi-target `sweep` reports.
