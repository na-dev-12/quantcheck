# quantcheck

I wanted to know if a quantized model could load without complaint and still be broken inside. It can. A stock quantizer wrote me a 4-bit model that loaded fine and held 190,464 NaN and infinite values.

quantcheck reads a model file and tells you if the numbers in it are broken, before you upload it or run it.

The quantizer was GPTQ in mlx-lm, at its default batch size of 8, and the bad values sat in the scales and biases. The fix changes one line. It is [open upstream](https://github.com/ml-explore/mlx-lm/pull/2230) and not merged yet. The [check log](https://huggingface.co/datasets/na-dev-12/format-vs-perplexity-qwen3-0.6b/blob/main/data/checks/gptq_batch8_finite.txt) lists the 6 tensors.

It is for anyone who quantizes models, or downloads quantized ones, and wants to know the file is sane before trusting it.

## Install

```sh
pip install "git+https://github.com/na-dev-12/quantcheck.git"
```

The name `quantcheck` on PyPI belongs to a different project, so install from GitHub. It needs Python 3.10 or newer, and NumPy is the only dependency.

## Try it

```sh
quantcheck demo
```

```
PASS  clean.safetensors
      3 tensors, 64 scales, 0 NaN or Inf
FAIL  nan-scales.safetensors
      3 tensors, 64 scales, 6 NaN or Inf
      6 nonfinite value(s) across 2 tensor(s) (nan=3, +inf=0, -inf=3)
WARN  one-flipped-bit.safetensors
      3 tensors, 64 scales, 0 NaN or Inf
      1 finite scale(s) across 1 tensor(s) are more than 1,000,000x their tensor's median or above 1e+15 (largest about 6.02e+36 in layer.scales, median there about 0.0123)
```

The demo builds three tiny files and scans them. Nothing is downloaded. Then point it at a real one, a local path or a Hub repo:

```sh
quantcheck weights hf://mlx-community/Qwen3-0.6B-4bit@73e3e38d981303bc594367cd910ea6eb48349da8 --summary
```

```
PASS_PARTIAL hf://mlx-community/Qwen3-0.6B-4bit@73e3e38d981303bc594367cd910ea6eb48349da8
      704 tensors, 9,312,256 scales, 0 NaN or Inf
      read 37.5 MB of 335.5 MB
      partial coverage: single-file HTTP 206 Range scan inspects eligible float scales/biases/norms only; packed weight bodies and large non-scale float tensors were skipped
```

Without `--summary` you get the full JSON report. The exit code is 2 on FAIL or ERROR. Add `--strict` to get 2 on WARN and PASS_PARTIAL as well.

## What it checks

It reads safetensors and GGUF files, on disk or over `hf://` and `https://`.

| In the file | Verdict |
|---|---|
| NaN or Inf in a float tensor (BF16, F16, F32, F64, FP8) | FAIL |
| A tensor whose bytes do not match its header | FAIL |
| An NVFP4 scale with the sign bit set | FAIL |
| A scale that is exactly zero, or a subnormal scale in safetensors | WARN |
| In safetensors, a finite scale or MLX bias more than 1,000,000 times its tensor's median, or above 1e15 | WARN |
| 4-bit groups stuck on one code | WARN, or FAIL above 1% of groups |
| `config.json` promises scales the file does not have | WARN or FAIL |
| Nothing it could check, or a dtype it does not know | WARN |
| A file it cannot parse | ERROR |

There are more commands. `kl`, `order` and `chat` test how the model behaves, `fingerprint --compare` diffs two checkpoints, and `gate` runs the checks together. Some need MLX on Apple Silicon. They are in [docs/USAGE.md](docs/USAGE.md).

## What it does not check

A PASS means the numbers it read are finite and plausible. It does not mean the model is good, so you still need your own evals. A Hub scan reads only scales, biases, norms and other small float tensors, which is why the verdict above is PASS_PARTIAL. Flipped bits inside the packed 4-bit codes pass even on a full local scan, because every code is a valid code. A GGUF scale that is finite but absurdly large also passes, because that check runs on safetensors only.

## Tests

```sh
git clone https://github.com/na-dev-12/quantcheck.git && cd quantcheck
pip install -e ".[dev]"
pytest
python scripts/mutation_check.py
```

`pytest` runs 135 tests, and 2 of them need MLX on Apple Silicon and skip elsewhere. The mutation check plants 38 bugs in a copy of the checker, one at a time, and confirms the tests catch each one. Its last line reads `mutation check: 38 planted bugs, 38 caught`. CI runs both.

## More

- [docs/FINDINGS.md](docs/FINDINGS.md): what each check found, version by version.
- [docs/CENSUS.md](docs/CENSUS.md): a scan of 35 public Hub repos. I re-ran 12 of them on the current code.
- [docs/USAGE.md](docs/USAGE.md): every command, the GitHub Action, verdicts, exit codes and limits.
- [docs/BENCHMARK_REPORT.md](docs/BENCHMARK_REPORT.md) and [docs/MODEL_CARD.md](docs/MODEL_CARD.md): the Qwen3-0.6B study behind the tool.
- [docs/mlx-gptq-nan-patch.md](docs/mlx-gptq-nan-patch.md): the one-line GPTQ fix.

## Credits and prior work

- [ModelScan](https://github.com/protectai/modelscan) is the better-known model file scanner. It looks for unsafe code hidden in a file. quantcheck looks only at the numbers.
- The GGUF block layouts and validity rules follow [llama.cpp](https://github.com/ggml-org/llama.cpp) and ggml. The IQ1_M layout is [ikawrakow](https://github.com/ikawrakow)'s.
- The file format is Hugging Face's [safetensors](https://github.com/huggingface/safetensors). The GPTQ quantizer is part of [mlx-lm](https://github.com/ml-explore/mlx-lm).
- CPU and Metal rounding differences in MLX are documented in MLX's own source and by [Turbospark](https://github.com/whit3rabbit/turbospark).
- Batch-size nondeterminism is covered by [Thinking Machines](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/) and MLX issues [#4819](https://github.com/ml-explore/mlx/issues/4819) and [#5234](https://github.com/ml-explore/mlx/issues/5234).

## Licence

Copyright 2026 Nabil Azim. Apache-2.0, see [LICENSE](LICENSE) and [NOTICE](NOTICE).
