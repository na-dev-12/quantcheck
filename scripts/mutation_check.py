#!/usr/bin/env python3
"""Plant one bug at a time in a copy of the checker and confirm the test suite notices.

Each planted bug is a small text swap in one source file, for example "NaN in a BF16 tensor
is never counted". The original sources are never touched: every bug goes into a temporary copy
that is put first on PYTHONPATH, and the normal test suite runs against that copy.

A bug is "caught" when pytest exits with failing tests. A bug that leaves every test green is a
survivor, and the script exits 1. So does a bug whose text no longer matches the source, which
keeps this list honest when the code moves.

Usage:
    python scripts/mutation_check.py            # run every planted bug
    python scripts/mutation_check.py --list     # print the list and exit
    python scripts/mutation_check.py --only 3   # run one bug by number
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import NamedTuple

ROOT = Path(__file__).resolve().parent.parent
PACKAGE = ROOT / "src" / "quantcheck"


class Bug(NamedTuple):
    what: str
    file: str
    old: str
    new: str
    nth: int = 0  # which occurrence of `old` to replace, counting from 0


BUGS: list[Bug] = [
    # Safetensors value scan
    Bug("BF16 NaN and Inf are never seen", "weights.py", "is_nf = exp == 0x7F80", "is_nf = exp == 0x7F81"),
    Bug("F16 NaN and Inf are never seen", "weights.py", "is_nf = exp == 0x7C00", "is_nf = exp == 0x7C01"),
    Bug(
        "F32 and F64 NaN are never counted",
        "weights.py",
        'out["nan"] += int(np.count_nonzero(np.isnan(x)))',
        'out["nan"] += 0',
    ),
    Bug(
        "F32 and F64 +Inf are never counted",
        "weights.py",
        'out["pos_inf"] += int(np.count_nonzero(np.isposinf(x)))',
        'out["pos_inf"] += 0',
    ),
    Bug(
        "F32 and F64 -Inf are never counted",
        "weights.py",
        'out["neg_inf"] += int(np.count_nonzero(np.isneginf(x)))',
        'out["neg_inf"] += 0',
    ),
    Bug(
        "BF16 zero scales are never counted",
        "weights.py",
        'out["zero"] += int(np.count_nonzero(is_zero_exp & (frac == 0)))',
        'out["zero"] += 0',
        nth=1,
    ),
    Bug(
        "BF16 subnormal scales are never counted",
        "weights.py",
        'out["subnormal"] += int(np.count_nonzero(is_zero_exp & (frac != 0)))',
        'out["subnormal"] += 0',
        nth=1,
    ),
    Bug(
        "FP8 E4M3 NaN is never counted",
        "weights.py",
        'out["nan"] += int(np.count_nonzero(ax == np.uint8(0x7F)))',
        'out["nan"] += 0',
    ),
    Bug(
        "FP8 E5M2 NaN and Inf are never seen",
        "weights.py",
        "is_nf = exp == np.uint8(0x7C)",
        "is_nf = exp == np.uint8(0x7D)",
    ),
    Bug(
        "E8M0 NaN byte 0xFF is not recognised",
        "weights.py",
        'out["nan"] += int(np.count_nonzero(x == np.uint8(0xFF)))',
        'out["nan"] += int(np.count_nonzero(x == np.uint8(0xFE)))',
    ),
    Bug(
        "NVFP4 scales with the sign bit set are accepted",
        "weights.py",
        'out["invalid_sign"] += int(np.count_nonzero(is_neg_non_nan))',
        'out["invalid_sign"] += 0',
    ),
    Bug(
        "A scale far above its tensor's median is accepted",
        "weights.py",
        "        flagged |= pop_edges > median * OUTLIER_SCALE_RATIO\n",
        "        pass\n",
    ),
    Bug(
        "A scale above the absolute ceiling is accepted",
        "weights.py",
        "flagged = pop_edges >= OUTLIER_SCALE_CEILING",
        "flagged = pop_edges >= np.inf",
    ),
    Bug(
        "An absurd MLX bias is accepted",
        "weights.py",
        "                elif is_quant_bias:\n",
        "                elif False:\n",
    ),
    Bug(
        "Constant 4-bit code groups are never found",
        "weights.py",
        "all_same = np.all(blk == rep_word[:, :, None], axis=2)",
        "all_same = np.zeros(blk.shape[:2], dtype=bool)",
    ),
    # Safetensors verdict
    Bug(
        "A file where nothing was checked still passes",
        "weights.py",
        "    if value_scanned_tensors == 0:\n",
        "    if False:\n",
    ),
    Bug(
        "An unknown dtype is skipped without a word",
        "weights.py",
        "unknown_dtype_tensors[t_key] = dtype",
        "pass",
    ),
    Bug(
        "NaN or Inf does not fail the file",
        "weights.py",
        '    if total_nonfinite > 0:\n        status = "FAIL"\n',
        "    if total_nonfinite > 0:\n        status = status\n",
    ),
    Bug(
        "A payload shorter than its header says does not fail the file",
        "weights.py",
        '    if layout_errors:\n        status = "FAIL"\n',
        "    if layout_errors:\n        status = status\n",
    ),
    Bug(
        "Zero scales do not warn",
        "weights.py",
        '        elif status == "PASS":\n            status = "WARN"\n        forensics_note = ""\n',
        '        elif False:\n            status = "WARN"\n        forensics_note = ""\n',
    ),
    Bug(
        "A header entry with no offsets is accepted",
        "weights.py",
        "        if problem:\n",
        "        if False:\n",
    ),
    # GGUF
    Bug("GGUF F16 block scales: NaN and Inf are never seen", "gguf.py", "is_nf = exp == 0x7C00", "is_nf = exp == 0x7C01"),
    Bug("GGUF BF16: NaN and Inf are never seen", "gguf.py", "is_nf = exp == 0x7F80", "is_nf = exp == 0x7F81"),
    Bug(
        "GGUF F32 tensors: NaN is never counted",
        "gguf.py",
        "nan = int(np.count_nonzero(np.isnan(arr)))",
        "nan = 0",
    ),
    Bug(
        "GGUF NVFP4 scales with the sign bit set are accepted",
        "gguf.py",
        "invalid_sign = int(np.count_nonzero(is_neg_non_nan))",
        "invalid_sign = 0",
    ),
    Bug(
        "GGUF MXFP4 NaN byte 0xFF is not recognised",
        "gguf.py",
        "nan = int(np.count_nonzero(u8 == np.uint8(0xFF)))",
        "nan = int(np.count_nonzero(u8 == np.uint8(0xFE)))",
    ),
    Bug(
        "GGUF IQ1_M scale is rebuilt from the wrong nibble",
        "gguf.py",
        "((high[:, 0] >> 4) & 0x0F)",
        "(high[:, 0] & 0x0F)",
    ),
    Bug(
        "A GGUF file where nothing was checked still passes",
        "gguf.py",
        "    if value_checked_tensors == 0:\n",
        "    if False:\n",
    ),
    Bug(
        "A corrupt GGUF length field is read without a bound",
        "gguf.py",
        "    if left is not None and n > left:\n",
        "    if False:\n",
    ),
    Bug(
        "GGUF NaN or Inf does not fail the file",
        "gguf.py",
        '    if total_nonfinite > 0:\n        status = "FAIL"\n',
        "    if total_nonfinite > 0:\n        status = status\n",
    ),
    # Remote scans
    Bug(
        "Remote safetensors: NaN or Inf does not fail",
        "remote.py",
        '    if total_nonfinite > 0:\n        status = "FAIL"\n',
        "    if total_nonfinite > 0:\n        status = status\n",
        nth=0,
    ),
    Bug(
        "Remote GGUF: NaN or Inf does not fail",
        "remote.py",
        '    if total_nonfinite > 0:\n        status = "FAIL"\n',
        "    if total_nonfinite > 0:\n        status = status\n",
        nth=1,
    ),
    Bug(
        "Remote safetensors: an absurd scale does not warn",
        "remote.py",
        "    if total_outlier_scales > 0:\n",
        "    if False:\n",
    ),
    Bug(
        "Remote safetensors: a file with nothing to check is not UNSUPPORTED",
        "remote.py",
        '    elif total_scanned_tensors == 0:\n        status = "UNSUPPORTED"\n',
        '    elif total_scanned_tensors == 0:\n        status = "PASS_PARTIAL"\n',
    ),
    # fingerprint --compare
    Bug(
        "fingerprint --compare says the two checkpoints match when they differ",
        "fingerprint.py",
        "identical = not (changed_scales or changed_biases or changed_codes or changed_decoded_f32 or changed_float_tensors)",
        "identical = True",
    ),
    # Command line
    Bug(
        "FAIL exits 0",
        "cli.py",
        "    if status in _FAIL_STATUSES:\n        return 2\n",
        "    if status in _FAIL_STATUSES:\n        return 0\n",
    ),
    Bug("--strict does not turn WARN into exit 2", "cli.py", "        return 2 if strict else 0\n", "        return 0\n"),
    Bug(
        "An unreadable model file is a traceback again",
        "cli.py",
        "except (OSError, RuntimeError, ValueError, http.client.HTTPException, urllib.error.URLError) as exc:",
        "except (OSError, RuntimeError, http.client.HTTPException, urllib.error.URLError) as exc:",
    ),
]


def _pytest(pythonpath: Path) -> subprocess.CompletedProcess[str]:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(pythonpath)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return subprocess.run(
        [sys.executable, "-m", "pytest", "-x", "-q", "-p", "no:cacheprovider", str(ROOT / "tests")],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
    )


def _copy_package(dest: Path) -> Path:
    shutil.copytree(PACKAGE, dest / "quantcheck", ignore=shutil.ignore_patterns("__pycache__"))
    return dest / "quantcheck"


def _plant(bug: Bug, package: Path) -> None:
    path = package / bug.file
    text = path.read_text(encoding="utf-8")
    parts = text.split(bug.old)
    if len(parts) - 1 <= bug.nth:
        raise LookupError(f"{bug.file}: text to replace not found (occurrence {bug.nth}): {bug.old!r}")
    mutated = bug.old.join(parts[: bug.nth + 1]) + bug.new + bug.old.join(parts[bug.nth + 1 :])
    compile(mutated, str(path), "exec")  # a planted bug must still be valid Python
    path.write_text(mutated, encoding="utf-8")


def _run_bug(bug: Bug) -> tuple[str, str]:
    """Return (verdict, detail). Verdict is caught, survived or broken."""
    with tempfile.TemporaryDirectory(prefix="quantcheck-mutation-") as tmp:
        try:
            _plant(bug, _copy_package(Path(tmp)))
        except (LookupError, SyntaxError) as exc:
            return "broken", str(exc)
        proc = _pytest(Path(tmp))
    if proc.returncode == 1:
        failed = [ln for ln in proc.stdout.splitlines() if ln.startswith("FAILED ")]
        return "caught", failed[0][len("FAILED ") :].split(" - ")[0] if failed else ""
    if proc.returncode == 0:
        return "survived", "every test still passes"
    return "broken", f"pytest exited {proc.returncode}: {(proc.stdout + proc.stderr).strip()[-300:]}"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--list", action="store_true", help="Print the planted bugs and exit.")
    ap.add_argument("--only", type=int, help="Run a single bug by its number.")
    ap.add_argument("--jobs", type=int, default=min(4, os.cpu_count() or 1), help="Bugs to run at once.")
    args = ap.parse_args()

    numbered = list(enumerate(BUGS, start=1))
    if args.list:
        for i, bug in numbered:
            print(f"{i:>2}. {bug.what} ({bug.file})")
        return 0
    if args.only is not None:
        numbered = [(i, b) for i, b in numbered if i == args.only]
        if not numbered:
            ap.error(f"--only must be between 1 and {len(BUGS)}")

    # The unchanged copy has to pass first, and has to be the copy that gets imported.
    with tempfile.TemporaryDirectory(prefix="quantcheck-mutation-") as tmp:
        _copy_package(Path(tmp))
        env = dict(os.environ, PYTHONPATH=tmp, PYTHONDONTWRITEBYTECODE="1")
        where = subprocess.run(
            [sys.executable, "-c", "import quantcheck; print(quantcheck.__file__)"],
            cwd=ROOT,
            env=env,
            capture_output=True,
            text=True,
        ).stdout.strip()
        if not where or Path(where).resolve().parent != (Path(tmp) / "quantcheck").resolve():
            print("mutation check: the temporary copy is not the package that gets imported; nothing was tested")
            return 1
        base = _pytest(Path(tmp))
        if base.returncode != 0:
            print("mutation check: the unchanged tests do not pass, so a failing test would prove nothing")
            print(base.stdout[-2000:])
            return 1

    with ThreadPoolExecutor(max_workers=max(1, args.jobs)) as pool:
        results = list(pool.map(lambda item: _run_bug(item[1]), numbered))

    caught = 0
    for (i, bug), (verdict, detail) in zip(numbered, results):
        caught += verdict == "caught"
        print(f"{i:>2}. {verdict:<8} {bug.what}" + (f"  [{detail}]" if detail else ""))
    print(f"mutation check: {len(numbered)} planted bugs, {caught} caught")
    return 0 if caught == len(numbered) else 1


if __name__ == "__main__":
    raise SystemExit(main())
