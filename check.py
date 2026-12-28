"""Run the reference suite from anywhere. Student work is never overwritten."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent


def run(argv, *, cwd=ROOT, timeout=120):
    print("+", " ".join(str(x) for x in argv), flush=True)
    env = dict(
        os.environ,
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONUTF8="1",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
    )
    subprocess.run(argv, cwd=cwd, env=env, check=True, timeout=timeout)


def cpp_check(compiler):
    for target in ("basic", "advanced", "rowmax"):
        run(
            [
                sys.executable,
                "-X",
                "utf8",
                "cpp_lab.py",
                target,
                "--reference",
                *(["--cxx", compiler] if compiler else []),
            ],
            timeout=350,
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--cpp", action="store_true", help="also compile and run C++17 reference checks and rowmax"
    )
    p.add_argument("--cxx", help="compiler executable, implies --cpp")
    p.add_argument("-v", "--verbose", action="store_true")
    a = p.parse_args()
    if sys.version_info < (3, 10):
        p.error("use Python 3.10 or newer")
    try:
        import numpy as np
    except ImportError:
        p.error("NumPy missing. Run python -m pip install -r requirements.txt in your environment.")
    print("Python", sys.version.split()[0], "NumPy", np.__version__, flush=True)
    try:
        python = [sys.executable, "-X", "utf8"]
        run([*python, "起步实验/lab.py", "answer"])
        run([*python, "起步实验/runtime_lab.py", "test"])
        run([*python, "-m", "unittest", "discover", "-s", "tests", *(["-v"] if a.verbose else [])])
        if a.cpp or a.cxx:
            cpp_check(a.cxx)
    except (OSError, subprocess.SubprocessError) as exc:
        print("CHECK FAILED:", exc, file=sys.stderr)
        return 1
    print("PASS: reference code and saved results. Learner submissions are graded separately.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
