"""Build one exercise in a temporary directory. Only the rowmax oracle needs NumPy."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
TARGETS = {
    "w01": ("起步实验", "test.cpp", ["1"]),
    "w02": ("起步实验", "test.cpp", ["2"]),
    "basic": ("起步实验", "test.cpp", []),
    "pool": ("cpp", "check.cpp", ["pool"]),
    "queue": ("cpp", "check.cpp", ["queue"]),
    "advanced": ("cpp", "check.cpp", []),
    "locality": ("cpp", "locality.cpp", []),
    "rowmax": ("cpp", "rowmax.cpp", []),
}


def compiler_path(compiler: str | None = None) -> Path:
    programs = [compiler] if compiler else ["c++", "g++", "clang++", "cl", "zig"]
    for item in programs:
        if path := shutil.which(item):
            return Path(path).absolute()
    if not compiler:
        local = ROOT / ".toolchain" / "ziglang" / ("zig.exe" if os.name == "nt" else "zig")
        if local.is_file():
            return local
    raise FileNotFoundError("C++17 compiler missing. See README.md for local setup or pass --cxx.")


def compile_run(target: str, reference: bool = False, compiler: str | None = None) -> int:
    cxx = compiler_path(compiler)
    name = cxx.stem.lower()
    base, source, args = TARGETS[target]
    locality = target in ("locality", "rowmax")
    print(
        f"C++17 | {name} | {target} | "
        + ("benchmark" if locality else "reference" if reference else "practice"),
        file=sys.stderr,
        flush=True,
    )
    with tempfile.TemporaryDirectory(prefix="infra-cpp-") as tmp:
        out = Path(tmp)
        files = [source]
        if not locality:
            if not reference:
                files.append("practice.hpp")
            elif base == "cpp":
                files.append("reference.hpp")
            else:
                files.append("solution/answer.hpp")
        for rel in files:
            dest = out / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / base / rel, dest)
        exe = out / ("lab.exe" if os.name == "nt" else "lab")
        env = os.environ.copy()
        if name in ("cl", "clang-cl"):
            opts = ["/nologo", "/std:c++17", "/EHsc", "/W4", "/utf-8"]
            if reference and not locality:
                opts.append("/DREFERENCE")
            if locality:
                opts.append("/O2")
            cmd = [str(cxx), *opts, source, "/Fe:" + exe.name]
        else:
            prefix = [str(cxx), "c++"] if name == "zig" else [str(cxx)]
            opts = ["-std=c++17", "-Wall", "-Wextra", "-pthread"]
            if reference and not locality:
                opts.append("-DREFERENCE")
            if locality:
                opts.append("-O2")
            cmd = [*prefix, *opts, source, "-o", exe.name]
        result = subprocess.run(cmd, cwd=out, env=env, timeout=300, stdout=sys.stderr)
        if result.returncode:
            return result.returncode
        if target == "rowmax":
            # Never overwrite a device result: create independent cases under tmp.
            from infra_lab.device import fixture, verify

            for rows, width, cores in [(1, 1, 8), (17, 127, 8), (17, 1024, 8), (17, 1025, 8)]:
                case = out / f"cpu-{width}"
                fixture(case, rows=rows, width=width, cores=cores)
                subprocess.run(
                    [str(exe), str(rows), str(width), str(cores)], cwd=case, timeout=30, check=True
                )
                result = verify(case, "rowmax")
                print("CPU rowmax PASS", result["shape"], "max_abs", result["max_abs"])
            return 0
        return subprocess.run([str(exe), *args], cwd=out, timeout=45).returncode


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", choices=TARGETS)
    parser.add_argument("--reference", action="store_true", help="compile the supplied solution")
    parser.add_argument("--cxx", help="C++17 compiler path or command name")
    args = parser.parse_args()
    try:
        return compile_run(args.target, args.reference, args.cxx)
    except (ImportError, OSError, ValueError, AssertionError, subprocess.SubprocessError) as exc:
        print("C++ CHECK FAILED:", exc, file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
