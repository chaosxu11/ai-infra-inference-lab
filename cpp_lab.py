"""Compile C++17 exercises in a temporary directory. Replay and rowmax need NumPy."""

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
    "replay": ("my_runtime", "main.cpp", []),
    "w01": ("起步实验", "test.cpp", ["1"]),
    "w02": ("起步实验", "test.cpp", ["2"]),
    "basic": ("起步实验", "test.cpp", []),
    "pool": ("cpp", "check.cpp", ["pool"]),
    "queue": ("cpp", "check.cpp", ["queue"]),
    "advanced": ("cpp", "check.cpp", []),
    "locality": ("cpp", "locality.cpp", []),
    "rowmax": ("cpp", "rowmax.cpp", []),
}

REPLAY_CASES = [(5, 3, 3), (1, 1, 8), (6, 1, 3), (4, 3, 4), (7, 2, 1), (13, 5, 4), (64, 16, 5)]
REPLAY_FIELDS = ("turn", "positions", "kv", "generated", "accepted", "finished")


def check_replay_output(output: str, trace: list[dict]) -> None:
    """Compare student control flow with the decoder, substituting the fixed candidate stream."""
    rows = [line.split() for line in output.splitlines() if line.strip()]
    if not rows:
        raise ValueError("no output yet. Implement replay() in my_runtime/main.cpp and call emit().")
    for i, record in enumerate(trace):
        turn = record["turn"]
        if i >= len(rows):
            raise ValueError(f"missing turn {turn}. Check your stop condition.")
        if len(rows[i]) != len(REPLAY_FIELDS):
            raise ValueError(f"turn {turn}: expected {' '.join(REPLAY_FIELDS)}. Use emit().")
        fixed = (47 + 17 * (turn - 1)) % 64 if record["token"] is not None else -1
        expected = (turn, record["new"], record["kv"], record["generated"], fixed, int(record["finished"]))
        for key, got, value in zip(REPLAY_FIELDS, rows[i], expected, strict=True):
            if got != str(value):
                raise ValueError(f"turn {turn}, {key}: got {got[:32]!r}, expected {value}")
    if len(rows) > len(trace):
        raise ValueError(f"extra output after turn {len(trace)}. Check the final token.")


def grade_replay(exe: Path, env: dict[str, str]) -> int:
    from infra_lab.journey import journey

    for prompt, outputs, chunk in REPLAY_CASES:
        case = f"prompt={prompt}, outputs={outputs}, chunk={chunk}"
        try:
            run = subprocess.run(
                [str(exe), str(prompt), str(outputs), str(chunk)],
                cwd=exe.parent, env=env, stdout=subprocess.PIPE, timeout=3, check=True,
            )
            check_replay_output(
                run.stdout.decode("utf-8", errors="replace"), journey(prompt, outputs, chunk)["trace"]
            )
        except (ValueError, subprocess.SubprocessError) as exc:
            print(f"RETRY {case} | {exc}", file=sys.stderr)
            return 1
    print(f"PASS {len(REPLAY_CASES)} replay cases | all six fields match on every turn")
    return 0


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
    if target == "replay" and reference:
        raise ValueError("use python -m infra_lab journey to see the reference trace")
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
        if target == "replay":
            files.extend(
                p.name for p in (ROOT / base).iterdir() if p.is_file() and p.suffix in (".h", ".hpp")
            )
        elif not locality:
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
        if os.name == "nt":
            # Activated Conda shells may expose an older libwinpthread-1.dll.
            # Prefer the selected compiler's runtime only inside these children.
            env["PATH"] = str(cxx.parent) + os.pathsep + env.get("PATH", "")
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
        if target == "replay":
            return grade_replay(exe, env)
        if target == "rowmax":
            # Never overwrite a device result: create independent cases under tmp.
            from infra_lab.device import fixture, verify

            for rows, width, cores in [(1, 1, 8), (17, 127, 8), (17, 1024, 8), (17, 1025, 8)]:
                case = out / f"cpu-{width}"
                fixture(case, rows=rows, width=width, cores=cores)
                subprocess.run(
                    [str(exe), str(rows), str(width), str(cores)],
                    cwd=case, env=env, timeout=30, check=True,
                )
                result = verify(case, "rowmax")
                print("CPU rowmax PASS", result["shape"], "max_abs", result["max_abs"])
            return 0
        return subprocess.run([str(exe), *args], cwd=out, env=env, timeout=45).returncode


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
