"""Compare policies using exactly five pinned, audited Nano-vLLM source files.

The user explicitly supplies the local checkout. Stage the verified bytes only.
No repo-level __init__, installer, model code or unlisted file is imported.
"""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import tempfile

from .engine import Config, Engine
from .model import Decoder
from .oss import catalog, checked_bytes


MODULES = (
    "nanovllm/config.py",
    "nanovllm/sampling_params.py",
    "nanovllm/engine/sequence.py",
    "nanovllm/engine/block_manager.py",
    "nanovllm/engine/scheduler.py",
)


def _stage(root: Path, dest: Path, project):
    # Pin all inputs before creating any executable files.
    sources = {name: checked_bytes(project, name, root) for name in MODULES}
    for folder in ("nanovllm", "nanovllm/engine"):
        package = dest / folder
        package.mkdir()
        (package / "__init__.py").touch()
    for name, raw in sources.items():
        (dest / name).write_bytes(raw)


def local_trace(length: int) -> dict:
    engine = Engine(Decoder(), Config(pages=8, block=256, slots=2, budget=6, chunk=6))
    requests = [engine.submit("A", [2, 3], 4)]
    turns = {"A": [], "B": []}
    used = []
    try:
        while engine.live:
            if engine.turn == 1:
                requests.append(engine.submit("B", list(range(length)), 2))
            step = engine.step()
            used.append(step.used)
            for name, _ in step.events:
                turns[name].append(step.number)
        for r in requests:
            if r.status != "ok" or r.tokens != engine.model.greedy(r.prompt, r.count):
                raise AssertionError("local decoding mismatch")
    finally:
        engine.close()
    return {"output_turns": turns, "work_per_turn": used, "free_after": engine.pool.available}


def nano_demo(root: Path) -> dict:
    p = catalog()["projects"]["nano"]
    with tempfile.TemporaryDirectory(prefix="nano-cpu-") as tmp:
        dest = Path(tmp)
        _stage(root, dest, p)
        runner = Path(__file__).with_name("_nano_runner.py").resolve()
        try:
            run = subprocess.run(
                [sys.executable, "-I", "-B", "-X", "utf8", str(runner), str(dest)],
                cwd=dest,
                capture_output=True,
                encoding="utf-8",
                timeout=75,
            )
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError("Nano-vLLM CPU probe timed out") from exc
        if run.returncode:
            detail = (run.stderr or "upstream policy probe failed").strip().splitlines()[-1]
            raise RuntimeError(f"check requirements-interop.txt and pinned files · {detail}")
        body = json.loads(run.stdout)
    if body["reused"] != [0, 256, 512, 0]:
        raise AssertionError("unexpected completed-request block reuse")
    cases = []
    for row in body["traces"]:
        length = row["length"]
        upstream = row["trace"]
        local = local_trace(length)
        for trace in (upstream, local):
            used = trace["work_per_turn"]
            if (
                trace["free_after"] != 8
                or sum(used) != 2 + 3 + length + 1
                or min(used) < 1
                or max(used) > 6
                or [len(trace["output_turns"][name]) for name in ("A", "B")] != [4, 2]
            ):
                raise AssertionError("unexpected work, completion count or unreleased blocks")
        cases.append({"prompt_B": length, "nano": upstream, "lab": local})
    return {
        "evidence": "Nano-vLLM CPU scheduling and block metadata, synthetic postprocess IDs; lab CPU decoder",
        "revision": p["commit"],
        "versions": body["versions"],
        "arrivals": {"A": 1, "B": 2},
        "budget": 6,
        "block": 256,
        "cases": cases,
        "prefix_lengths": [512, 512, 513, 513],
        "prefix_hits": body["reused"],
        "last_case_changes_first_token": True,
    }
