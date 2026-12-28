"""Optional device bridge. Never download dependencies, run a silent fallback or guess a dtype."""

from __future__ import annotations

import json
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import numpy as np

from .kv import positive
from .operators import check_output, make_input, softmax64, split_rows


def fixture(root: Path, *, rows: int = 17, width: int = 1025, cores: int = 8) -> dict:
    """Write a fresh synthetic input. Device code must write a separate result file."""
    positive(rows, width, cores)
    root = Path(root)
    root.mkdir(exist_ok=False, parents=True)
    x = make_input(rows, width)
    (root / "input.bin").write_bytes(x.astype("<f4").tobytes(order="C"))
    spec = {
        "dtype": "little-endian float32",
        "shape": [rows, width],
        "order": "C",
        "seed": 2026,
        "input": "input.bin",
        "rowmax": "rowmax.bin",
        "softmax": "softmax.bin",
        "ranges": split_rows(rows, cores),
    }
    (root / "case.json").write_text(json.dumps(spec, indent=2) + "\n", encoding="utf-8")
    return spec


def _read(path: Path, shape: tuple[int, ...]):
    expected = int(np.prod(shape)) * 4
    if path.stat().st_size != expected:
        raise ValueError(f"{path.name}: expected {expected} bytes")
    return np.frombuffer(path.read_bytes(), dtype="<f4").reshape(shape)


def verify(root: Path, op: str):
    root = Path(root)
    spec = json.loads((root / "case.json").read_text(encoding="utf-8"))
    rows, width = spec["shape"]
    positive(rows, width)
    x = _read(root / "input.bin", (rows, width))
    if not np.array_equal(x, make_input(rows, width)):
        raise ValueError("input differs from the seeded fixture")
    if op == "rowmax":
        want = x.max(axis=1)
    elif op == "softmax":
        want = softmax64(x)
    else:
        raise ValueError("expected rowmax or softmax")
    y = _read(root / (op + ".bin"), want.shape)
    err = check_output(
        y, want, atol=0 if op == "rowmax" else 2e-6, rtol=0 if op == "rowmax" else 2e-5
    )
    if op == "softmax":
        np.testing.assert_allclose(y.sum(axis=1), 1.0, atol=5e-6, rtol=0.0)
        if np.any(y < 0):
            raise AssertionError("negative probability")
    return {
        "op": op,
        "shape": [rows, width],
        "max_abs": err,
        "verified": True,
        "provenance": "external file, device not authenticated",
    }


def torch_probe(device: str, repeats: int = 12) -> dict:
    """Time an existing framework op on a permitted device; no custom kernel claim."""
    if device not in ("npu", "cuda"):
        raise ValueError("select npu or cuda")
    positive(repeats)
    try:
        import torch

        if device == "npu":
            import torch_npu
    except ImportError as exc:
        raise RuntimeError(
            f"{device} requires a separately configured PyTorch environment"
        ) from exc
    backend = getattr(torch, device, None)
    if backend is None or not backend.is_available():
        raise RuntimeError(f"{device} unavailable, no CPU fallback")
    results = []
    with torch.inference_mode():
        for width in (127, 1024, 1025):
            x = make_input(64, width)
            t = torch.from_numpy(x).to(device)
            ref = softmax64(x)
            for _ in range(5):
                y = torch.softmax(t, dim=-1)
            backend.synchronize()
            if y.device.type != device:
                raise RuntimeError("unexpected execution device")
            err = check_output(y.cpu().numpy(), ref)
            samples = []
            for _ in range(repeats):
                backend.synchronize()
                start = perf_counter_ns()
                for _ in range(20):
                    y = torch.softmax(t, dim=-1)
                backend.synchronize()
                samples.append((perf_counter_ns() - start) / 20000)
            check_output(y.cpu().numpy(), ref)
            results.append(
                {
                    "shape": list(x.shape),
                    "max_abs": err,
                    "host_synced_us": samples,
                    "median_us": median(samples),
                }
            )
    return {
        "backend": device,
        "torch": str(torch.__version__),
        "runtime": str(torch_npu.__version__) if device == "npu" else str(torch.version.cuda),
        "device_name": str(backend.get_device_name(backend.current_device())),
        "dtype": "float32",
        "warmup": 5,
        "calls_per_sample": 20,
        "rows": results,
    }
