"""Re-run lessons in independent kernels. Default is read-only. Run as python -m month02.verify."""
from __future__ import annotations

import argparse
import asyncio
import json
import os
from pathlib import Path
import sys
import tempfile

from .core import WEEKS

BASE = Path(__file__).resolve().parent


def execute(week: str, *, write=False):
    import nbformat
    from nbclient import NotebookClient

    path = BASE / week / "lesson.ipynb"
    nb = nbformat.read(path, as_version=4)
    nbformat.validate(nb)
    meta = dict(nb.metadata)
    for cell in nb.cells:
        if cell.cell_type == "code":
            cell.execution_count = None
            cell.outputs = []
    client = NotebookClient(
        nb, kernel_name="month02-check", timeout=180, startup_timeout=120,
        allow_errors=False, record_timing=False, store_widget_state=False,
        resources={"metadata": {"path": str(path.parent)}},
    )
    client.execute()
    nb.metadata = meta
    code = [c for c in nb.cells if c.cell_type == "code"]
    images = 0
    for i, cell in enumerate(code, start=1):
        if cell.execution_count != i:
            raise RuntimeError(f"{week}: unexpected execution order")
        for output in cell.outputs:
            if output.output_type == "error" or output.get("name") == "stderr":
                raise RuntimeError(f"{week}: inspect cell {i}: {str(output)[:600]}")
            if "image/png" in output.get("data", {}):
                images += 1
    nbformat.validate(nb)
    if not code or not images:
        raise RuntimeError(f"{week}: expected runnable demonstrations and figures")
    if write:
        path.write_text(nbformat.writes(nb, version=4) + "\n", encoding="utf-8", newline="\n")
    print(f"{week}  PASS  |  {len(nb.cells)} cells, {len(code)} code, {images} figures", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("week", nargs="?", choices=(*WEEKS, "all"), default="all")
    p.add_argument("--write", action="store_true", help="replace saved lecture outputs after execution")
    args = p.parse_args()
    if not __debug__:
        raise RuntimeError("run without -O so that lesson assertions are active")
    if sys.platform == "win32" and sys.version_info < (3, 14):
        # On Windows the notebook client's ZeroMQ sockets need add_reader.
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    with tempfile.TemporaryDirectory(prefix="m02-kernel-") as tmp:
        spec = Path(tmp, "kernels", "month02-check")
        spec.mkdir(parents=True)
        (spec / "kernel.json").write_text(json.dumps({
            "argv": [sys.executable, "-m", "ipykernel_launcher", "-f", "{connection_file}"],
            "display_name": "Month 02 check", "language": "python"
        }), encoding="utf-8")
        os.environ["JUPYTER_PATH"] = tmp
        os.environ["JUPYTER_RUNTIME_DIR"] = str(Path(tmp, "runtime"))
        os.environ["MPLCONFIGDIR"] = str(Path(tmp, "mpl"))
        os.environ["IPYTHONDIR"] = str(Path(tmp, "ipython"))
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["OMP_NUM_THREADS"] = "1"
        os.environ["PYTHONUTF8"] = "1"
        for week in WEEKS if args.week == "all" else (args.week,):
            execute(week, write=args.write)


if __name__ == "__main__":
    main()
