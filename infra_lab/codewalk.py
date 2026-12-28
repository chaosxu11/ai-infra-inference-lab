"""Offline, read-only V1 source map. Parse explicit files, never import the checkout."""

from __future__ import annotations

import ast
from hashlib import sha256
from pathlib import Path

CORE = {
    "vllm/v1/engine/llm_engine.py": ["LLMEngine.add_request"],
    "vllm/v1/engine/core.py": [
        "EngineCore.step",
        "EngineCore.step_with_batch_queue",
        "EngineCore.abort_requests",
    ],
    "vllm/v1/core/sched/scheduler.py": [
        "Scheduler.schedule",
        "Scheduler.update_from_output",
        "Scheduler.finish_requests",
        "Scheduler._free_request",
        "Scheduler._free_blocks",
        "Scheduler._free_request_blocks",
    ],
    "vllm/v1/core/kv_cache_manager.py": [
        "KVCacheManager.get_computed_blocks",
        "KVCacheManager.allocate_slots",
        "KVCacheManager.free",
    ],
    "vllm/v1/core/block_pool.py": ["BlockPool.free_blocks"],
    "vllm/v1/worker/gpu_model_runner.py": ["GPUModelRunner.execute_model"],
    "tests/v1/core/test_scheduler.py": [
        "test_schedule_concurrent_partial_requests",
        "test_abort_request_finished_recving",
    ],
}
ASCEND = {
    "vllm_ascend/worker/v2/model_runner.py": [
        "NPUModelRunner.prepare_inputs",
        "NPUModelRunner._prepare_inputs_impl",
        "NPUModelRunner.execute_model",
    ],
    "vllm_ascend/worker/model_runner_v1.py": [
        "NPUModelRunner._prepare_inputs",
        "NPUModelRunner.execute_model",
    ],
    "vllm_ascend/attention/attention_v1.py": [
        "AscendAttentionBackendImpl.forward",
        "AscendAttentionBackendImpl.forward_impl",
    ],
}


def scan(root: Path, targets=CORE) -> dict:
    root = Path(root).resolve(strict=True)
    if not root.is_dir():
        raise ValueError("expected a checkout root")
    result = []
    missing = []
    for rel, names in targets.items():
        path = (root / rel).resolve()
        if not path.is_relative_to(root) or not path.is_file():
            missing.extend(names)
            continue
        raw = path.read_bytes()
        digest = sha256(raw).hexdigest()
        try:
            tree = ast.parse(raw)
        except SyntaxError:
            missing.extend(names)
            continue
        funcs = (ast.FunctionDef, ast.AsyncFunctionDef)
        methods = {n.name: n for n in tree.body if isinstance(n, funcs)}
        for cls in tree.body:
            if isinstance(cls, ast.ClassDef):
                methods.update(
                    {f"{cls.name}.{m.name}": m for m in cls.body if isinstance(m, funcs)}
                )
        for name in names:
            node = methods.get(name)
            if node is None:
                missing.append(name)
            else:
                result.append(
                    {
                        "file": rel,
                        "symbol": name,
                        "start": node.lineno,
                        "end": node.end_lineno,
                        "file_sha256": digest,
                    }
                )
    if not result:
        raise ValueError("no known symbols, check the root, branch or Python parser version")
    # The Ascend runner changed paths and method names across releases.
    found_names = {row["symbol"] for row in result}
    absent = list(dict.fromkeys(name for name in missing if name not in found_names))
    return {"evidence": "static source map only", "found": result, "missing": absent}
