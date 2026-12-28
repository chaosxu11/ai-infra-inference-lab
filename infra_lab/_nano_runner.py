"""Child process for the pinned Nano-vLLM CPU policy probe. See nano.py."""

import importlib.metadata
import json
import os
import sys
from types import SimpleNamespace


def run():
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    sys.path.insert(0, sys.argv[1])
    from nanovllm.engine.scheduler import Scheduler
    from nanovllm.engine.sequence import Sequence
    from nanovllm.sampling_params import SamplingParams

    def scheduler(budget):
        return Scheduler(
            SimpleNamespace(
                eos=-1,
                max_num_seqs=2,
                max_num_batched_tokens=budget,
                kvcache_block_size=256,
                num_kvcache_blocks=8,
            )
        )

    def request(ids, count):
        return Sequence(ids, SamplingParams(max_tokens=count, ignore_eos=True))

    def step(s):
        selected, prefill = s.schedule()
        cached = [r.num_cached_tokens for r in selected]
        work = sum(r.num_scheduled_tokens for r in selected)
        # No model runner. Supply exactly one synthetic candidate per selected request.
        s.postprocess(selected, [7] * len(selected), prefill)
        return work, cached

    def replay(n):
        s = scheduler(6)
        a, b = request([2, 3], 4), request(list(range(n)), 2)
        s.add(a)
        used = []
        turns = {"A": [], "B": []}
        while not s.is_finished():
            if len(used) == 1:
                s.add(b)
            if len(used) >= 20:
                raise AssertionError("no progress")
            work, _ = step(s)
            used.append(work)
            for name, req in (("A", a), ("B", b)):
                if req.num_completion_tokens > len(turns[name]):
                    turns[name].append(len(used))
        return {
            "output_turns": turns,
            "work_per_turn": used,
            "free_after": len(s.block_manager.free_block_ids),
        }

    s = scheduler(1024)
    prompt = [i % 41 for i in range(512)]
    reused = []
    for ids in (prompt, prompt, prompt + [5], [40] + prompt[1:] + [5]):
        s.add(request(ids, 1))
        _, cached = step(s)
        if not s.is_finished() or len(s.block_manager.free_block_ids) != 8:
            raise AssertionError("incomplete probe or retained live handles")
        reused.extend(cached)
    return {
        "traces": [{"length": n, "trace": replay(n)} for n in (6, 10)],
        "reused": reused,
        "versions": {k: importlib.metadata.version(k) for k in ("xxhash", "transformers")},
    }


if __name__ == "__main__":
    print(json.dumps(run()))
