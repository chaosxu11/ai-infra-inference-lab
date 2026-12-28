"""看过验收输入、独立实现并复测后，再打开。"""

from collections import OrderedDict
import heapq

import numpy as np

from infra_lab.metrics import summary
from infra_lab.operators import softmax64, split_rows, tiled_softmax, topk
from infra_lab.parallel import route
from infra_lab.wire import Frames


def gradient(x, w, target):
    return x.T @ (x @ w - target)


def attention(q, k, v):
    # One prefix at a time, used as a simple oracle against a vectorized solution.
    out = []
    for i in range(len(q)):
        scores = (q[i : i + 1] @ k[: i + 1].T) / np.sqrt(q.shape[1])
        out.append((softmax64(scores) @ v[: i + 1])[0])
    return np.array(out)


def step_gqa(q, keys, values):
    group = q.shape[0] // keys.shape[1]
    out = []
    for h, head in enumerate(q):
        j = h // group
        scores = head[None, :] @ keys[:, j].T / np.sqrt(len(head))
        out.append((softmax64(scores) @ values[:, j])[0])
    return np.array(out)


def admit(needed, available, slots):
    n = 0
    for x in needed:
        if x > available or n == slots:
            break
        available -= x
        n += 1
    return n


def plan(remaining_prompt, budget, chunk):
    amounts = [0] * len(remaining_prompt)
    for i in sorted(range(len(amounts)), key=lambda j: remaining_prompt[j] > 0):
        n = remaining_prompt[i]
        amounts[i] = min(budget, min(n, chunk) if n else 1)
        budget -= amounts[i]
    return amounts


def union_time(spans):
    total, end = 0, None
    for lo, hi in sorted(spans):
        total += hi - lo if end is None else max(0, hi - max(end, lo))
        end = hi if end is None else max(end, hi)
    return total


def tiled(x, tile):
    return tiled_softmax(x, tile)


def ranges(rows, cores):
    return split_rows(rows, cores)


def tp(x, w):
    columns = np.array_split(w, 2, axis=1)
    col = np.concatenate([x @ part for part in columns], axis=1)
    left = np.array_split(x, 2, axis=1)
    right = np.array_split(w, 2, axis=0)
    row = sum(a @ b for a, b in zip(left, right))
    return col, row


def dispatch(experts, placement):
    r = route(experts, placement)
    return r["per_device"], r["remote_tokens_one_way"]


def decode_frames(chunks):
    parser = Frames()
    events = []
    for chunk in chunks:
        events.extend(parser.feed(chunk))
    parser.eof()
    return events


def score(samples, window_ms, ttft_ms, tpot_ms):
    r = summary(samples, window_ms, ttft_ms, tpot_ms)
    return r["met_slo"], r["goodput_rps"], r["pending"]


def capacity(layers, kv_heads, dim, element_bytes, tokens, block, usable_bytes):
    size = 2 * layers * kv_heads * dim * element_bytes
    alloc = ((tokens + block - 1) // block) * block * size
    return size, alloc, usable_bytes // alloc


def lru_trace(capacity, operations):
    items = OrderedDict()
    answers = []
    for op in operations:
        kind, key = op[:2]
        if kind == "put":
            items[key] = op[2]
            items.move_to_end(key)
            if len(items) > capacity:
                items.popitem(last=False)
        else:
            answers.append(items.get(key))
            if key in items:
                items.move_to_end(key)
    return answers


def deadlines(events):
    heap, active, answers = [], {}, []
    for seq, (now, op, name, deadline) in enumerate(events):
        if op == "add":
            active[name] = seq
            heapq.heappush(heap, (deadline, seq, name))
        elif op == "cancel":
            active.pop(name, None)
        else:
            due = []
            while heap and heap[0][0] <= now:
                _, index, key = heapq.heappop(heap)
                if active.get(key) == index:
                    del active[key]
                    due.append(key)
            answers.append(due)
    return answers
