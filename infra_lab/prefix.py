"""A bounded, single-owner prefix cache for serial CPU prefill experiments.

Hold ordinary PagePool handles for complete prefixes. This favors inspectable
ownership over speed. Keys store whole tuples, not hashes or a compressed radix
tree. The existing Engine keeps its separate, live-request-only policy.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
import numpy as np

from .kv import Cache, blocks_for
from .model import Decoder


@dataclass(frozen=True)
class Key:
    namespace: str
    tokens: tuple[int, ...]


@dataclass(frozen=True)
class Prefill:
    reused: int
    computed: int
    evicted: int
    retained: int
    logits: np.ndarray


class PrefixStore:
    """One immutable model per store. No concurrent calls or writable tail sharing."""

    def __init__(self, model: Decoder, pages: int = 4, block: int = 4):
        self.model = model
        self.pool = model.pool(pages, block)
        self.entries: OrderedDict[Key, Cache] = OrderedDict()
        self.closed = False

    def _make_room(self, needed: int, locked: set[Key]) -> int:
        # A leaf owns its last page exclusively. Removing an internal node
        # would lose a lookup boundary without necessarily freeing a page.
        count = 0
        size = self.pool.size
        while self.pool.available < needed:
            parents = {
                Key(k.namespace, k.tokens[:-size]) for k in self.entries if len(k.tokens) > size
            }
            victim = next((k for k in self.entries if k not in parents and k not in locked), None)
            if victim is None:
                raise RuntimeError("reclamation cannot make progress")
            self.entries.pop(victim).close()
            count += 1
        return count

    def prefill(self, ids, namespace: str = "default") -> Prefill:
        if self.closed:
            raise RuntimeError("store closed")
        if not isinstance(namespace, str) or not namespace:
            raise ValueError("need a non-empty cache namespace")
        self.model.validate(ids)
        prompt = tuple(map(int, ids))
        size = self.pool.size
        required = blocks_for(len(prompt), size)
        if required > self.pool.capacity:
            raise MemoryError("prompt too large for this store")
        # The last position must execute to produce logits. Even on an exact
        # hit, at least one token (possibly the final full block) is recomputed.
        locked = set()
        source = None
        for n in range(size, len(prompt), size):
            key = Key(namespace, prompt[:n])
            if key not in self.entries:
                break
            locked.add(key)
            self.entries.move_to_end(key)
            source = self.entries[key]
        shared = len(locked) * size
        evicted = self._make_room(required - len(locked), locked)
        with self.pool.open(len(prompt), source, shared) as current:
            logits = self.model.forward(prompt[shared:], current)
            for n in range(shared + size, len(prompt) + 1, size):
                key = Key(namespace, prompt[:n])
                if key not in self.entries:
                    self.entries[key] = self.pool.open(n, current, n)
                self.entries.move_to_end(key)
        self.audit()
        return Prefill(shared, len(prompt) - shared, evicted, self.pool.used, logits)

    def audit(self):
        self.pool.audit(drained=self.closed)
        if self.pool.used != len(self.entries) or self.pool.reserved:
            raise RuntimeError("orphaned or duplicate page")
        for key, handle in self.entries.items():
            if handle.length != len(key.tokens) or handle.length % self.pool.size:
                raise RuntimeError("invalid prefix length")
            if handle.length > self.pool.size:
                parent = Key(key.namespace, key.tokens[: -self.pool.size])
                if parent not in self.entries or self.entries[parent].table != handle.table[:-1]:
                    raise RuntimeError("missing or inconsistent parent")

    def close(self):
        for cache in self.entries.values():
            cache.close()
        self.entries.clear()
        self.closed = True
        self.audit()


def prefix_demo(pages: int = 4, block: int = 4) -> dict:
    """Compare each surviving suffix against all dense logits at the same positions."""
    model = Decoder()
    store = PrefixStore(model, pages, block)
    stem = list(range(8))
    jobs = [
        ("warm", "A", stem),
        ("exact", "A", stem),
        ("longer", "A", [*stem, 8]),
        ("fork", "A", [*stem[:4], 40, 41, 42, 43, 44]),
        ("isolated", "B", [*stem, 8]),
        ("return", "A", [*stem, 8]),
        ("tail_only", "A", [0, 1, 2]),
    ]
    rows = []
    try:
        for label, ns, ids in jobs:
            result = store.prefill(ids, ns)
            ref = model.forward(ids)[result.reused :]
            if not np.allclose(ref, result.logits, atol=1e-5, rtol=1e-5):
                raise AssertionError(f"stale or misplaced KV on {label}")
            rows.append(
                {
                    "case": label,
                    "namespace": ns,
                    "tokens": len(ids),
                    "reused": result.reused,
                    "computed": result.computed,
                    "evicted": result.evicted,
                    "retained": result.retained,
                    "max_abs": float(np.abs(ref - result.logits).max()),
                }
            )
    finally:
        store.close()
    return {
        "evidence": "serial prefill with real CPU KV, no latency estimate",
        "pages": pages,
        "block": block,
        "cases": rows,
        "cold_tokens": sum(row["tokens"] for row in rows),
        "computed_tokens": sum(row["computed"] for row in rows),
        "reused_tokens": sum(row["reused"] for row in rows),
        "peak_pages": store.pool.peak_pages,
        "pages_after_close": store.pool.used,
    }


def capacity_sweep() -> list[dict]:
    """Paired runs, changing only the number of physical KV pages."""
    return [prefix_demo(pages=n, block=4) for n in range(3, 9)]
