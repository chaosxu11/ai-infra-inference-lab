"""Physical KV pages. A single scheduler owns all mutations of the pool."""

from __future__ import annotations

from collections.abc import Iterator
import numpy as np


def positive(*values: int) -> None:
    if any(type(n) is not int or n < 1 for n in values):
        raise ValueError("expected positive integers")


def blocks_for(length: int, size: int) -> int:
    positive(size)
    if type(length) is not int or length < 0:
        raise ValueError("invalid length")
    return (length + size - 1) // size


class PagePool:
    """Preallocate storage, reserve growth credits, bind pages on first write.

    Physical layout [page, layer, K/V, position, kv_head, dim]. A full
    read-only page may belong to several requests. Partial pages are private.
    """

    def __init__(self, pages: int, size: int, layers: int, kv_heads: int, dim: int):
        positive(pages, size, layers, kv_heads, dim)
        self.size, self.layers = size, layers
        self.data = np.empty((pages, layers, 2, size, kv_heads, dim), np.float32)
        self.refs = [0] * pages
        self.free = list(reversed(range(pages)))
        self._live: set[Cache] = set()
        self.peak_pages = 0

    @property
    def capacity(self) -> int:
        return len(self.refs)

    @property
    def used(self) -> int:
        return self.capacity - len(self.free)

    @property
    def reserved(self) -> int:
        """Unbound credits, not the number of written pages."""
        return sum(s.limit_pages - len(s.table) for s in self._live)

    @property
    def available(self) -> int:
        return len(self.free) - self.reserved

    def open(self, limit: int, source: Cache | None = None, prefix: int = 0) -> Cache:
        """Fork a computed prefix. Caller must ensure compatible model and input."""
        positive(limit)
        if type(prefix) is not int or not 0 <= prefix <= limit:
            raise ValueError("invalid prefix length")
        if source is not None and source not in self._live:
            raise ValueError("foreign or closed cache")
        if prefix and (source is None or prefix > source.length):
            raise ValueError("prefix has not been computed")
        shared, tail = divmod(prefix, self.size)
        if blocks_for(limit, self.size) - shared > self.available:
            raise MemoryError("insufficient KV growth credits")
        s = Cache(self, limit)
        self._live.add(s)
        try:
            if source is not None:
                for page in source.table[:shared]:
                    s.table.append(page)
                    self.refs[page] += 1
                if tail:
                    dest = s._bind()
                    self.data[dest, :, :, :tail] = self.data[source.table[shared], :, :, :tail]
                s.length = prefix
            return s
        except BaseException:
            s.close()
            raise

    def audit(self, *, drained: bool = False) -> None:
        """Reconstruct reference counts from live block tables, including aliases."""
        expected = [0] * self.capacity
        private = []
        for s in self._live:
            if (
                s.closed
                or s.pool is not self
                or not 0 <= s.length <= s.limit
                or len(s.table) != blocks_for(s.length, self.size)
                or len(set(s.table)) != len(s.table)
            ):
                raise RuntimeError("invalid block table")
            for p in s.table:
                if not 0 <= p < self.capacity:
                    raise RuntimeError("page out of bounds")
                expected[p] += 1
            if s.length % self.size:
                private.append(s.table[-1])
        if any(expected[p] != 1 for p in private):
            raise RuntimeError("writable tail is shared")
        empty = {p for p, count in enumerate(expected) if not count}
        if (
            expected != self.refs
            or empty != set(self.free)
            or len(empty) != len(self.free)
            or self.available < 0
        ):
            raise RuntimeError("KV accounting mismatch")
        if drained and (self._live or self.used):
            raise RuntimeError("live KV handles after shutdown")


class Cache:
    """One request's logical positions. Call pool.open(), then close() or use with."""

    def __init__(self, pool: PagePool, limit: int):
        self.pool, self.limit = pool, limit
        self.limit_pages = blocks_for(limit, pool.size)
        self.table: list[int] = []
        self.length = 0
        self.closed = False

    def __enter__(self):
        self._require_live()
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()

    def _require_live(self) -> None:
        if self.closed or self not in self.pool._live:
            raise RuntimeError("closed or unowned cache")

    def _bind(self) -> int:
        # Grow the per-request table before touching the pool's free list.
        p = self.pool.free[-1]
        self.table.append(p)
        self.pool.free.pop()
        self.pool.refs[p] = 1
        self.pool.peak_pages = max(self.pool.peak_pages, self.pool.used)
        return p

    def tiles(self, layer: int) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        self._require_live()
        if type(layer) is not int or not 0 <= layer < self.pool.layers:
            raise ValueError("invalid layer")
        for index, page in enumerate(self.table):
            end = min(self.pool.size, self.length - index * self.pool.size)
            view = self.pool.data[page, layer, :, :end].view()
            view.flags.writeable = False
            yield view[0], view[1]

    def append(self, kv: np.ndarray) -> None:
        """Commit [layers, 2, n, kv_heads, dim] only after every layer succeeded."""
        self._require_live()
        pool = self.pool
        if (
            kv.ndim != 5
            or kv.shape[:2] != (pool.layers, 2)
            or kv.shape[-2:] != pool.data.shape[-2:]
            or kv.shape[2] == 0
            or kv.dtype != np.float32
            or not np.isfinite(kv).all()
        ):
            raise ValueError("invalid KV shape, dtype or values")
        n = kv.shape[2]
        if self.length + n > self.limit:
            raise ValueError("context limit exceeded")
        offset = 0
        while offset < n:
            slot = self.length % pool.size
            p = self.table[-1] if slot else self._bind()
            if pool.refs[p] != 1:
                raise RuntimeError("attempt to overwrite a shared page")
            amount = min(pool.size - slot, n - offset)
            pool.data[p, :, :, slot : slot + amount] = kv[:, :, offset : offset + amount]
            self.length += amount
            offset += amount

    def close(self) -> None:
        if self.closed:
            return
        self._require_live()
        self.pool._live.remove(self)
        for p in self.table:
            self.pool.refs[p] -= 1
            if self.pool.refs[p] == 0:
                self.pool.free.append(p)
        self.table.clear()
        self.closed = True
