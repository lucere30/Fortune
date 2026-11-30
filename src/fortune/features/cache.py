"""Per-process memoisation of expensive feature computations.

During an optimisation sweep the same indicator (e.g. a 50-bar SMA of close) is requested by many
trials. Workers keep the market data alive for their whole life, so keying on array identity is
safe; the cached entry also holds a reference to the input arrays, so their ``id`` cannot be
recycled while the entry lives.
"""
from __future__ import annotations

import functools
import threading
from collections import OrderedDict
from typing import Any, Callable

import numpy as np


class FeatureCache:
    def __init__(self, max_bytes: int = 2 * 1024**3) -> None:
        self.max_bytes = max_bytes
        self._store: OrderedDict[tuple, tuple[Any, tuple, int]] = OrderedDict()
        self._bytes = 0
        self._lock = threading.Lock()
        self.hits = 0
        self.misses = 0
        self.enabled = True

    @staticmethod
    def _key_part(a: Any):
        if isinstance(a, np.ndarray):
            return ("nd", id(a), a.shape, a.dtype.str, a.__array_interface__["data"][0])
        if hasattr(a, "fields") and hasattr(a, "index"):  # Panel
            return ("panel", id(a))
        if isinstance(a, (list, tuple)):
            return tuple(FeatureCache._key_part(x) for x in a)
        if isinstance(a, dict):
            return tuple(sorted((k, FeatureCache._key_part(v)) for k, v in a.items()))
        return a

    @staticmethod
    def _nbytes(v: Any) -> int:
        if isinstance(v, np.ndarray):
            return v.nbytes
        if isinstance(v, (tuple, list)):
            return sum(FeatureCache._nbytes(x) for x in v)
        return 64

    def get_or_compute(self, name: str, fn: Callable, args: tuple, kwargs: dict):
        if not self.enabled:
            return fn(*args, **kwargs)
        key = (name, self._key_part(args), self._key_part(kwargs))
        with self._lock:
            if key in self._store:
                self._store.move_to_end(key)
                self.hits += 1
                return self._store[key][0]
        val = fn(*args, **kwargs)
        size = self._nbytes(val)
        with self._lock:
            self.misses += 1
            if size <= self.max_bytes:
                self._store[key] = (val, (args, kwargs), size)
                self._bytes += size
                while self._bytes > self.max_bytes and self._store:
                    _, (_, _, sz) = self._store.popitem(last=False)
                    self._bytes -= sz
        return val

    def clear(self) -> None:
        with self._lock:
            self._store.clear()
            self._bytes = 0


CACHE = FeatureCache()


def cached(fn: Callable) -> Callable:
    name = f"{fn.__module__}.{fn.__qualname__}"

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        return CACHE.get_or_compute(name, fn, args, kwargs)

    wrapper.uncached = fn  # type: ignore[attr-defined]
    return wrapper
