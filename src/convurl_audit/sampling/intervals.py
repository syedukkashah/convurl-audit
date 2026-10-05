"""Integer-centisecond interval helpers used by the sampler."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


def merge(intervals) -> list[tuple[int, int]]:
    """Union of half-open [s, e) intervals; touching intervals are merged."""
    out: list[list[int]] = []
    for s, e in sorted((int(s), int(e)) for s, e in intervals if e > s):
        if out and s <= out[-1][1]:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return [(s, e) for s, e in out]


def gaps(union: list[tuple[int, int]], lo: int, hi: int) -> list[tuple[int, int]]:
    """Complement of ``union`` inside [lo, hi)."""
    out, cur = [], lo
    for s, e in union:
        if e <= lo or s >= hi:
            continue
        if s > cur:
            out.append((cur, min(s, hi)))
        cur = max(cur, e)
    if cur < hi:
        out.append((cur, hi))
    return [(s, e) for s, e in out if e > s]


@dataclass
class Coverage:
    """Fast 'how much of [a, b) is covered by a union' queries (vectorised over a)."""

    union: list[tuple[int, int]]
    starts: np.ndarray = field(init=False)
    ends: np.ndarray = field(init=False)
    cum: np.ndarray = field(init=False)

    def __post_init__(self) -> None:
        self.starts = np.array([s for s, _ in self.union], dtype=np.int64)
        self.ends = np.array([e for _, e in self.union], dtype=np.int64)
        lens = self.ends - self.starts
        self.cum = np.concatenate([[0], np.cumsum(lens)]).astype(np.int64)

    def upto(self, t) -> np.ndarray:
        """Covered length in [-inf, t)."""
        t = np.asarray(t, dtype=np.int64)
        if not len(self.starts):
            return np.zeros_like(t)
        k = np.searchsorted(self.starts, t, side="right") - 1
        kc = np.clip(k, 0, None)
        partial = np.clip(t - self.starts[kc], 0, self.ends[kc] - self.starts[kc])
        return np.where(k < 0, 0, self.cum[kc] + partial)

    def covered(self, a, b) -> np.ndarray:
        return self.upto(b) - self.upto(a)


def intersects(a0: int, a1: int, b0: int, b1: int) -> bool:
    """Positive-length intersection of [a0, a1) and [b0, b1)."""
    return a0 < b1 and b0 < a1


class Occupancy:
    """Targets already taken per recording (for cross-queue de-duplication)."""

    def __init__(self) -> None:
        self._by_rec: dict[str, list[tuple[int, int]]] = {}

    def collides(self, rid: str, s: int, e: int) -> bool:
        return any(intersects(s, e, a, b) for a, b in self._by_rec.get(rid, ()))

    def add(self, rid: str, s: int, e: int) -> None:
        self._by_rec.setdefault(rid, []).append((s, e))
