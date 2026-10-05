"""Seeded, cell-balanced selection from candidate pools.

* A *stratum* owns one RNG: ``default_rng(stable_seed(seed, queue, stratum))``.
* Inside a stratum candidates are grouped in *cells* (e.g. domain x overlap-ratio tertile). Cells are
  visited round-robin (cell order shuffled once by the stratum RNG) so selections spread evenly;
  inside a cell candidates are taken in a seeded random permutation of their canonical order.
* A candidate whose target collides with an already-taken target in the same recording is skipped and
  the next candidate of the same cell is drawn ("resample from the same stratum").
* ``inclusion_prob`` = selected / pool size of the item's cell (pool size before collisions).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from ..common.ids import natural_key, stable_seed
from .intervals import Occupancy


@dataclass(frozen=True)
class Cand:
    recording_id: str
    region_start: int             # target is cut from [region_start, region_end)
    region_end: int
    cell: str
    source_ref: str | None
    reason: str
    max_len: int                  # max target length in cs
    anchor: str = "random"        # random | start | end : where a too-long region is cut
    point: int | None = None      # speech instant / speaker-change point that the final target must contain

    def sort_key(self) -> tuple:
        return (natural_key(self.recording_id), self.region_start, self.region_end,
                self.source_ref or "", self.reason, self.cell)


@dataclass
class Picked:
    cand: Cand
    stratum: str
    target_start: int
    target_end: int
    is_control: bool
    inclusion_prob: float = float("nan")
    reason: str = ""
    resize: str | None = None     # None | window | speech_point | change : final length drawn after selection


def cut_target(c: Cand, seed: int, queue: str, stratum: str, duration_cs: int) -> tuple[int, int] | None:
    """Target interval for a candidate, clamped to [0, duration]. Long regions get a window whose
    offset is seeded by the candidate itself, so it does not depend on selection order."""
    s, e = max(0, c.region_start), min(duration_cs, c.region_end)
    if e <= s:
        return None
    if e - s > c.max_len:
        if c.anchor == "start":
            e = s + c.max_len
        elif c.anchor == "end":
            s = e - c.max_len
        else:
            rng = np.random.default_rng(stable_seed(seed, queue, stratum, c.recording_id,
                                                    c.region_start, c.region_end, c.source_ref, "window"))
            off = int(rng.integers(0, e - s - c.max_len + 1))
            s, e = s + off, s + off + c.max_len
    return s, e


@dataclass
class CellPool:
    """Shuffled candidate lists per cell plus selection bookkeeping for one stratum."""

    queue: str
    stratum: str
    cands: list[Cand]
    rng: np.random.Generator
    pool_size: dict[str, int] = field(default_factory=dict)
    selected: dict[str, int] = field(default_factory=dict)
    collisions: int = 0

    def __post_init__(self) -> None:
        by_cell: dict[str, list[Cand]] = {}
        for c in sorted(self.cands, key=Cand.sort_key):
            by_cell.setdefault(c.cell, []).append(c)
        cells = sorted(by_cell)
        self.cell_order = [cells[i] for i in self.rng.permutation(len(cells))] if cells else []
        self.lists = {k: [v[i] for i in self.rng.permutation(len(v))] for k, v in by_cell.items()}
        self.ptr = {k: 0 for k in by_cell}
        self.pool_size = {k: len(v) for k, v in by_cell.items()}
        self.selected = {k: 0 for k in by_cell}

    @property
    def total(self) -> int:
        return sum(self.pool_size.values())

    def remaining(self) -> int:
        return sum(len(self.lists[k]) - self.ptr[k] for k in self.lists)

    def draw(self, n: int, *, seed: int, durations: dict[str, int], occ: Occupancy | None,
             is_control: bool, extra_ok: Callable[[Cand, int, int], bool] | None = None,
             label: str | None = None, reason_suffix: str = "") -> list[Picked]:
        """Draw up to ``n`` items round-robin over cells. ``occ`` is updated with each pick."""
        out: list[Picked] = []
        local = Occupancy()  # also de-duplicates within this draw when occ is None
        active = list(self.cell_order)
        while len(out) < n and active:
            still = []
            for cell in active:
                if len(out) >= n:
                    break
                lst = self.lists[cell]
                while self.ptr[cell] < len(lst):
                    c = lst[self.ptr[cell]]
                    self.ptr[cell] += 1
                    tgt = cut_target(c, seed, self.queue, self.stratum, durations[c.recording_id])
                    if tgt is None:
                        continue
                    s, e = tgt
                    if extra_ok is not None and not extra_ok(c, s, e):
                        continue
                    if (occ is not None and occ.collides(c.recording_id, s, e)) or \
                            local.collides(c.recording_id, s, e):
                        self.collisions += 1
                        continue
                    local.add(c.recording_id, s, e)
                    if occ is not None:
                        occ.add(c.recording_id, s, e)
                    self.selected[cell] += 1
                    out.append(Picked(c, label or self.stratum, s, e, is_control,
                                      reason=c.reason + reason_suffix))
                    break
                if self.ptr[cell] < len(lst):
                    still.append(cell)
            active = still
        return out

    def assign_probs(self, picked: list[Picked]) -> None:
        for p in picked:
            size = self.pool_size.get(p.cand.cell, 0)
            p.inclusion_prob = self.selected[p.cand.cell] / size if size else 1.0


def make_pool(seed: int, queue: str, stratum: str, cands: list[Cand]) -> CellPool:
    return CellPool(queue, stratum, cands, np.random.default_rng(stable_seed(seed, queue, stratum)))
