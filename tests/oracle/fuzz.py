"""Seeded fuzz generator: random interval sets in the SEGMENTS schema + the oracle's answer.

Generated structures deliberately include: identical intervals across 2-4 speakers (the CONVURL
convention), partial overlaps (absent in CONVURL but must still be handled), containment,
same-speaker self-overlap, exactly touching edges (same and different speakers), segments that
cross / lie outside the UEM window, and structurally invalid rows (which must be ignored).
"""
from __future__ import annotations

import random
from dataclasses import dataclass

import pandas as pd

import bitmap_oracle as O

SEGMENT_COLUMNS = (
    "segment_id", "recording_id", "speaker_local_id",
    "start_cs", "start_sec", "end_cs", "end_sec", "duration_cs", "duration_sec",
    "split", "rttm_line", "inside_uem", "source_annotation", "structurally_valid",
    "exact_dup_group_id", "exact_dup_group_size",
)


@dataclass
class FuzzCase:
    seed: int
    segments: pd.DataFrame
    durations_cs: dict  # recording_id -> float duration in cs
    uem: dict           # recording_id -> (start_cs, end_cs)
    expected_full: dict  # recording_id -> RecResult
    expected_uem: dict   # recording_id -> RecResult


def _gen_recording(rng: random.Random, n_spk: int, horizon: int) -> list[tuple[str, int, int, bool]]:
    spk = [f"speaker_{i}" for i in range(1, n_spk + 1)]
    out: list[tuple[str, int, int, bool]] = []
    t = rng.randint(0, 50)
    n = rng.randint(0, 40)
    for _ in range(n):
        kind = rng.random()
        dur = rng.choice([1, 2, 3, 25, 50, 100, 200, 500]) if rng.random() < 0.3 else rng.randint(1, 400)
        s = max(0, min(t, horizon - 1))
        e = min(s + dur, horizon)
        if e <= s:
            continue
        a = rng.choice(spk)
        out.append((a, s, e, True))
        if kind < 0.25 and n_spk >= 2:  # identical interval for 1-3 other speakers
            for b in rng.sample([x for x in spk if x != a], k=min(n_spk - 1, rng.choice([1, 1, 2, 3]))):
                out.append((b, s, e, True))
        elif kind < 0.40:  # partial overlap / containment with another (or the same) speaker
            b = rng.choice(spk)
            s2 = rng.randint(s, e - 1)
            e2 = min(horizon, s2 + rng.randint(1, 300))
            out.append((b, s2, e2, True))
        elif kind < 0.47:  # explicit same-speaker self-overlap
            s2 = rng.randint(s, e - 1)
            out.append((a, s2, min(horizon, e + rng.randint(0, 50)), True))
        elif kind < 0.55:  # exact duplicate row (same speaker, same interval)
            out.append((a, s, e, True))
        if rng.random() < 0.05:  # structurally invalid row: must be ignored by everybody
            bad_s = rng.randint(0, horizon)
            out.append((rng.choice(spk), bad_s, bad_s, False))
        # next start: touch, overlap or gap
        r = rng.random()
        if r < 0.3:
            t = e
        elif r < 0.5:
            t = rng.randint(s, e)
        else:
            t = e + rng.randint(1, 300)
    return out


def generate(seed: int, n_recordings: int | None = None) -> FuzzCase:
    rng = random.Random(seed)
    n_rec = n_recordings or rng.randint(1, 3)
    rows = []
    durations, uem, exp_full, exp_uem = {}, {}, {}, {}
    for r in range(n_rec):
        rid = f"fuzz({seed}_{r + 1})"
        safe = f"fuzz-{seed}_{r + 1}"
        horizon = rng.randint(100, 3000)
        segs = _gen_recording(rng, rng.randint(1, 5), horizon)
        if rng.random() < 0.8:
            us = rng.choice([0, 0, 0, rng.randint(0, horizon // 3)])
            ue = rng.randint(us + 1, horizon + 50)
            uem[rid] = (us, ue)
        durations[rid] = float(horizon) + rng.choice([0.0, 0.25, 0.5, 0.875])
        groups: dict[tuple[int, int], set] = {}
        for sp, s, e, ok in segs:
            if ok:
                groups.setdefault((s, e), set()).add(sp)
        for line, (sp, s, e, ok) in enumerate(segs, start=1):
            gsize = len(groups.get((s, e), ())) if ok else 1
            gsize = gsize if gsize >= 2 else 1
            u = uem.get(rid)
            rows.append({
                "segment_id": f"{safe}__{line:05d}", "recording_id": rid, "speaker_local_id": sp,
                "start_cs": s, "start_sec": s / 100, "end_cs": e, "end_sec": e / 100,
                "duration_cs": e - s, "duration_sec": (e - s) / 100,
                "split": "train", "rttm_line": line,
                "inside_uem": bool(u and u[0] <= s and e <= u[1]),
                "source_annotation": "fuzz.rttm", "structurally_valid": ok,
                "exact_dup_group_id": f"{safe}__g{s}_{e}" if gsize >= 2 else None,
                "exact_dup_group_size": gsize,
            })
        valid = [(sp, s, e) for sp, s, e, ok in segs if ok]
        exp_full[rid] = O.analyse(valid)
        if rid in uem:
            exp_uem[rid] = O.analyse(valid, clip=uem[rid])
    df = pd.DataFrame(rows, columns=list(SEGMENT_COLUMNS))
    if len(df):
        for c in ("start_cs", "end_cs", "duration_cs", "rttm_line", "exact_dup_group_size"):
            df[c] = df[c].astype("int64")
        df["structurally_valid"] = df["structurally_valid"].astype(bool)
        df["inside_uem"] = df["inside_uem"].astype(bool)
        df["exact_dup_group_id"] = df["exact_dup_group_id"].astype(object).where(
            df["exact_dup_group_id"].notna(), None)
    return FuzzCase(seed, df, durations, uem, exp_full, exp_uem)


def cases(n: int, base_seed: int = 20261005):
    for k in range(n):
        yield generate(base_seed + k)
