"""Exact overlap engine (pure functions, no I/O).

All arithmetic is in integer centiseconds (cs); ``*_sec`` columns are ``cs / 100``.

Pipeline per (recording, scope):
  1. keep structurally valid segments with a speaker id; UEM scope clips them to [uem_start, uem_end]
     and drops segments that become empty;
  2. union each speaker's own intervals (self-overlap counted once; touching intervals merge);
  3. sweep-line over boundary events, ENDs before STARTs at equal times (touching != overlap);
  4. activity atoms = maximal intervals with a constant non-empty active-speaker set;
  5. overlap events = maximal gap-free runs of atoms with >= 2 active speakers;
  6. pairwise overlap = every atom with k >= 2 speakers credits its duration to each of C(k, 2) pairs;
  7. per-recording summary.
No time binning is used anywhere: every boundary is an original RTTM boundary (or a UEM edge).
"""
from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass
from itertools import combinations
from statistics import median
from typing import Iterable, Mapping

import pandas as pd

from ..common import schemas as S
from ..common.ids import natural_key, sanitize_id

CS = 100
# half-open [lo, hi) bin edges in cs, interior edges only (0 and inf are implicit)
_BIN_EDGES_CS = tuple(int(round(e * CS)) for e in S.DURATION_BIN_EDGES_SEC[1:-1])
N_BINS = len(S.DURATION_BIN_LABELS)
assert len(_BIN_EDGES_CS) == N_BINS - 1


def bin_index(duration_cs: int) -> int:
    """Index into DURATION_BIN_LABELS using half-open [lo, hi) bins (0.25 s -> '0.25-0.50')."""
    return bisect_right(_BIN_EDGES_CS, duration_cs)


def bin_label(duration_cs: int) -> str:
    return S.DURATION_BIN_LABELS[bin_index(duration_cs)]


# --------------------------------------------------------------------------------------------
# interval primitives
# --------------------------------------------------------------------------------------------


def union_intervals(intervals: Iterable[tuple[int, int]]) -> list[tuple[int, int]]:
    """Merge overlapping or touching [start, end) intervals; empty ones are dropped."""
    out: list[list[int]] = []
    for s, e in sorted(iv for iv in intervals if iv[1] > iv[0]):
        if out and s <= out[-1][1]:
            if e > out[-1][1]:
                out[-1][1] = e
        else:
            out.append([s, e])
    return [(s, e) for s, e in out]


@dataclass(frozen=True)
class Atom:
    start: int
    end: int
    speakers: tuple[str, ...]  # natural-sorted


def activity_atoms(per_speaker: Mapping[str, list[tuple[int, int]]]) -> list[Atom]:
    """Sweep-line over already-unioned per-speaker intervals."""
    events: list[tuple[int, int, str]] = []  # (time, 0=end / 1=start, speaker)
    for spk, ivs in per_speaker.items():
        for s, e in ivs:
            events.append((s, 1, spk))
            events.append((e, 0, spk))
    events.sort(key=lambda x: (x[0], x[1], natural_key(x[2])))
    atoms: list[Atom] = []
    active: dict[str, int] = {}
    prev_t: int | None = None
    i, n = 0, len(events)
    while i < n:
        t = events[i][0]
        if prev_t is not None and active and t > prev_t:
            spk = tuple(sorted(active, key=natural_key))
            if atoms and atoms[-1].end == prev_t and atoms[-1].speakers == spk:
                atoms[-1] = Atom(atoms[-1].start, t, spk)  # defensive; unioned input never needs it
            else:
                atoms.append(Atom(prev_t, t, spk))
        while i < n and events[i][0] == t:
            _, kind, spk = events[i]
            if kind == 1:
                active[spk] = active.get(spk, 0) + 1
            else:
                active[spk] -= 1
                if active[spk] == 0:
                    del active[spk]
            i += 1
        prev_t = t
    return atoms


def overlap_runs(atoms: list[Atom]) -> list[list[int]]:
    """Indices of atoms grouped into maximal gap-free runs with >= 2 speakers each."""
    runs: list[list[int]] = []
    for idx, a in enumerate(atoms):
        if len(a.speakers) < 2:
            continue
        if runs and atoms[runs[-1][-1]].end == a.start and runs[-1][-1] == idx - 1:
            runs[-1].append(idx)
        else:
            runs.append([idx])
    return runs


# --------------------------------------------------------------------------------------------
# frame builders
# --------------------------------------------------------------------------------------------


def _sec(cs: int | float) -> float:
    return cs / CS


def _prepare(segments: pd.DataFrame) -> pd.DataFrame:
    df = segments
    if "structurally_valid" in df.columns:
        df = df[df["structurally_valid"].astype(bool)]
    df = df[df["speaker_local_id"].notna()]
    return pd.DataFrame(
        {
            "recording_id": df["recording_id"].astype(str).to_numpy(),
            "speaker_local_id": df["speaker_local_id"].astype(str).to_numpy(),
            "start_cs": df["start_cs"].astype("int64").to_numpy(),
            "end_cs": df["end_cs"].astype("int64").to_numpy(),
        }
    )


def _per_speaker(rows: pd.DataFrame, clip: tuple[int, int] | None) -> dict[str, list[tuple[int, int]]]:
    raw: dict[str, list[tuple[int, int]]] = {}
    for spk, s, e in zip(rows["speaker_local_id"], rows["start_cs"], rows["end_cs"]):
        s, e = int(s), int(e)
        if clip is not None:
            s, e = max(s, clip[0]), min(e, clip[1])
        if e > s:
            raw.setdefault(spk, []).append((s, e))
    return {spk: union_intervals(ivs) for spk, ivs in raw.items()}


def _analyse(recording_id: str, scope: str, per_speaker, recording_duration_cs: float):
    safe = sanitize_id(recording_id)
    atoms = activity_atoms(per_speaker)
    runs = overlap_runs(atoms)

    atom_event: dict[int, str] = {}
    event_rows, pair_cs, pair_events = [], {}, {}
    event_durs: list[int] = []
    bin_events = [0] * N_BINS
    bin_cs = [0] * N_BINS
    for n, run in enumerate(runs, start=1):
        eid = f"{safe}__{scope}__ov{n:05d}"
        first, last = atoms[run[0]], atoms[run[-1]]
        dur = last.end - first.start
        counts = [len(atoms[i].speakers) for i in run]
        spk_union: set[str] = set()
        pairs_here: set[tuple[str, str]] = set()
        for i in run:
            atom_event[i] = eid
            a = atoms[i]
            spk_union.update(a.speakers)
            for p in combinations(a.speakers, 2):  # already natural-sorted -> a < b
                pair_cs[p] = pair_cs.get(p, 0) + (a.end - a.start)
                pairs_here.add(p)
        for p in pairs_here:
            pair_events[p] = pair_events.get(p, 0) + 1
        b = bin_index(dur)
        bin_events[b] += 1
        bin_cs[b] += dur
        event_durs.append(dur)
        event_rows.append(
            {
                "event_id": eid, "recording_id": recording_id, "scope": scope,
                "start_cs": first.start, "start_sec": _sec(first.start),
                "end_cs": last.end, "end_sec": _sec(last.end),
                "duration_cs": dur, "duration_sec": _sec(dur),
                "active_speaker_count": max(counts), "min_active_speaker_count": min(counts),
                "num_atoms": len(run), "speaker_ids": sorted(spk_union, key=natural_key),
                "duration_bin": S.DURATION_BIN_LABELS[b],
            }
        )

    atom_rows = []
    by_k: dict[int, int] = {}
    union_cs = 0
    for idx, a in enumerate(atoms):
        d = a.end - a.start
        k = len(a.speakers)
        union_cs += d
        by_k[k] = by_k.get(k, 0) + d
        atom_rows.append(
            {
                "recording_id": recording_id, "scope": scope, "atom_index": idx,
                "start_cs": a.start, "start_sec": _sec(a.start),
                "end_cs": a.end, "end_sec": _sec(a.end),
                "duration_cs": d, "duration_sec": _sec(d),
                "active_speaker_count": k, "speaker_ids": list(a.speakers),
                "event_id": atom_event.get(idx),
            }
        )

    pair_rows = [
        {
            "recording_id": recording_id, "scope": scope, "speaker_a": p[0], "speaker_b": p[1],
            "overlap_cs": c, "overlap_sec": _sec(c), "num_events": pair_events[p],
        }
        for p, c in sorted(pair_cs.items(), key=lambda kv: (natural_key(kv[0][0]), natural_key(kv[0][1])))
    ]

    overlap_cs = sum(d for k, d in by_k.items() if k >= 2)
    summary = {
        "recording_id": recording_id, "scope": scope,
        "recording_duration_sec": _sec(recording_duration_cs),
        "speech_union_cs": union_cs, "speech_union_sec": _sec(union_cs),
        "overlap_cs": overlap_cs, "overlap_sec": _sec(overlap_cs),
        "overlap_ratio_speech": overlap_cs / union_cs if union_cs else 0.0,
        "overlap_ratio_recording": overlap_cs / recording_duration_cs if recording_duration_cs else 0.0,
        "num_overlap_events": len(event_durs),
        "mean_event_sec": _sec(sum(event_durs) / len(event_durs)) if event_durs else None,
        "median_event_sec": _sec(median(event_durs)) if event_durs else None,
        "max_event_sec": _sec(max(event_durs)) if event_durs else None,
        "overlap_2spk_sec": _sec(by_k.get(2, 0)),
        "overlap_3spk_sec": _sec(by_k.get(3, 0)),
        "overlap_4plus_sec": _sec(sum(d for k, d in by_k.items() if k >= 4)),
    }
    for i in range(N_BINS):
        summary[f"events_bin_{i}"] = bin_events[i]
    for i in range(N_BINS):
        summary[f"sec_bin_{i}"] = _sec(bin_cs[i])
    return atom_rows, event_rows, pair_rows, summary


def _frame(rows: list[dict], schema: S.TableSchema, extra_cols: dict[str, str] | None = None) -> pd.DataFrame:
    if not rows:
        df = S.empty_frame(schema)
        for name, dtype in (extra_cols or {}).items():
            df[name] = pd.Series(dtype=dtype)
        return df
    df = pd.DataFrame(rows)
    for c in schema.columns:
        if c.dtype == S.I64 and not c.nullable:
            df[c.name] = df[c.name].astype("int64")
        elif c.dtype == S.F64:
            df[c.name] = df[c.name].astype("float64")
        elif c.dtype == S.STR:
            df[c.name] = df[c.name].astype(object).where(df[c.name].notna(), None)
    return df


def summary_bin_columns() -> dict[str, str]:
    cols = {f"events_bin_{i}": "int64" for i in range(N_BINS)}
    cols.update({f"sec_bin_{i}": "float64" for i in range(N_BINS)})
    return cols


def compute_overlap(
    segments: pd.DataFrame,
    recording_duration_cs: Mapping[str, float],
    uem: Mapping[str, tuple[int, int]] | None = None,
    recording_ids: Iterable[str] | None = None,
) -> dict[str, pd.DataFrame]:
    """Compute activity atoms, overlap events, pairwise overlap and per-recording summaries.

    segments: needs recording_id, speaker_local_id, start_cs, end_cs (+ optional structurally_valid).
    recording_duration_cs: audio duration per recording in cs (may be fractional, e.g. frames*100/sr).
        Recordings missing here fall back to the max valid segment end (FULL scope only).
    uem: {recording_id: (uem_start_cs, uem_end_cs)}; recordings without UEM get no UEM rows.
    recording_ids: recordings to report (default: every id in durations, uem or segments).
    Returns {'activity_atoms', 'overlap_events', 'pairwise_overlap', 'overlap_recording_summary'}.
    """
    uem = dict(uem or {})
    seg = _prepare(segments)
    if recording_ids is None:
        ids = set(recording_duration_cs) | set(uem) | set(seg["recording_id"])
    else:
        ids = set(recording_ids)
        seg = seg[seg["recording_id"].isin(ids)]
    groups = {rid: g for rid, g in seg.groupby("recording_id", sort=False)}
    empty = seg.iloc[0:0]

    atoms, events, pairs, summaries = [], [], [], []
    for rid in sorted(ids, key=natural_key):
        rows = groups.get(rid, empty)
        scopes: list[tuple[str, tuple[int, int] | None, float]] = []
        dur = recording_duration_cs.get(rid)
        if dur is None:
            dur = float(rows["end_cs"].max()) if len(rows) else 0.0
        scopes.append(("FULL", None, float(dur)))
        if rid in uem:
            us, ue = (int(x) for x in uem[rid])
            scopes.append(("UEM", (us, ue), float(max(ue - us, 0))))
        for scope, clip, rec_dur in scopes:
            a, e, p, s = _analyse(rid, scope, _per_speaker(rows, clip), rec_dur)
            atoms += a
            events += e
            pairs += p
            summaries.append(s)

    return {
        "activity_atoms": _frame(atoms, S.ACTIVITY_ATOMS),
        "overlap_events": _frame(events, S.OVERLAP_EVENTS),
        "pairwise_overlap": _frame(pairs, S.PAIRWISE_OVERLAP),
        "overlap_recording_summary": _frame(summaries, S.OVERLAP_RECORDING_SUMMARY, summary_bin_columns()),
    }
