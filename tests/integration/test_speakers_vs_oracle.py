"""A3 speaker / turn statistics vs the independent bitmap oracle (all 38 real recordings).

Checks ``turns.parquet`` and ``speaker_occurrences.parquet`` of the main run (and of the run folders under
``outputs/_runs/`` when present) against per-centisecond bitmaps:

* per-speaker total / clean / overlap seconds (exact cs), 2-speaker vs 3+-speaker exposure;
* turns at merge gap 0 (exact intervals) and turn counts at the sensitivity gaps with QA's own merging;
* num_overlap_events, num_unique_co_speakers, dominance rank, speech share;
* CLAUDE.md goldens: totals 91,384.92 / 78,246.22 / 13,138.70 s; turns 8,479 / 6,237 / 5,634 / 5,314.

Skips cleanly when the speakers outputs or the release are absent.
"""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import bitmap_oracle as O

REPO = Path(__file__).resolve().parents[2]
GAPS_CS = (0, 10, 25, 50)
GOLDEN_TURNS = {0: 8479, 10: 6237, 25: 5634, 50: 5314}
GOLDEN_TOTALS_CS = {"total": 9_138_492, "clean": 7_824_622, "overlap": 1_313_870}


def speaker_dirs() -> list[Path]:
    dirs = [REPO / "data" / "01_intermediate" / "speakers"]
    runs = REPO / "outputs" / "_runs"
    if runs.exists():
        dirs += sorted(p / "data" / "01_intermediate" / "speakers" for p in runs.iterdir() if p.is_dir())
    return [d for d in dirs if (d / "speaker_occurrences.parquet").exists() and (d / "turns.parquet").exists()]


# ------------------------------------------------------------------------------------------------
# independent helpers (bitmap based, no pipeline code)
# ------------------------------------------------------------------------------------------------


def merge_runs(runs: list[tuple[int, int]], gap_cs: int, inclusive: bool = True) -> list[tuple[int, int]]:
    """Merge the gap-0 bitmap runs of one speaker when the silence between them is <= gap (or < gap)."""
    out: list[list[int]] = []
    for s, e in runs:
        g = s - out[-1][1] if out else None
        if out and (g <= gap_cs if inclusive else g < gap_cs):
            out[-1][1] = e
        else:
            out.append([s, e])
    return [tuple(x) for x in out]


def exposure_by_k(segs: list[tuple[str, int, int]]) -> dict[str, tuple[int, int]]:
    """speaker -> (cs with exactly 2 active, cs with >= 3 active) on a per-cs bitmap."""
    L = max((e for _, _, e in segs), default=0)
    spk = sorted({s for s, _, _ in segs}, key=O.spk_sort_key)
    masks = {}
    for sp in spk:
        st = np.zeros(L + 1, dtype=np.int32)
        for x, s, e in segs:
            if x == sp and e > s:
                st[s] += 1
                st[e] -= 1
        masks[sp] = np.cumsum(st)[:L] >= 1
    count = np.zeros(L, dtype=np.int16)
    for m in masks.values():
        count += m
    return {sp: (int((m & (count == 2)).sum()), int((m & (count >= 3)).sum())) for sp, m in masks.items()}


@pytest.fixture(scope="module")
def oracle_speakers(real_root):
    c = O.load_corpus(real_root)
    by_rec: dict[str, list] = defaultdict(list)
    for s in c["segments"]:
        by_rec[s.recording_id].append((s.speaker, s.start, s.end))
    res = {rid: O.analyse(v) for rid, v in by_rec.items()}
    k = {rid: exposure_by_k(v) for rid, v in by_rec.items()}
    nseg = defaultdict(int)
    for s in c["segments"]:
        nseg[(s.recording_id, s.speaker)] += 1
    assert len(res) == 38
    return res, k, nseg


def _cs(x) -> int:
    return int(round(float(x) * 100))


# ------------------------------------------------------------------------------------------------
# tests
# ------------------------------------------------------------------------------------------------


def test_merge_runs_helper():
    runs = [(0, 100), (110, 200), (225, 300), (350, 400)]
    assert len(merge_runs(runs, 0)) == 4
    assert merge_runs(runs, 10) == [(0, 200), (225, 300), (350, 400)]
    assert len(merge_runs(runs, 10, inclusive=False)) == 4
    assert merge_runs(runs, 50) == [(0, 400)]


@pytest.mark.real_data
def test_oracle_turn_goldens(oracle_speakers):
    res, _, _ = oracle_speakers
    for g, want in GOLDEN_TURNS.items():
        got = sum(len(merge_runs(r.speaker_turns[sp], g)) for r in res.values() for sp in r.speaker_turns)
        assert got == want, f"gap {g} cs: oracle {got} turns, golden {want}"
    tot = {k: sum(sum(getattr(r, f"speaker_{k}_cs").values()) for r in res.values()) for k in GOLDEN_TOTALS_CS}
    assert tot == GOLDEN_TOTALS_CS


@pytest.mark.real_data
@pytest.mark.parametrize("d", speaker_dirs() or [None], ids=lambda d: "none" if d is None else d.parts[-4])
def test_speaker_occurrences_vs_oracle(d, oracle_speakers):
    if d is None:
        pytest.skip("speakers outputs not written yet")
    res, kexp, nseg = oracle_speakers
    occ = pd.read_parquet(d / "speaker_occurrences.parquet")
    present = set(occ["recording_id"])
    full = len(present) == 38
    errs: list[str] = []
    want_keys = {(rid, sp) for rid, r in res.items() if rid in present for sp in r.speaker_total_cs}
    got_keys = set(zip(occ["recording_id"], occ["speaker_local_id"]))
    if got_keys != want_keys:
        errs.append(f"occurrence keys differ: missing {sorted(want_keys - got_keys)[:5]} extra "
                    f"{sorted(got_keys - want_keys)[:5]}")
    turns0 = {}
    for row in occ.itertuples(index=False):
        rid, sp = row.recording_id, row.speaker_local_id
        if rid not in res or sp not in res[rid].speaker_total_cs:
            continue
        r = res[rid]
        tot, cln, ovl = r.speaker_total_cs[sp], r.speaker_clean_cs[sp], r.speaker_overlap_cs[sp]
        k2, k3 = kexp[rid][sp]
        runs = r.speaker_turns[sp]
        durs = [e - s for s, e in runs]
        turns0[(rid, sp)] = runs
        tag = f"{rid}/{sp}"
        checks = [
            ("total_cs", int(row.total_speech_cs), tot), ("clean_cs", int(row.clean_speech_cs), cln),
            ("overlap_cs", int(row.overlap_speech_cs), ovl),
            ("total_sec", _cs(row.total_speech_sec), tot), ("clean_sec", _cs(row.clean_speech_sec), cln),
            ("overlap_sec", _cs(row.overlap_speech_sec), ovl),
            ("2spk", _cs(row.overlap_2spk_sec), k2), ("3plus", _cs(row.overlap_3plus_sec), k3),
            ("turn_count", int(row.turn_count), len(runs)), ("num_segments", int(row.num_segments), nseg[(rid, sp)]),
            ("num_overlap_events", int(row.num_overlap_events), r.speaker_overlap_events[sp]),
            ("num_unique_co_speakers", int(row.num_unique_co_speakers), len(r.speaker_co_speakers[sp])),
        ]
        errs += [f"{tag}: {n} got {g} want {w}" for n, g, w in checks if g != w]
        if abs(float(row.overlap_ratio) - ovl / tot) > 1e-12:
            errs.append(f"{tag}: overlap_ratio {row.overlap_ratio} vs {ovl / tot}")
        if abs(float(row.mean_turn_sec) - sum(durs) / len(durs) / 100) > 1e-9:
            errs.append(f"{tag}: mean_turn_sec")
        if _cs(row.median_turn_sec * 2) != int(np.median(durs) * 2):
            errs.append(f"{tag}: median_turn_sec {row.median_turn_sec} vs {np.median(durs) / 100}")
        if k2 + k3 != ovl:
            errs.append(f"{tag}: oracle self-check 2spk+3plus != overlap")
    # dominance rank + speech share (per recording)
    for rid, g in occ.groupby("recording_id"):
        if rid not in res:
            continue
        r = res[rid]
        order = sorted(r.speaker_total_cs, key=lambda sp: (-r.speaker_total_cs[sp], O.spk_sort_key(sp)))
        want = {sp: i for i, sp in enumerate(order, start=1)}
        got = dict(zip(g["speaker_local_id"], g["dominance_rank"].astype(int)))
        if got != want:
            errs.append(f"{rid}: dominance_rank {got} vs {want}")
        s = sum(r.speaker_total_cs.values())
        for sp, share in zip(g["speaker_local_id"], g["speech_share"]):
            if abs(float(share) - r.speaker_total_cs[sp] / s) > 1e-12:
                errs.append(f"{rid}/{sp}: speech_share")
    # identity fields must not be populated (CLAUDE.md §9.5)
    for col in ("possible_global_speaker_id", "possible_repeat_speaker", "identity_confidence"):
        if col in occ.columns and occ[col].notna().any():
            errs.append(f"{col} populated without a recurrence module")
    if full:
        assert {k: int(occ[f"{k}_speech_cs"].sum()) for k in GOLDEN_TOTALS_CS} == GOLDEN_TOTALS_CS
    assert not errs, f"{len(errs)} mismatches in {d}: {errs[:10]}"


@pytest.mark.real_data
@pytest.mark.parametrize("d", speaker_dirs() or [None], ids=lambda d: "none" if d is None else d.parts[-4])
def test_turns_vs_oracle(d, oracle_speakers):
    if d is None:
        pytest.skip("speakers outputs not written yet")
    res, _, nseg = oracle_speakers
    t = pd.read_parquet(d / "turns.parquet")
    assert set(t["merge_gap_sec"].astype(float)) == {0.0}
    got = defaultdict(list)
    for r in t.itertuples(index=False):
        got[(r.recording_id, r.speaker_local_id)].append((int(r.start_cs), int(r.end_cs)))
        assert int(r.end_cs) - int(r.start_cs) == int(r.duration_cs) > 0
    present = set(t["recording_id"])
    want = {(rid, sp): runs for rid, rr in res.items() if rid in present for sp, runs in rr.speaker_turns.items()}
    bad = [k for k in want if sorted(got.get(k, [])) != want[k]]
    assert not bad, f"{len(bad)} speakers with different gap-0 turns, e.g. {bad[:3]}"
    assert set(got) == set(want)
    if len(present) == 38:
        assert len(t) == GOLDEN_TURNS[0]
    assert t["turn_id"].is_unique
    # every segment is in exactly one turn
    per = t.groupby(["recording_id", "speaker_local_id"])["num_segments"].sum().to_dict()
    assert per == {k: v for k, v in nseg.items() if k[0] in present}


@pytest.mark.real_data
@pytest.mark.parametrize("d", speaker_dirs() or [None], ids=lambda d: "none" if d is None else d.parts[-4])
def test_turn_sensitivity_vs_oracle(d, oracle_speakers):
    if d is None:
        pytest.skip("speakers outputs not written yet")
    p = d / "turn_sensitivity.csv"
    if not p.exists():
        pytest.skip("turn_sensitivity.csv absent")
    res, _, _ = oracle_speakers
    sens = pd.read_csv(p)
    present = set(sens["recording_id"]) - {"ALL"}
    errs = []
    for g in GAPS_CS:
        per_rec = {rid: [b - a for sp in r.speaker_turns for a, b in merge_runs(r.speaker_turns[sp], g)]
                   for rid, r in res.items() if rid in present}
        rows = sens[sens["merge_gap_sec"].map(_cs) == g].set_index("recording_id")
        for rid, durs in per_rec.items():
            if rid not in rows.index:
                errs.append(f"{rid} gap {g}: missing")
                continue
            row = rows.loc[rid]
            if int(row["num_turns"]) != len(durs):
                errs.append(f"{rid} gap {g}: num_turns {row['num_turns']} vs {len(durs)}")
            if int(row["short_turns"]) != sum(x < 100 for x in durs):
                errs.append(f"{rid} gap {g}: short_turns")
            if int(row["long_turns"]) != sum(x > 3000 for x in durs):
                errs.append(f"{rid} gap {g}: long_turns")
        n_all = sum(len(v) for v in per_rec.values())
        if "ALL" in rows.index and int(rows.loc["ALL", "num_turns"]) != n_all:
            errs.append(f"ALL gap {g}: {rows.loc['ALL', 'num_turns']} vs {n_all}")
        if len(present) == 38 and n_all != GOLDEN_TURNS[g]:
            errs.append(f"oracle gap {g}: {n_all} vs golden {GOLDEN_TURNS[g]}")
    assert not errs, errs[:10]
