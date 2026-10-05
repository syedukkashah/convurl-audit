"""Unit + fuzz tests for the exact overlap engine (synthetic data only)."""
from __future__ import annotations

import random
from itertools import combinations

import numpy as np
import pandas as pd
import pytest

from convurl_audit.common import schemas as S
from convurl_audit.common.ids import natural_key
from convurl_audit.overlap.engine import (
    N_BINS, bin_index, bin_label, compute_overlap, union_intervals,
)


def segs(rows, rid="rec(1)", valid=None):
    """rows: (speaker, start_cs, end_cs)."""
    df = pd.DataFrame(
        {
            "recording_id": [rid] * len(rows),
            "speaker_local_id": [r[0] for r in rows],
            "start_cs": pd.Series([r[1] for r in rows], dtype="int64"),
            "end_cs": pd.Series([r[2] for r in rows], dtype="int64"),
        }
    )
    df["structurally_valid"] = True if valid is None else valid
    return df


def run(rows, dur=10_000, uem=None, rid="rec(1)", valid=None):
    out = compute_overlap(segs(rows, rid, valid), {rid: dur}, {rid: uem} if uem else {})
    for name, schema in (("activity_atoms", S.ACTIVITY_ATOMS), ("overlap_events", S.OVERLAP_EVENTS),
                         ("pairwise_overlap", S.PAIRWISE_OVERLAP),
                         ("overlap_recording_summary", S.OVERLAP_RECORDING_SUMMARY)):
        S.validate(out[name], schema)
    return out


def summ(out, scope="FULL"):
    s = out["overlap_recording_summary"]
    return s[s["scope"] == scope].iloc[0]


def pairs(out, scope="FULL"):
    p = out["pairwise_overlap"]
    p = p[p["scope"] == scope]
    return {(a, b): (int(c), int(n)) for a, b, c, n in zip(p.speaker_a, p.speaker_b, p.overlap_cs, p.num_events)}


# --------------------------------------------------------------------------------------------
# bins / primitives
# --------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "cs,label",
    [(1, "<0.25"), (24, "<0.25"), (25, "0.25-0.50"), (49, "0.25-0.50"), (50, "0.50-1.00"),
     (99, "0.50-1.00"), (100, "1.00-2.00"), (199, "1.00-2.00"), (200, "2.00-5.00"),
     (499, "2.00-5.00"), (500, ">=5.00"), (31085, ">=5.00")],
)
def test_bins_half_open(cs, label):
    assert bin_label(cs) == label
    assert S.DURATION_BIN_LABELS[bin_index(cs)] == label


def test_union_intervals_touching_and_contained():
    assert union_intervals([(0, 10), (10, 20), (5, 7), (30, 40), (35, 35)]) == [(0, 20), (30, 40)]


# --------------------------------------------------------------------------------------------
# structural cases
# --------------------------------------------------------------------------------------------


def test_identical_pair():
    out = run([("speaker_1", 0, 300), ("speaker_1", 300, 500), ("speaker_2", 300, 500), ("speaker_2", 500, 700)])
    s = summ(out)
    assert s.speech_union_cs == 700 and s.overlap_cs == 200 and s.num_overlap_events == 1
    assert s.overlap_2spk_sec == 2.0 and s.overlap_3spk_sec == 0.0
    ev = out["overlap_events"].iloc[0]
    assert (ev.start_cs, ev.end_cs, ev.duration_bin) == (300, 500, "2.00-5.00")
    assert list(ev.speaker_ids) == ["speaker_1", "speaker_2"]
    assert pairs(out) == {("speaker_1", "speaker_2"): (200, 1)}
    a = out["activity_atoms"]
    assert list(a.active_speaker_count) == [1, 2, 1]
    assert a.event_id.isna().tolist() == [True, False, True]


def test_identical_triplet():
    rows = [(f"speaker_{k}", 100, 150) for k in (1, 2, 3)] + [("speaker_1", 0, 100)]
    out = run(rows)
    s = summ(out)
    assert s.overlap_cs == 50 and s.overlap_3spk_sec == 0.5 and s.overlap_2spk_sec == 0.0
    assert pairs(out) == {("speaker_1", "speaker_2"): (50, 1), ("speaker_1", "speaker_3"): (50, 1),
                          ("speaker_2", "speaker_3"): (50, 1)}
    ev = out["overlap_events"].iloc[0]
    assert ev.active_speaker_count == 3 and ev.min_active_speaker_count == 3 and ev.num_atoms == 1


def test_partial_overlap():
    out = run([("speaker_1", 0, 200), ("speaker_2", 150, 400)])
    s = summ(out)
    assert (s.speech_union_cs, s.overlap_cs) == (400, 50)
    assert list(out["activity_atoms"].active_speaker_count) == [1, 2, 1]


def test_containment():
    out = run([("speaker_1", 0, 1000), ("speaker_2", 200, 300)])
    s = summ(out)
    assert (s.speech_union_cs, s.overlap_cs) == (1000, 100)
    assert len(out["activity_atoms"]) == 3


def test_chained_2_3_2_event_is_one_event():
    out = run([("speaker_1", 0, 1000), ("speaker_2", 100, 500), ("speaker_3", 200, 300)])
    ev = out["overlap_events"]
    assert len(ev) == 1
    e = ev.iloc[0]
    assert (e.start_cs, e.end_cs, e.num_atoms) == (100, 500, 3)
    assert (e.active_speaker_count, e.min_active_speaker_count) == (3, 2)
    assert list(e.speaker_ids) == ["speaker_1", "speaker_2", "speaker_3"]
    s = summ(out)
    assert s.overlap_2spk_sec == 3.0 and s.overlap_3spk_sec == 1.0 and s.overlap_cs == 400
    assert pairs(out) == {("speaker_1", "speaker_2"): (400, 1), ("speaker_1", "speaker_3"): (100, 1),
                          ("speaker_2", "speaker_3"): (100, 1)}


def test_speaker_handover_inside_overlap_does_not_split_event():
    # 1&2 overlap [100,200), then 1&3 [200,300): set changes, count stays 2 -> one event, 2 atoms
    out = run([("speaker_1", 0, 400), ("speaker_2", 100, 200), ("speaker_3", 200, 300)])
    ev = out["overlap_events"]
    assert len(ev) == 1 and ev.iloc[0].num_atoms == 2 and ev.iloc[0].duration_cs == 200
    assert pairs(out) == {("speaker_1", "speaker_2"): (100, 1), ("speaker_1", "speaker_3"): (100, 1)}


def test_touching_boundaries_never_overlap():
    out = run([("speaker_1", 0, 100), ("speaker_2", 100, 200), ("speaker_1", 200, 300)])
    s = summ(out)
    assert s.overlap_cs == 0 and s.num_overlap_events == 0 and s.speech_union_cs == 300
    assert pd.isna(s.mean_event_sec) and pd.isna(s.median_event_sec) and pd.isna(s.max_event_sec)
    assert list(out["activity_atoms"].active_speaker_count) == [1, 1, 1]


def test_two_events_separated_by_single_speaker():
    out = run([("speaker_1", 0, 1000), ("speaker_2", 100, 200), ("speaker_2", 300, 350)])
    ev = out["overlap_events"]
    assert list(ev.event_id) == ["rec-1__FULL__ov00001", "rec-1__FULL__ov00002"]
    assert pairs(out) == {("speaker_1", "speaker_2"): (150, 2)}
    s = summ(out)
    assert s.events_bin_1 == 0 and s.events_bin_2 == 1 and s.events_bin_3 == 1
    assert s.sec_bin_3 == 1.0 and s.sec_bin_2 == 0.5
    assert s.median_event_sec == 0.75 and s.mean_event_sec == 0.75 and s.max_event_sec == 1.0


def test_self_overlap_counted_once():
    out = run([("speaker_1", 0, 300), ("speaker_1", 100, 200), ("speaker_1", 250, 400)])
    s = summ(out)
    assert s.speech_union_cs == 400 and s.overlap_cs == 0
    assert len(out["activity_atoms"]) == 1


def test_invalid_segments_ignored():
    out = run([("speaker_1", 0, 300), ("speaker_2", 100, 200)], valid=[True, False])
    assert summ(out).overlap_cs == 0


def test_empty_input_produces_zero_summary():
    out = compute_overlap(segs([]), {"rec(9)": 5000}, {"rec(9)": (0, 4000)})
    s = out["overlap_recording_summary"]
    S.validate(s, S.OVERLAP_RECORDING_SUMMARY)
    assert list(s.scope) == ["FULL", "UEM"]
    assert (s.speech_union_cs == 0).all() and (s.num_overlap_events == 0).all()
    assert (s.overlap_ratio_speech == 0).all() and s.mean_event_sec.isna().all()
    assert list(s.recording_duration_sec) == [50.0, 40.0]
    for k in ("activity_atoms", "overlap_events", "pairwise_overlap"):
        assert len(out[k]) == 0
    for i in range(N_BINS):
        assert s[f"events_bin_{i}"].dtype == np.int64 and s[f"sec_bin_{i}"].dtype == np.float64


def test_uem_clipping():
    rows = [("speaker_1", 0, 500), ("speaker_2", 400, 600), ("speaker_3", 700, 900), ("speaker_1", 950, 980)]
    out = run(rows, dur=1000, uem=(450, 800))
    full, u = summ(out, "FULL"), summ(out, "UEM")
    assert (full.speech_union_cs, full.overlap_cs) == (830, 100)
    # clipped: s1 [450,500), s2 [450,600), s3 [700,800); s1 [950,980) dropped
    assert (u.speech_union_cs, u.overlap_cs) == (250, 50)
    assert u.recording_duration_sec == 3.5 and full.recording_duration_sec == 10.0
    assert u.overlap_ratio_recording == pytest.approx(50 / 350)
    ev = out["overlap_events"]
    assert list(ev[ev.scope == "UEM"].event_id) == ["rec-1__UEM__ov00001"]
    assert pairs(out, "UEM") == {("speaker_1", "speaker_2"): (50, 1)}


def test_no_uem_means_no_uem_rows():
    out = run([("speaker_1", 0, 100)])
    assert list(out["overlap_recording_summary"].scope) == ["FULL"]


def test_natural_sort_of_speakers():
    out = run([("speaker_10", 0, 100), ("speaker_2", 0, 100), ("speaker_9", 50, 100)])
    a = out["activity_atoms"]
    assert list(a.iloc[-1].speaker_ids) == ["speaker_2", "speaker_9", "speaker_10"]
    assert set(pairs(out)) == {("speaker_2", "speaker_9"), ("speaker_2", "speaker_10"), ("speaker_9", "speaker_10")}


def test_deterministic_and_input_order_independent():
    rows = [("speaker_1", 0, 500), ("speaker_2", 300, 700), ("speaker_3", 300, 400), ("speaker_2", 900, 950)]
    a = compute_overlap(segs(rows), {"rec(1)": 1000}, {"rec(1)": (0, 960)})
    b = compute_overlap(segs(rows[::-1]), {"rec(1)": 1000}, {"rec(1)": (0, 960)})
    for k in a:
        pd.testing.assert_frame_equal(a[k], b[k])


# --------------------------------------------------------------------------------------------
# invariants + fuzz against a naive centisecond-bitmap reference
# --------------------------------------------------------------------------------------------


def reference(rows, dur, clip=None):
    """Naive per-centisecond reference: one boolean column per speaker."""
    lo, hi = (0, dur) if clip is None else clip
    spk_names = sorted({r[0] for r in rows}, key=natural_key)
    T = max([hi] + [r[2] for r in rows]) + 1
    M = np.zeros((len(spk_names), T), dtype=bool)
    for spk, s, e in rows:
        if clip is not None:
            s, e = max(s, lo), min(e, hi)
        if e > s:
            M[spk_names.index(spk), s:e] = True
    cnt = M.sum(axis=0)
    by_k = {int(k): int((cnt == k).sum()) for k in np.unique(cnt) if k > 0}
    pair = {}
    for i, j in combinations(range(len(spk_names)), 2):
        both = M[i] & M[j]
        c = int(both.sum())
        if c:
            pair[(spk_names[i], spk_names[j])] = c
    ov = cnt >= 2
    events = []
    t = 0
    while t < T:
        if ov[t]:
            u = t
            while u < T and ov[u]:
                u += 1
            events.append((t, u))
            t = u
        else:
            t += 1
    # atoms: runs of constant non-empty column pattern
    atoms = []
    t = 0
    while t < T:
        if cnt[t]:
            u = t
            while u < T and cnt[u] and (M[:, u] == M[:, t]).all():
                u += 1
            atoms.append((t, u, int(cnt[t])))
            t = u
        else:
            t += 1
    pair_events = {}
    for (a, b), _ in pair.items():
        i, j = spk_names.index(a), spk_names.index(b)
        pair_events[(a, b)] = sum(1 for s, e in events if (M[i, s:e] & M[j, s:e]).any())
    per_spk = int(M.sum())
    return dict(union=int((cnt > 0).sum()), overlap=int(ov.sum()), by_k=by_k, pair=pair,
                pair_events=pair_events, events=events, atoms=atoms, per_spk=per_spk)


def random_rows(rng: random.Random):
    n_spk = rng.randint(1, 6)
    dur = rng.randint(50, 3000)
    rows = []
    for _ in range(rng.randint(0, 25)):
        spk = f"speaker_{rng.randint(1, n_spk)}"
        if rows and rng.random() < 0.3:  # CONVURL-style identical duplicate for another speaker
            _, s, e = rng.choice(rows)
        else:
            s = rng.randint(0, dur - 1)
            e = min(dur, s + rng.choice([1, 2, 5, 25, 50, 100, 200, 500, rng.randint(1, dur)]))
        rows.append((spk, s, e))
    return rows, dur


@pytest.mark.parametrize("seed", [20261005])
def test_fuzz_against_bitmap_reference(seed):
    rng = random.Random(seed)
    for case in range(200):
        rows, dur = random_rows(rng)
        uem = None
        if rng.random() < 0.6:
            a = rng.randint(0, dur // 2)
            uem = (a, rng.randint(a, dur))
        out = run(rows, dur=dur, uem=uem)
        for scope, clip in (("FULL", None), ("UEM", uem)):
            if scope == "UEM" and uem is None:
                continue
            ref = reference(rows, dur, clip)
            s = summ(out, scope)
            ctx = f"case {case} scope {scope} rows {rows} uem {uem}"
            assert s.speech_union_cs == ref["union"], ctx
            assert s.overlap_cs == ref["overlap"], ctx
            assert round(s.overlap_2spk_sec * 100) == ref["by_k"].get(2, 0), ctx
            assert round(s.overlap_3spk_sec * 100) == ref["by_k"].get(3, 0), ctx
            assert round(s.overlap_4plus_sec * 100) == sum(v for k, v in ref["by_k"].items() if k >= 4), ctx
            p = pairs(out, scope)
            assert {k: v[0] for k, v in p.items()} == ref["pair"], ctx
            assert {k: v[1] for k, v in p.items()} == ref["pair_events"], ctx
            ev = out["overlap_events"]
            ev = ev[ev.scope == scope]
            assert list(zip(ev.start_cs, ev.end_cs)) == ref["events"], ctx
            at = out["activity_atoms"]
            at = at[at.scope == scope]
            assert list(zip(at.start_cs, at.end_cs, at.active_speaker_count)) == ref["atoms"], ctx
            # invariants
            assert (ev.active_speaker_count >= 2).all() and (ev.min_active_speaker_count >= 2).all()
            rec_dur_cs = dur if clip is None else clip[1] - clip[0]
            assert s.speech_union_cs <= rec_dur_cs
            assert sum(v[0] for v in p.values()) >= s.overlap_cs
            k_weighted = int((at.active_speaker_count * at.duration_cs).sum())
            assert k_weighted == ref["per_spk"], ctx
            assert int(at.duration_cs.sum()) == s.speech_union_cs
            assert s.num_overlap_events == len(ev) == sum(s[f"events_bin_{i}"] for i in range(N_BINS))
            assert round(sum(s[f"sec_bin_{i}"] for i in range(N_BINS)) * 100) == s.overlap_cs
            # every atom in an event carries its id; atoms with 1 speaker carry none
            assert at.event_id.isna().tolist() == (at.active_speaker_count < 2).tolist()
