"""A4 overlap engine vs the independent bitmap oracle (fuzz + all real recordings).

Skips cleanly while A4's module does not exist yet.
"""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import pandas as pd
import pytest

import bitmap_oracle as O
import fuzz

overlap_mod = pytest.importorskip("convurl_audit.overlap", reason="A4 overlap engine not available yet")
compute_overlap = getattr(overlap_mod, "compute_overlap", None)
if compute_overlap is None:  # pragma: no cover
    pytest.skip("convurl_audit.overlap has no compute_overlap", allow_module_level=True)

N_FUZZ = 320
BIN_COUNT = len(O.BIN_NAMES)


def _cs(sec) -> int:
    return int(round(float(sec) * 100))


def compare_recording(frames: dict, rid: str, scope: str, exp: "O.RecResult") -> list[str]:
    """Return a list of human-readable mismatches between A4 frames and the oracle for one scope."""
    errs: list[str] = []
    tag = f"{rid}/{scope}"
    summ = frames["overlap_recording_summary"]
    srow = summ[(summ["recording_id"] == rid) & (summ["scope"] == scope)]
    if len(srow) != 1:
        return [f"{tag}: expected 1 summary row, got {len(srow)}"]
    s = srow.iloc[0]

    def chk(name, got, want):
        if got != want:
            errs.append(f"{tag}: {name} engine={got} oracle={want}")

    chk("speech_union_cs", int(s["speech_union_cs"]), exp.speech_union_cs)
    chk("overlap_cs", int(s["overlap_cs"]), exp.overlap_cs)
    chk("overlap_2spk_cs", _cs(s["overlap_2spk_sec"]), exp.exactly_cs[2])
    chk("overlap_3spk_cs", _cs(s["overlap_3spk_sec"]), exp.exactly_cs[3])
    chk("overlap_4plus_cs", _cs(s["overlap_4plus_sec"]), exp.exactly_cs["4+"])
    chk("num_overlap_events", int(s["num_overlap_events"]), len(exp.events))
    for i in range(BIN_COUNT):
        col = f"events_bin_{i}"
        if col in s.index:
            chk(col, int(s[col]), exp.bin_events[i])
        col = f"sec_bin_{i}"
        if col in s.index:
            chk(col, _cs(s[col]), exp.bin_cs[i])
    if exp.events:
        chk("max_event_cs", _cs(s["max_event_sec"]), max(e["dur"] for e in exp.events))
    elif pd.notna(s["max_event_sec"]):
        errs.append(f"{tag}: max_event_sec should be null with no events")
    want_ratio = exp.overlap_cs / exp.speech_union_cs if exp.speech_union_cs else 0.0
    if abs(float(s["overlap_ratio_speech"]) - want_ratio) > 1e-12:
        errs.append(f"{tag}: overlap_ratio_speech {s['overlap_ratio_speech']} vs {want_ratio}")

    ev = frames["overlap_events"]
    ev = ev[(ev["recording_id"] == rid) & (ev["scope"] == scope)].sort_values("start_cs")
    got_ev = [(int(r.start_cs), int(r.end_cs), int(r.active_speaker_count), int(r.min_active_speaker_count),
               list(r.speaker_ids), r.duration_bin) for r in ev.itertuples()]
    want_ev = [(e["start"], e["end"], e["max_count"], e["min_count"], e["speakers"],
                O.BIN_NAMES[O.bin_of(e["dur"])]) for e in exp.events]
    if got_ev != want_ev:
        diff = [(g, w) for g, w in zip(got_ev, want_ev) if g != w][:3]
        errs.append(f"{tag}: events differ (engine {len(got_ev)}, oracle {len(want_ev)}); first diffs {diff}")
    if len(ev) and (ev["active_speaker_count"] < 2).any():
        errs.append(f"{tag}: overlap event with active_speaker_count < 2")

    pw = frames["pairwise_overlap"]
    pw = pw[(pw["recording_id"] == rid) & (pw["scope"] == scope)]
    got_pw = {(r.speaker_a, r.speaker_b): (int(r.overlap_cs), int(r.num_events)) for r in pw.itertuples()}
    want_pw = {k: (v, exp.pairwise_events.get(k, 0)) for k, v in exp.pairwise_cs.items()}
    if got_pw != want_pw:
        errs.append(f"{tag}: pairwise differ engine={got_pw} oracle={want_pw}")

    at = frames["activity_atoms"]
    at = at[(at["recording_id"] == rid) & (at["scope"] == scope)].sort_values("start_cs")
    by_k: dict = defaultdict(int)
    spk_tot: dict = defaultdict(int)
    spk_ov: dict = defaultdict(int)
    prev_end, prev_set = None, None
    for r in at.itertuples():
        d = int(r.end_cs) - int(r.start_cs)
        ids = list(r.speaker_ids)
        if d <= 0:
            errs.append(f"{tag}: non-positive atom {r.start_cs}-{r.end_cs}")
        if int(r.active_speaker_count) != len(ids) or len(ids) < 1:
            errs.append(f"{tag}: atom count/ids mismatch at {r.start_cs}")
        if prev_end is not None and int(r.start_cs) < prev_end:
            errs.append(f"{tag}: atoms overlap at {r.start_cs}")
        if prev_end == int(r.start_cs) and prev_set == ids:
            errs.append(f"{tag}: atoms not maximal at {r.start_cs}")
        if (int(r.active_speaker_count) >= 2) != pd.notna(r.event_id):
            errs.append(f"{tag}: atom event_id inconsistent at {r.start_cs}")
        prev_end, prev_set = int(r.end_cs), ids
        k = len(ids)
        by_k[1 if k == 1 else 2 if k == 2 else 3 if k == 3 else "4+"] += d
        for sp in ids:
            spk_tot[sp] += d
            if k >= 2:
                spk_ov[sp] += d
    if sum(by_k.values()) != exp.speech_union_cs:
        errs.append(f"{tag}: atoms sum {sum(by_k.values())} != union {exp.speech_union_cs}")
    for k in (1, 2, 3, "4+"):
        if by_k.get(k, 0) != exp.exactly_cs[k]:
            errs.append(f"{tag}: atoms with k={k}: {by_k.get(k, 0)} != {exp.exactly_cs[k]}")
    if dict(spk_tot) != {k: v for k, v in exp.speaker_total_cs.items() if v}:
        errs.append(f"{tag}: per-speaker totals from atoms differ")
    if {k: v for k, v in spk_ov.items() if v} != {k: v for k, v in exp.speaker_overlap_cs.items() if v}:
        errs.append(f"{tag}: per-speaker overlap from atoms differ")
    return errs


def _check_case(frames, rids, exp_full, exp_uem, uem):
    errs = []
    for rid in rids:
        errs += compare_recording(frames, rid, "FULL", exp_full[rid])
        if rid in uem:
            errs += compare_recording(frames, rid, "UEM", exp_uem[rid])
        else:
            summ = frames["overlap_recording_summary"]
            if ((summ["recording_id"] == rid) & (summ["scope"] == "UEM")).any():
                errs.append(f"{rid}: UEM rows emitted without a UEM")
    return errs


def test_fuzz_vs_oracle():
    all_errs = []
    n_segments = 0
    for case in fuzz.cases(N_FUZZ):
        n_segments += len(case.segments)
        frames = compute_overlap(case.segments, case.durations_cs, case.uem)
        errs = _check_case(frames, list(case.expected_full), case.expected_full, case.expected_uem, case.uem)
        if errs:
            all_errs.append((case.seed, errs[:5]))
    assert n_segments > 3000
    assert not all_errs, f"{len(all_errs)} failing fuzz cases; first: {all_errs[:3]}"


def test_fuzz_duration_and_ratio_recording():
    case = fuzz.generate(7, n_recordings=3)
    frames = compute_overlap(case.segments, case.durations_cs, case.uem)
    summ = frames["overlap_recording_summary"].set_index(["recording_id", "scope"])
    for rid, dur in case.durations_cs.items():
        row = summ.loc[(rid, "FULL")]
        assert row["recording_duration_sec"] == pytest.approx(dur / 100, abs=1e-9)
        want = case.expected_full[rid].overlap_cs / dur if dur else 0.0
        assert row["overlap_ratio_recording"] == pytest.approx(want, rel=1e-12)


# ------------------------------------------------------------------------------------------------
# real data
# ------------------------------------------------------------------------------------------------


def _real_segments(repo_root: Path, root: Path) -> tuple[pd.DataFrame, str]:
    a2 = repo_root / "data" / "01_intermediate" / "annotations" / "segments.parquet"
    if a2.exists():
        return pd.read_parquet(a2), "A2 segments.parquet"
    c = O.load_corpus(root)
    rows = [{"recording_id": s.recording_id, "speaker_local_id": s.speaker, "start_cs": s.start,
             "end_cs": s.end, "duration_cs": s.end - s.start, "start_sec": s.start / 100,
             "end_sec": s.end / 100, "duration_sec": (s.end - s.start) / 100, "split": s.split,
             "rttm_line": s.line, "structurally_valid": True} for s in c["segments"]]
    return pd.DataFrame(rows), "oracle parse"


@pytest.mark.real_data
def test_real_corpus_vs_oracle(real_root, repo_root):
    c = O.load_corpus(real_root)
    segs, source = _real_segments(repo_root, real_root)
    durations = {rid: O.wav_duration_cs(p)[0] for rid, p in c["wavs"].items()}
    frames = compute_overlap(segs, durations, c["uem"])
    by_rec = defaultdict(list)
    for s in c["segments"]:
        by_rec[s.recording_id].append((s.speaker, s.start, s.end))
    exp_full = {rid: O.analyse(v) for rid, v in by_rec.items()}
    exp_uem = {rid: O.analyse(v, clip=c["uem"][rid]) for rid, v in by_rec.items()}
    assert len(exp_full) == 38
    errs = _check_case(frames, sorted(exp_full), exp_full, exp_uem, c["uem"])
    assert not errs, f"[{source}] {len(errs)} mismatches: {errs[:10]}"


@pytest.mark.real_data
def test_real_stage_outputs_vs_oracle(real_root, repo_root):
    """If the overlap stage has written its Parquet outputs, they must match the oracle too."""
    d = repo_root / "data" / "01_intermediate" / "overlap"
    names = ("activity_atoms", "overlap_events", "pairwise_overlap", "overlap_recording_summary")
    if not all((d / f"{n}.parquet").exists() for n in names):
        pytest.skip("overlap stage outputs not written yet")
    frames = {n: pd.read_parquet(d / f"{n}.parquet") for n in names}
    c = O.load_corpus(real_root)
    by_rec = defaultdict(list)
    for s in c["segments"]:
        by_rec[s.recording_id].append((s.speaker, s.start, s.end))
    present = set(frames["overlap_recording_summary"]["recording_id"])
    rids = sorted(present)
    exp_full = {rid: O.analyse(by_rec[rid]) for rid in rids}
    exp_uem = {rid: O.analyse(by_rec[rid], clip=c["uem"][rid]) for rid in rids}
    errs = _check_case(frames, rids, exp_full, exp_uem, {r: c["uem"][r] for r in rids})
    assert not errs, f"{len(errs)} mismatches in stage outputs ({len(rids)} recordings): {errs[:10]}"


def test_comparator_is_sensitive():
    """Meta-test: corrupting engine output must be detected (guards against a vacuous comparator)."""
    case = next(c for c in fuzz.cases(200) if any(r.events for r in c.expected_full.values()))
    rid = next(r for r, v in case.expected_full.items() if v.events)
    frames = compute_overlap(case.segments, case.durations_cs, case.uem)
    assert not compare_recording(frames, rid, "FULL", case.expected_full[rid])
    for mutate in ("drop_event", "shift_pair", "union"):
        f = {k: v.copy() for k, v in frames.items()}
        if mutate == "drop_event":
            ev = f["overlap_events"]
            idx = ev[(ev.recording_id == rid) & (ev.scope == "FULL")].index[0]
            f["overlap_events"] = ev.drop(idx)
        elif mutate == "shift_pair":
            pw = f["pairwise_overlap"]
            idx = pw[(pw.recording_id == rid) & (pw.scope == "FULL")].index[0]
            pw.loc[idx, "overlap_cs"] += 1
        else:
            sm = f["overlap_recording_summary"]
            idx = sm[(sm.recording_id == rid) & (sm.scope == "FULL")].index[0]
            sm.loc[idx, "speech_union_cs"] -= 1
        assert compare_recording(f, rid, "FULL", case.expected_full[rid]), mutate


def test_engine_touching_is_not_overlap():
    df = fuzz.generate(1).segments.iloc[0:0].copy()
    rows = [("t(1)", "speaker_1", 0, 100), ("t(1)", "speaker_2", 100, 200), ("t(1)", "speaker_1", 200, 300)]
    df = pd.DataFrame([{"recording_id": r, "speaker_local_id": s, "start_cs": a, "end_cs": b,
                        "structurally_valid": True} for r, s, a, b in rows])
    frames = compute_overlap(df, {"t(1)": 300.0}, {})
    assert len(frames["overlap_events"]) == 0
    assert int(frames["overlap_recording_summary"]["overlap_cs"].iloc[0]) == 0
