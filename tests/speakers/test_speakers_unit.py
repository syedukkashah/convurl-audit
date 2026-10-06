"""Unit tests for A3 speaker / turn statistics (synthetic data, engine from A4)."""
from __future__ import annotations

import pandas as pd
import pytest

from convurl_audit.common import schemas as S
from convurl_audit.overlap.engine import compute_overlap
from convurl_audit.speakers import compute as C

RID = "rec(1)"


def segs(rows, valid=None):
    """rows: (speaker, start_cs, end_cs)."""
    df = pd.DataFrame({
        "recording_id": [RID] * len(rows),
        "speaker_local_id": [r[0] for r in rows],
        "start_cs": pd.Series([r[1] for r in rows], dtype="int64"),
        "end_cs": pd.Series([r[2] for r in rows], dtype="int64"),
    })
    df["structurally_valid"] = True if valid is None else valid
    return df


def occ_for(rows, valid=None, gap=0.0):
    seg = segs(rows, valid)
    ov = compute_overlap(seg, {RID: 100_000}, {})
    full = {k: v[v["scope"] == "FULL"] for k, v in ov.items()}
    turns = C.build_turns(seg, gap)
    S.validate(turns, S.TURNS)
    occ = C.speaker_occurrences(seg, full["activity_atoms"], full["overlap_events"], full["pairwise_overlap"], turns)
    S.validate(occ, S.SPEAKER_OCCURRENCES)
    return occ.set_index("speaker_local_id"), turns


@pytest.mark.parametrize("gap_cs,second_start,merged", [
    (0, 100, True),     # touching
    (0, 50, True),      # overlapping
    (0, 101, False),    # 1 cs gap at gap 0
    (10, 109, True),    # gap 9 cs < 10
    (10, 110, True),    # gap == threshold merges
    (10, 111, False),   # gap just over threshold
])
def test_merge_thresholds(gap_cs, second_start, merged):
    out = C.merge_intervals([(0, 100), (second_start, 300)], gap_cs)
    assert (len(out) == 1) == merged
    if merged:
        assert out == [(0, 300, 2)]


def test_merge_contained_and_unsorted():
    assert C.merge_intervals([(50, 60), (0, 200), (300, 400)], 0) == [(0, 200, 2), (300, 400, 1)]


def test_turn_ids_and_identical_interval_convention():
    # speaker_1 0-300 split at an identical-interval overlap 200-300 with speaker_2 -> merges back into one turn
    occ, turns = occ_for([("speaker_1", 0, 200), ("speaker_1", 200, 300), ("speaker_2", 200, 300),
                          ("speaker_2", 300, 500), ("speaker_1", 600, 700)])
    t = turns.set_index("turn_id")
    assert list(t.index) == ["rec-1__speaker_1__t0001", "rec-1__speaker_1__t0002", "rec-1__speaker_2__t0001"]
    assert t.loc["rec-1__speaker_1__t0001", ["start_cs", "end_cs", "num_segments"]].tolist() == [0, 300, 2]
    assert t.loc["rec-1__speaker_2__t0001", ["start_cs", "end_cs", "num_segments"]].tolist() == [200, 500, 2]
    assert occ.loc["speaker_1", "turn_count"] == 2 and occ.loc["speaker_1", "num_segments"] == 3
    assert occ.loc["speaker_1", "median_turn_sec"] == 2.0  # turns 3.0 and 1.0


def test_sensitivity_gap_merges_more():
    seg = segs([("speaker_1", 0, 90), ("speaker_1", 110, 200), ("speaker_1", 500, 4000)])
    s = C.turn_sensitivity(seg, [0.0, 0.25], 1.0, 30.0, [RID])
    r = s[s.recording_id == RID].set_index("merge_gap_sec")
    assert r.loc[0.0, "num_turns"] == 3 and r.loc[0.25, "num_turns"] == 2
    assert (r["num_segments"] == 3).all()
    assert r.loc[0.0, "short_turns"] == 2 and r.loc[0.25, "short_turns"] == 0  # < 1.0 s
    assert r.loc[0.0, "long_turns"] == 1  # 35 s > 30 s
    corpus = s[s.recording_id == C.CORPUS].set_index("merge_gap_sec")
    assert corpus.loc[0.25, "num_turns"] == 2


def test_self_overlap_counted_once():
    occ, _ = occ_for([("speaker_1", 0, 300), ("speaker_1", 200, 400), ("speaker_2", 350, 500)])
    r = occ.loc["speaker_1"]
    assert r.total_speech_cs == 400 and r.overlap_speech_cs == 50 and r.clean_speech_cs == 350
    assert r.turn_count == 1 and r.num_segments == 2


def test_triplet_exposure():
    occ, _ = occ_for([("speaker_1", 0, 100), ("speaker_2", 0, 100), ("speaker_3", 0, 100),
                      ("speaker_1", 100, 200), ("speaker_2", 100, 200), ("speaker_3", 300, 400)])
    for spk in ("speaker_1", "speaker_2"):
        r = occ.loc[spk]
        assert r.overlap_speech_cs == 200 and r.overlap_3plus_sec == 1.0 and r.overlap_2spk_sec == 1.0
        assert r.clean_speech_cs == 0 and r.overlap_ratio == 1.0 and r.num_unique_co_speakers == 2
        assert r.num_overlap_events == 1  # one contiguous event 0-200
    r3 = occ.loc["speaker_3"]
    assert r3.overlap_3plus_sec == 1.0 and r3.overlap_2spk_sec == 0.0 and r3.clean_speech_cs == 100


def test_invalid_only_speaker_excluded():
    occ, turns = occ_for([("speaker_1", 0, 100), ("speaker_2", 50, 150)], valid=[True, False])
    assert list(occ.index) == ["speaker_1"]
    assert occ.loc["speaker_1", "overlap_speech_cs"] == 0
    assert set(turns.speaker_local_id) == {"speaker_1"}


def test_dominance_ties_natural_order():
    occ, _ = occ_for([("speaker_10", 0, 100), ("speaker_2", 200, 300), ("speaker_1", 400, 450)])
    assert occ.loc["speaker_2", "dominance_rank"] == 1 and occ.loc["speaker_10", "dominance_rank"] == 2
    assert occ.loc["speaker_1", "dominance_rank"] == 3
    assert occ["speech_share"].sum() == pytest.approx(1.0)
    assert occ["possible_global_speaker_id"].isna().all() and occ["possible_repeat_speaker"].isna().all()
    assert occ["identity_confidence"].isna().all()


def test_exposure_buckets_boundaries():
    assert C.exposure_bucket(4, 100) == "mostly_clean"
    assert C.exposure_bucket(5, 100) == "moderate"
    assert C.exposure_bucket(20, 100) == "moderate"
    assert C.exposure_bucket(21, 100) == "heavy"


def test_merge_rule_is_stated_inclusive():
    """N2: turn-merge outputs state "merged when gap <= g" (inclusive) next to the numbers."""
    seg = segs([("speaker_1", 0, 90), ("speaker_1", 100, 200)])  # gap exactly 0.10 s
    s = C.turn_sensitivity(seg, [0.0, 0.1], 1.0, 30.0, [RID]).set_index(["recording_id", "merge_gap_sec"])
    assert s.loc[(RID, 0.1), "num_turns"] == 1  # gap == g merges
    assert s.loc[(RID, 0.1), "merge_rule"] == "merged when gap <= 0.1 s"
    assert s.loc[(RID, 0.0), "merge_rule"] == "merged when gap <= 0 s"
    occ, _ = occ_for([("speaker_1", 0, 90), ("speaker_1", 100, 200)])
    summ = C.speaker_summary(occ.reset_index(), {RID: "train"}, 0.0)
    assert set(summ["turn_merge_rule"]) == {"merged when gap <= 0 s"}
