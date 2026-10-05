"""Stage-level tests: synthetic fixture corpus end-to-end, and real-data golden values (CLAUDE.md §0)."""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import pandas as pd
import pytest

from convurl_audit.annotations import stage
from convurl_audit.annotations.checks import UEM_TABLE
from convurl_audit.common import io, paths
from convurl_audit.common import schemas as S
from convurl_audit.common.config import REPO_ROOT, load_config

FIXTURE_ROOT = REPO_ROOT / "tests" / "fixtures" / "fixture data" / "CONVURL"
# Thresholds consistent with the hand-computed fixture expectations; used only if conftest's
# fixture_cfg is not available.
FIXTURE_ANN = {"short_segment_sec": 0.25, "long_gap_sec": 0.8, "unannotated_tail_sec": 0.55,
               "uem_tol_sec": 1.0, "out_of_bounds_tol_sec": 0.5}


@pytest.fixture
def fx_cfg(request, tmp_path):
    try:
        return request.getfixturevalue("fixture_cfg")
    except pytest.FixtureLookupError:
        pass
    if not FIXTURE_ROOT.exists():
        pytest.skip("fixture corpus not generated")
    return load_config(overrides={"data_root": str(FIXTURE_ROOT), "output_root": str(tmp_path),
                                  "annotations": FIXTURE_ANN}, use_local=False)


def _outputs(cfg, ids=None):
    out = stage.run(cfg, ids)
    return {k: io.read_table(p) for k, p in out.items()}, out


def _flag_counter(flags, rec):
    return Counter(flags.loc[flags.recording_id == rec, "flag_type"])


def test_fixture_corpus(fx_cfg):
    t, out = _outputs(fx_cfg)
    seg, fl, summ = t["segments"], t["annotation_flags"], t["annotation_recording_summary"]
    S.validate(seg, S.SEGMENTS)
    S.validate(fl, S.ANNOTATION_FLAGS)
    S.validate(summ, S.ANNOTATION_RECORDING_SUMMARY)
    S.validate(t["uem"], UEM_TABLE)
    assert (paths.intermediate_dir(fx_cfg, "annotations") / "run_manifest.json").exists()

    s1 = seg[seg.recording_id == "synth(1)"]
    assert len(s1) == 10 and s1.structurally_valid.all()
    assert _flag_counter(fl, "synth(1)") == Counter(
        {"SHORT_SEGMENT": 1, "LONG_INTERNAL_GAP": 1, "IDENTICAL_INTERVAL_OVERLAP_CONVENTION": 1})
    groups = s1.dropna(subset=["exact_dup_group_id"]).groupby("exact_dup_group_id").size()
    assert sorted(groups.tolist()) == [2, 3]

    s2 = seg[seg.recording_id == "synth(2)"]
    assert len(s2) == 12
    assert sorted(s2.loc[s2.structurally_valid, "rttm_line"].tolist()) == [1, 2, 3, 4, 5, 6, 11]
    c2 = _flag_counter(fl, "synth(2)")
    assert c2 == Counter({t_: 1 for t_ in (
        "SAME_SPEAKER_SELF_OVERLAP", "DUPLICATE_ROW", "ZERO_DURATION", "NEGATIVE_START", "OUT_OF_BOUNDS",
        "TIMESTAMP_PRECISION", "RTTM_BEYOND_UEM", "UEM_SHORTER_THAN_AUDIO", "UNANNOTATED_TAIL",
        "LONG_INTERNAL_GAP")})
    f2 = fl[fl.recording_id == "synth(2)"].set_index("flag_type")
    assert f2.loc["OUT_OF_BOUNDS", "severity"] == "HIGH"
    assert f2.loc["RTTM_BEYOND_UEM", "severity"] == "LOW"
    assert json.loads(f2.loc["RTTM_BEYOND_UEM", "details"])["overshoot_sec"] == pytest.approx(0.50)
    assert json.loads(f2.loc["UNANNOTATED_TAIL", "details"])["tail_sec"] == pytest.approx(0.60)
    assert (f2.loc["LONG_INTERNAL_GAP", "start_sec"], f2.loc["LONG_INTERNAL_GAP", "end_sec"]) == (6.0, 8.5)
    prec = s2[s2.rttm_line == 12].iloc[0]
    assert (prec.start_cs, prec.duration_cs) == (700, 51)  # 0.505 lenient-rounded half-up

    assert _flag_counter(fl, "synth(3)") == Counter({"MISSING_RTTM": 1, "MISSING_UEM": 1})
    assert summ.set_index("recording_id").loc["synth(3)", "num_segments"] == 0

    # idempotent: second run gives identical content
    t2, _ = _outputs(fx_cfg)
    for k in t:
        assert io.frame_content_hash(t[k]) == io.frame_content_hash(t2[k]), k


def test_fixture_subset(fx_cfg):
    t, _ = _outputs(fx_cfg, ["synth(2)"])
    assert set(t["segments"].recording_id) == {"synth(2)"}
    assert set(t["annotation_recording_summary"].recording_id) == {"synth(2)"}


# ------------------------------------------------------------------ real data


@pytest.fixture(scope="module")
def real_tables(tmp_path_factory):
    cfg = load_config()
    if not paths.split_file(cfg, "rttm", "train").exists():
        pytest.skip("original CONVURL release not on disk")
    res, _ = stage.compute(cfg, None)
    return res


@pytest.mark.real_data
def test_real_golden(real_tables):
    seg, fl, summ = real_tables.segments, real_tables.flags, real_tables.summary
    S.validate(seg, S.SEGMENTS)
    S.validate(fl, S.ANNOTATION_FLAGS)
    S.validate(summ, S.ANNOTATION_RECORDING_SUMMARY)
    S.validate(real_tables.uem, UEM_TABLE)

    assert len(seg) == 9573 and seg.structurally_valid.all()
    assert seg.duration_sec.min() == 0.03 and seg.duration_sec.median() == 2.87 and seg.duration_sec.max() == 310.85
    c = Counter(fl.flag_type)
    assert c["SHORT_SEGMENT"] == 15
    for t_ in ("DUPLICATE_ROW", "SAME_SPEAKER_SELF_OVERLAP", "NEGATIVE_START", "ZERO_DURATION",
               "TIMESTAMP_PRECISION", "MALFORMED_LINE", "MISSING_RTTM", "MISSING_UEM", "MISSING_SPEAKER_ID"):
        assert c[t_] == 0, t_
    sizes = seg.dropna(subset=["exact_dup_group_id"]).groupby("exact_dup_group_id").size().value_counts().to_dict()
    assert sizes == {2: 2173, 3: 105}
    assert fl.loc[fl.flag_type == "RTTM_BEYOND_UEM", "recording_id"].nunique() == 33

    tail = fl[fl.flag_type == "UNANNOTATED_TAIL"].set_index("recording_id")
    assert sorted(tail.index) == ["scholar(18)", "scholar(4)"]
    s = summ.set_index("recording_id")
    assert round(s.loc["scholar(4)", "tail_unannotated_sec"], 1) == 370.1
    assert round(s.loc["scholar(18)", "tail_unannotated_sec"], 1) == 77.0
    gaps = s.largest_internal_gap_sec.sort_values(ascending=False)
    assert gaps.index[:2].tolist() == ["scholar(17)", "politics(6)"]
    assert round(gaps.iloc[0], 1) == 37.8 and round(gaps.iloc[1], 1) == 25.8

    assert s.speaker_count.min() == 4 and s.speaker_count.max() == 16 and s.loc["scholar(2)", "speaker_count"] == 16
    for rid, g in seg.groupby("recording_id"):
        labels = set(g.speaker_local_id)
        assert labels == {f"speaker_{i}" for i in range(1, len(labels) + 1)}, rid

    conv = set(fl.loc[fl.flag_type == "IDENTICAL_INTERVAL_OVERLAP_CONVENTION", "recording_id"])
    with_overlap = set(s.index[s.overlap_cross_speaker_sec > 0])
    assert conv == with_overlap and len(conv) == 38
    assert s.overlap_cross_speaker_sec.sum() == pytest.approx(6358.35)
    assert seg.groupby("recording_id").split.first().value_counts().to_dict() == {"train": 31, "test": 4, "dev": 3}
