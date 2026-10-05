"""Reporting on the real corpus: measured findings == CLAUDE.md §0 golden values, determinism,
and the human path with SIMULATED reviews (all in tmp dirs; the main outputs are never touched)."""
from __future__ import annotations

import shutil

import numpy as np
import pandas as pd
import pytest
from review_synth import queue_internal, write_scenario

from convurl_audit.common import io, paths
from convurl_audit.common import schemas as S
from convurl_audit.common.config import load_config
from convurl_audit.reporting import stage as rep_stage
from convurl_audit.review_import import stage as ri_stage

pytestmark = pytest.mark.real_data
UPSTREAM = ("audio_qc", "annotations", "overlap", "speakers")


def _prepared(tmp, real_cfg):
    src = paths.intermediate_dir(real_cfg, "x").parent
    if not all((src / s / "run_manifest.json").exists() for s in UPSTREAM):
        pytest.skip("main-run upstream stages not built (run inventory..speakers first)")
    cfg = load_config(overrides={"output_root": str(tmp), "run_name": "main"})
    for s in UPSTREAM:
        shutil.copytree(src / s, paths.intermediate_dir(cfg, s))
    return cfg


def _golden(meas: pd.DataFrame) -> dict:
    return dict(zip(meas["metric"], meas["value"]))


def test_measured_matches_claude_md(real_cfg, tmp_path):
    cfg = _prepared(tmp_path, real_cfg)
    out = rep_stage.run(cfg, None)
    m = _golden(pd.read_csv(out["measured_findings"], dtype={"value": str}))
    f = lambda k: float(m[k])  # noqa: E731
    # §0 Recordings / audio
    assert f("num_recordings") == 38 and f("num_recordings_politics") == 20 and f("num_recordings_scholar") == 18
    assert (f("num_recordings_train"), f("num_recordings_dev"), f("num_recordings_test")) == (31, 3, 4)
    assert f("total_audio_hours") == 24.26 and m["sample_rates_hz"] == "8000" and f("num_mono_recordings") == 38
    assert f("num_zip_crc32_match") == 38 and f("num_transcripts") == 0
    assert 74 < f("recording_duration_max_minutes") < 76  # scholar(16) ~75 min
    # §0 RTTM
    assert f("num_segments") == 9573 and f("segment_duration_min_sec") == 0.03
    assert f("segment_duration_median_sec") == 2.87 and f("segment_duration_max_sec") == 310.85
    assert f("num_segments_lt_0.25s") == 15 and f("num_segments_le_0_or_negative") == 0
    assert (f("speakers_per_recording_min"), f("speakers_per_recording_max")) == (4, 16)
    # §0 overlap convention + totals
    assert f("identical_interval_groups_2spk") == 2173 and f("identical_interval_groups_3spk") == 105
    assert f("partial_cross_speaker_overlaps") == 0
    assert f("speech_union_sec_FULL") == 84604.57 and f("overlap_sec_FULL") == 6358.35
    assert f("overlap_pct_of_speech_FULL") == 7.52 and f("overlap_3spk_sec_FULL") == 422.0
    assert f("overlap_4plus_sec_FULL") == 0 and f("max_simultaneous_speakers") == 3
    assert f("per_recording_overlap_pct_min") == 0.42 and f("per_recording_overlap_pct_max") == 19.17
    # §0 UEM / unannotated audio
    assert f("uem_start_nonzero") == 0 and f("recordings_rttm_beyond_uem") == 33
    assert float(m["rttm_beyond_uem_range_sec_politics"].split("-")[1]) <= 1.0
    # §0 says scholar overshoot 8-24 s; measured max 23.56 s, but scholar(7) overshoots only 0.82 s
    assert float(m["rttm_beyond_uem_range_sec_scholar"].split("-")[1]) <= 24
    lo, hi = (float(x) for x in m["uem_end_before_wav_end_range_sec_scholar"].split("-"))
    assert 1 <= lo and hi <= 24
    assert round(f("unannotated_tail_sec[scholar(4)]"), 1) == 370.1 and round(f("unannotated_tail_sec[scholar(18)]"), 1) == 77.0
    assert round(f("largest_internal_gap_sec[scholar(17)]"), 1) == 37.8 and round(f("largest_internal_gap_sec[politics(6)]"), 1) == 25.8
    # outputs present, observed pending
    for name in ("recordings", "segments", "annotation_flags", "speaker_occurrences", "overlap_events",
                 "pairwise_overlap", "manual_audit_findings"):
        assert (paths.tables_dir(cfg) / f"{name}.parquet").exists()
    rec = io.read_table(paths.tables_dir(cfg) / "recordings.parquet", S.RECORDINGS)
    assert rec["speech_duration_sec"].sum() == pytest.approx(84604.57) and rec["manual_quality_category"].isna().all()
    obs = pd.read_csv(out["observed_findings"])
    assert (obs["data_status"] == "NO_REVIEWS").all()
    assert "Pending - human review not yet done" in out["audit_summary"].read_text(encoding="utf-8")
    assert len(list(paths.figures_dir(cfg).glob("*.png"))) == 8


def test_reporting_deterministic(real_cfg, tmp_path):
    from PIL import Image  # matplotlib dependency
    cfg = _prepared(tmp_path, real_cfg)
    a = rep_stage.run(cfg, None)
    snap = {k: p.read_bytes() for k, p in a.items()}
    pix = {k: np.asarray(Image.open(p)) for k, p in a.items() if p.suffix == ".png"}
    b = rep_stage.run(cfg, None)
    for k, p in b.items():
        if p.suffix == ".png":
            assert np.array_equal(np.asarray(Image.open(p)), pix[k]), k
        else:
            assert p.read_bytes() == snap[k], k


def test_simulated_human_path(real_cfg, tmp_path):
    cfg = _prepared(tmp_path, real_cfg)
    qi = queue_internal()
    io.write_table(qi, paths.ensure(paths.intermediate_dir(cfg, "sampling")) / "queue_internal.parquet", S.QUEUE_INTERNAL)
    rd = paths.handoff_dir(cfg) / "review_data"
    write_scenario(rd)
    (rd / "SIMULATED").write_text("synthetic test data\n", encoding="utf-8")
    ri_stage.run(cfg, None)
    out = rep_stage.run(cfg, None)
    obs = pd.read_csv(out["observed_findings"])
    assert (obs["data_status"] == "SIMULATED").all()
    text = out["audit_summary"].read_text(encoding="utf-8")
    assert "SIMULATED REVIEW DATA" in text and "Pending - human review" not in text
    rec = io.read_table(out["recordings"], S.RECORDINGS)
    assert rec.set_index("recording_id").loc["politics(1)", "manual_quality_category"] == "DIFFICULT"
    assert len(io.read_table(out["manual_audit_findings"], S.MANUAL_AUDIT_FINDINGS)) == 9
