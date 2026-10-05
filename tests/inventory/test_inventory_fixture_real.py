"""Inventory + audio QC on the shared fixture corpus and on the real CONVURL release.

Self-contained configs (no dependency on tests/conftest.py); outputs go to tmp_path only.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from convurl_audit.audio_qc import stage as qc_stage
from convurl_audit.common import io, paths, schemas
from convurl_audit.common.config import DEFAULT_CONFIG, REPO_ROOT, load_config
from convurl_audit.inventory import stage as inv_stage
from convurl_audit.inventory.audio_files import HashCache

FIXTURE_ROOT = REPO_ROOT / "tests" / "fixtures" / "fixture data" / "CONVURL"


@pytest.fixture
def a1_fixture_cfg(tmp_path):
    if not (FIXTURE_ROOT / "wav.zip").is_file():
        pytest.skip("fixture corpus not present")
    return load_config(DEFAULT_CONFIG, overrides={
        "data_root": str(FIXTURE_ROOT), "output_root": str(tmp_path), "run_name": "main",
        "metadata_dirs": [],
    }, use_local=False)


@pytest.fixture(scope="module")
def a1_real():
    cfg = load_config(DEFAULT_CONFIG, use_local=False)
    if not paths.wav_zip(cfg).is_file():
        pytest.skip("real CONVURL release not present")
    cache = HashCache(paths.intermediate_dir(cfg, "inventory") / "sha256_cache.json")  # read-only use
    rec, fl, rep, notes = inv_stage.build(cfg, None, cache)
    qrec, qfl, _ = qc_stage.build(cfg, rec, fl, None)
    return cfg, rec, fl, notes, qrec, qfl


def test_fixture_pipeline(a1_fixture_cfg):
    cfg = a1_fixture_cfg
    inv_stage.run(cfg, None)
    out = qc_stage.run(cfg, None)
    rec = io.read_table(out["recordings_base"], schemas.RECORDINGS_BASE).set_index("recording_id")
    fl = io.read_table(out["audio_qc_flags"], schemas.AUDIO_QC_FLAGS)
    assert sorted(rec.index) == ["synth(1)", "synth(2)", "synth(3)"]
    assert rec.loc["synth(1)", "split"] == "train" and rec.loc["synth(2)", "split"] == "dev"
    assert rec.loc["synth(3)", "split"] == "test"          # still inventoried
    assert pd.isna(rec.loc["synth(3)", "rttm_path"]) and pd.isna(rec.loc["synth(3)", "uem_path"])
    assert (rec["duration_sec"] == 10.0).all() and (rec["sample_rate"] == 8000).all()
    assert rec["zip_crc32_match"].all() and rec["header_frames_match"].all()
    by = fl.groupby("flag_type")["recording_id"].apply(lambda s: sorted(s.dropna())).to_dict()
    assert by["CLIPPING"] == ["synth(1)"]
    assert by["DIGITAL_SILENCE"] == ["synth(2)"]
    assert by["ID_SET_MISMATCH"] == ["synth(3)"]
    ds = fl[fl["flag_type"] == "DIGITAL_SILENCE"].iloc[0]
    assert json.loads(ds["details"])["duration_sec"] == pytest.approx(1.2, abs=0.01)
    assert ds["start_sec"] == pytest.approx(6.4, abs=0.01) and ds["end_sec"] == pytest.approx(7.6, abs=0.01)
    cl = fl[fl["flag_type"] == "CLIPPING"].iloc[0]
    assert cl["start_sec"] == pytest.approx(9.6, abs=0.01) and cl["end_sec"] == pytest.approx(9.9, abs=0.01)
    assert rec.loc["synth(1)", "audio_qc_status"] == "WARN"


@pytest.mark.real_data
def test_real_inventory(a1_real):
    cfg, rec, fl, notes, qrec, qfl = a1_real
    schemas.validate(rec, schemas.RECORDINGS_BASE)
    schemas.validate(fl, schemas.AUDIO_QC_FLAGS)
    assert len(rec) == 38
    assert set(rec["sample_rate"]) == {8000} and set(rec["channels"]) == {1}
    assert set(rec["sample_width_bytes"]) == {2} and set(rec["codec"]) == {"pcm_s16le"}
    total = rec["duration_sec"].sum()
    assert round(total / 3600, 2) == 24.26
    assert abs(total - 87336) < 10
    assert rec["zip_crc32_match"].sum() == 38 and rec["header_frames_match"].sum() == 38
    assert rec["split"].value_counts().to_dict() == {"train": 31, "dev": 3, "test": 4}
    assert sorted(rec.loc[rec.split == "dev", "recording_id"]) == ["politics(17)", "politics(18)", "scholar(16)"]
    assert sorted(rec.loc[rec.split == "test", "recording_id"]) == [
        "politics(19)", "politics(20)", "scholar(17)", "scholar(18)"]
    assert (rec["domain"] == "politics").sum() == 20 and (rec["domain"] == "scholar").sum() == 18
    types = fl["flag_type"].tolist()
    assert "ID_SET_MISMATCH" not in types and "MULTI_SPLIT_RECORDING" not in types
    assert "MISSING_AUDIO" not in types
    assert types.count("EMPTY_METADATA_DIR") == 1
    assert rec["transcript_path"].isna().all()
    assert rec["audio_path"].map(lambda p: not Path(p).is_absolute()).all()
    assert rec["sha256"].str.fullmatch(r"[0-9a-f]{64}").all()
    assert any("CONVURL.zip" in n for n in notes)
    scholar16 = rec.set_index("recording_id").loc["scholar(16)", "duration_sec"]
    assert 74 * 60 < scholar16 < 76 * 60


@pytest.mark.real_data
def test_real_audio_qc(a1_real):
    cfg, rec, fl, notes, qrec, qfl = a1_real
    schemas.validate(qrec, schemas.RECORDINGS_BASE)
    schemas.validate(qfl, schemas.AUDIO_QC_FLAGS)
    assert (qfl["flag_type"] == "TELEPHONE_BANDWIDTH_8K").sum() == 38
    assert qrec["peak_dbfs"].notna().all() and qrec["rms_dbfs"].notna().all()
    assert set(qrec["audio_qc_status"]) <= set(schemas.QC_STATUS)
