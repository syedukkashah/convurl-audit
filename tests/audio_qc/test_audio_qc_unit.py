from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "inventory"))
from a1_synth import make_corpus, tone, write_wav  # noqa: E402

from convurl_audit.audio_qc import stage as qc_stage  # noqa: E402
from convurl_audit.audio_qc.metrics import compute_metrics  # noqa: E402
from convurl_audit.common import io, paths, schemas  # noqa: E402
from convurl_audit.inventory import stage as inv_stage  # noqa: E402


def _ref_longest_zero_run(x):
    best = cur = 0
    best_start = start = None
    for i, v in enumerate(x):
        if v == 0:
            if cur == 0:
                start = i
            cur += 1
            if cur > best:
                best, best_start = cur, start
        else:
            cur = 0
    return best, best_start


@pytest.mark.parametrize("chunk", [1, 7, 100, 999, 1000, 1001, 4000, 1 << 20])
def test_silence_run_across_chunk_boundaries(tmp_path, chunk):
    x = tone(2.0, seed=5)
    x[x == 0] = 1
    x[950:2600] = 0       # spans several 1000-frame chunk boundaries
    x[3000:3100] = 0      # shorter run
    x[-50:] = 0           # run touching end of file
    p = write_wav(tmp_path / "s.wav", x)
    m = compute_metrics(p, chunk_frames=chunk)
    assert m["longest_digital_silence_sec"] == pytest.approx(1650 / 8000)
    assert m["silence_start_sec"] == pytest.approx(950 / 8000)
    assert m["silence_end_sec"] == pytest.approx(2600 / 8000)
    assert m["frames_read"] == len(x)


def test_silence_exact_chunk_aligned_and_random(tmp_path):
    rng = np.random.default_rng(0)
    for trial in range(20):
        x = rng.integers(-3, 4, size=5000).astype(np.int16)
        for _ in range(rng.integers(1, 5)):
            a = int(rng.integers(0, 5000))
            x[a:a + int(rng.integers(1, 1500))] = 0
        p = write_wav(tmp_path / f"r{trial}.wav", x)
        best, start = _ref_longest_zero_run(x)
        for chunk in (1, 500, 1000, 1234):
            m = compute_metrics(p, chunk_frames=chunk)
            assert round(m["longest_digital_silence_sec"] * 8000) == best
            assert round(m["silence_start_sec"] * 8000) == start


def test_all_zero_file(tmp_path):
    p = write_wav(tmp_path / "z.wav", np.zeros(8000, dtype=np.int16))
    m = compute_metrics(p, chunk_frames=300)
    assert m["longest_digital_silence_sec"] == 1.0 and m["peak_dbfs"] == float("-inf")
    assert m["rms_dbfs"] == float("-inf") and m["clip_fraction"] == 0.0


def test_clipping_and_levels(tmp_path):
    x = tone(2.0, amp=1000, seed=6)
    x[8000:8100] = 32767
    x[8100:8200] = -32768
    p = write_wav(tmp_path / "c.wav", x)
    m = compute_metrics(p, chunk_frames=777, clip_abs=32767)
    assert m["clipped_samples"] == 200
    assert m["clip_fraction"] == pytest.approx(200 / 16000)
    assert m["first_clip_sec"] == pytest.approx(1.0) and m["last_clip_sec"] == pytest.approx(8200 / 8000)
    assert m["peak_dbfs"] == pytest.approx(0.0, abs=1e-9)
    ref_rms = 10 * np.log10(np.mean(x.astype(float) ** 2) / 32768 ** 2)
    assert m["rms_dbfs"] == pytest.approx(ref_rms, abs=1e-9)
    assert m["dc_offset"] == pytest.approx(x.astype(float).mean() / 32768, abs=1e-12)


def test_qc_flags_thresholds():
    cfg_qc = {"clip_frac_flag": 0.001, "clip_abs": 32767, "low_rms_dbfs": -40.0, "dc_offset_flag": 0.01,
              "digital_silence_min_sec": 1.0}
    m = {"sample_rate": 8000, "clip_fraction": 0.01, "clipped_samples": 80, "first_clip_sec": 1.0,
         "last_clip_sec": 1.01, "rms_dbfs": -50.0, "dc_offset": 0.02, "longest_digital_silence_sec": 1.2,
         "silence_start_sec": 6.4, "silence_end_sec": 7.6}
    fl = qc_stage.qc_flags("x(1)", m, cfg_qc)
    types = {f["flag_type"]: f for f in fl}
    assert set(types) == {"TELEPHONE_BANDWIDTH_8K", "CLIPPING", "LOW_RMS", "DC_OFFSET", "DIGITAL_SILENCE"}
    assert types["DIGITAL_SILENCE"]["start_sec"] == 6.4 and types["DIGITAL_SILENCE"]["end_sec"] == 7.6
    assert types["TELEPHONE_BANDWIDTH_8K"]["severity"] == "INFO"
    m2 = dict(m, sample_rate=16000, clip_fraction=0.0, rms_dbfs=-20.0, dc_offset=0.0,
              longest_digital_silence_sec=0.5)
    assert qc_stage.qc_flags("x(1)", m2, cfg_qc) == []


def test_status_of():
    assert qc_stage.status_of(["INFO", "LOW"]) == "PASS"
    assert qc_stage.status_of(["INFO", "MEDIUM"]) == "WARN"
    assert qc_stage.status_of(["MEDIUM", "HIGH"]) == "FAIL"
    assert qc_stage.status_of([]) == "PASS"


def test_stage_end_to_end(tmp_path):
    clipped = tone(3.0, seed=7)
    clipped[16000:16400] = 32767                 # 0.1 s full scale -> CLIPPING (MEDIUM)
    clipped[16400:16800] = -32768                # symmetric, so no DC offset
    silent = tone(5.0, seed=8)
    silent[silent == 0] = 1
    silent[8000:20000] = 0                       # 1.5 s digital zeros across chunks of 1000
    cfg, _ = make_corpus(tmp_path, corrupt_zip_for="politics(3)",
                         extra_audio={"politics(1)": clipped, "scholar(2)": silent})
    inv_stage.run(cfg, None)
    out = qc_stage.run(cfg, None)
    rec = io.read_table(out["recordings_base"], schemas.RECORDINGS_BASE).set_index("recording_id")
    fl = io.read_table(out["audio_qc_flags"], schemas.AUDIO_QC_FLAGS)

    assert rec.loc["politics(1)", "audio_qc_status"] == "WARN"
    assert rec.loc["politics(1)", "audio_qc_flags"] == ["CLIPPING", "TELEPHONE_BANDWIDTH_8K"]
    assert rec.loc["scholar(2)", "audio_qc_status"] == "PASS"
    assert rec.loc["scholar(2)", "longest_digital_silence_sec"] == pytest.approx(1.5)
    # politics(3): zip CRC mismatch (HIGH) -> FAIL; its ID_SET_MISMATCH does not enter audio flags
    assert rec.loc["politics(3)", "audio_qc_status"] == "FAIL"
    assert "ID_SET_MISMATCH" not in rec.loc["politics(3)", "audio_qc_flags"]
    assert "ZIP_CRC_MISMATCH" in rec.loc["politics(3)", "audio_qc_flags"]

    ds = fl[fl["flag_type"] == "DIGITAL_SILENCE"]
    assert ds["recording_id"].tolist() == ["scholar(2)"]
    assert ds["start_sec"].iloc[0] == pytest.approx(1.0) and ds["end_sec"].iloc[0] == pytest.approx(2.5)
    assert set(fl["source"]) == {"inventory", "audio_qc"}
    assert (fl["flag_type"] == "ID_SET_MISMATCH").sum() == 1      # inventory flags carried through
    assert (fl["flag_type"] == "TELEPHONE_BANDWIDTH_8K").sum() == 3
    assert rec["peak_dbfs"].notna().all()

    # reproducible
    h1 = io.frame_content_hash(io.read_table(out["recordings_base"]))
    h1f = io.frame_content_hash(io.read_table(out["audio_qc_flags"]))
    inv_stage.run(cfg, None)
    out2 = qc_stage.run(cfg, None)
    assert io.frame_content_hash(io.read_table(out2["recordings_base"])) == h1
    assert io.frame_content_hash(io.read_table(out2["audio_qc_flags"])) == h1f
    assert (paths.intermediate_dir(cfg, "audio_qc") / "run_manifest.json").is_file()


def test_stage_subset(tmp_path):
    cfg, _ = make_corpus(tmp_path)
    inv_stage.run(cfg, None)
    out = qc_stage.run(cfg, ["scholar(2)"])
    rec = io.read_table(out["recordings_base"], schemas.RECORDINGS_BASE)
    assert rec["recording_id"].tolist() == ["scholar(2)"]
