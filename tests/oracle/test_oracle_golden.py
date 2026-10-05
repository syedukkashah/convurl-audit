"""The independent oracle must reproduce CLAUDE.md §0 golden values on the real release.

If one of these fails, do NOT tune the oracle: report the discrepancy (CLAUDE.md may be wrong).
"""
from __future__ import annotations

import pytest

pytestmark = pytest.mark.real_data


def cs(sec: float) -> int:
    return int(round(sec * 100))


def test_inventory_and_splits(oracle_real):
    r = oracle_real
    assert r["num_recordings"] == 38
    assert r["splits"] == {"train": 31, "dev": 3, "test": 4}
    assert r["split_ids"]["dev"] == ["politics(17)", "politics(18)", "scholar(16)"]
    assert r["split_ids"]["test"] == ["politics(19)", "politics(20)", "scholar(17)", "scholar(18)"]
    assert r["id_sets_equal"] is True
    assert r["recording_in_multiple_splits"] == []
    ids = list(r["speaker_count"])
    assert sum(i.startswith("politics(") for i in ids) == 20
    assert sum(i.startswith("scholar(") for i in ids) == 18


def test_audio_format(oracle_real):
    assert oracle_real["audio_formats"] == [(8000, 1, 2)] or oracle_real["audio_formats"] == [[8000, 1, 2]]
    assert oracle_real["total_wav_hours"] == pytest.approx(24.26, abs=0.005)


def test_segment_structure(oracle_real):
    r = oracle_real
    assert r["num_segments"] == 9573
    assert r["rttm_decimal_places"] == {"2": 19146}  # every start and duration has exactly 2 decimals
    assert r["rttm_bad_field_count"] == 0
    d = r["segment_duration_cs"]
    assert (d["min"], d["median"], d["max"]) == (3, 287.0, 31085)
    assert d["n_lt_0_25"] == 15
    assert d["n_le_0"] == 0
    assert r["duplicate_rows"] == 0
    assert r["self_overlap_pairs"] == 0


def test_overlap_convention(oracle_real):
    r = oracle_real
    assert r["identical_group_sizes"] == {"2": 2173, "3": 105}
    assert r["partial_overlap_pairs"] == 0
    assert r["segments_fully_overlapped"] == 4661
    assert set(r["segment_overlap_fraction"]) == {"0", "1"}  # every segment overlap fraction is 0 or 1


def test_overlap_totals(oracle_real):
    f = oracle_real["full_scope_cs"]
    assert f["speech_union_cs"] == cs(84604.57)
    assert f["overlap_cs"] == cs(6358.35)
    assert round(100 * oracle_real["overlap_ratio_speech"], 2) == 7.52
    assert f["exactly_2_cs"] == cs(5936.35)
    assert f["exactly_3_cs"] == cs(422.00)
    assert f["exactly_4+_cs"] == 0
    assert oracle_real["pairwise_total_cs"] == cs(7202.35)


def test_speaker_exposure_sums(oracle_real):
    r = oracle_real
    assert r["sum_speaker_total_cs"] == cs(91384.92)
    assert r["sum_speaker_clean_cs"] == cs(78246.22)
    assert r["sum_speaker_overlap_cs"] == cs(13138.70)
    assert r["sum_speaker_clean_cs"] + r["sum_speaker_overlap_cs"] == r["sum_speaker_total_cs"]


def test_per_recording_overlap_ratio_range(oracle_real):
    lo, hi = oracle_real["overlap_ratio_min"], oracle_real["overlap_ratio_max"]
    assert lo["recording_id"] == "scholar(11)" and round(100 * lo["ratio"], 2) == 0.42
    assert hi["recording_id"] == "scholar(1)" and round(100 * hi["ratio"], 2) == 19.17


def test_uem_relations(oracle_real):
    assert oracle_real["rttm_beyond_uem_count"] == 33
    for rid, rec in oracle_real["per_recording"].items():
        assert rec["row"]["uem_start_sec"] == 0.0, rid


def test_tails_and_gaps(oracle_real):
    tails = dict((k, v) for k, v in oracle_real["tails_sec_top"])
    assert round(tails["scholar(4)"], 1) == 370.1
    assert round(tails["scholar(18)"], 1) == 77.0
    top_tails = [k for k, _ in oracle_real["tails_sec_top"][:2]]
    assert top_tails == ["scholar(4)", "scholar(18)"]
    gaps = oracle_real["largest_internal_gaps_sec_top"]
    assert [k for k, _ in gaps[:2]] == ["scholar(17)", "politics(6)"]
    assert round(gaps[0][1], 1) == 37.8 and round(gaps[1][1], 1) == 25.8


def test_speakers(oracle_real):
    sc = oracle_real["speaker_count"]
    assert min(sc.values()) == 4 and max(sc.values()) == 16
    assert sc["scholar(2)"] == 16
    assert [k for k, v in sc.items() if v == 16] == ["scholar(2)"]
    assert oracle_real["speaker_labels_contiguous_all"] is True


def test_uem_scope_consistency(oracle_real):
    full, uem = oracle_real["full_scope_cs"], oracle_real["uem_scope_cs"]
    assert uem["speech_union_cs"] <= full["speech_union_cs"]
    assert uem["overlap_cs"] <= full["overlap_cs"]
