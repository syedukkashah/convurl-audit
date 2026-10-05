"""Unit tests of the QA oracle itself on hand-computed cases."""
from __future__ import annotations

import pytest

import bitmap_oracle as O


def test_to_cs_exact():
    assert O.to_cs("0.01") == 1
    assert O.to_cs("86.65") == 8665
    assert O.to_cs("2574") == 257400
    assert O.to_cs("4474.2") == 447420
    assert O.to_cs("0.1") + O.to_cs("0.2") == O.to_cs("0.3")  # no float drift
    with pytest.raises(O.OracleParseError):
        O.to_cs("1.005")
    with pytest.raises(O.OracleParseError):
        O.to_cs("abc")


def test_parse_rttm_crlf_and_tokens():
    text = ("SPEAKER r(1) 1 0.01 86.65 <NA> <NA> speaker_1 <NA> <NA>\r\n"
            "SPEAKER r(1) 1 88.49   57.40 <NA> <NA> speaker_2 <NA> <NA>")
    segs, st = O.parse_rttm_text(text, "dev")
    assert [(s.speaker, s.start, s.end, s.line) for s in segs] == [
        ("speaker_1", 1, 8666, 1), ("speaker_2", 8849, 14589, 2)]
    assert st["crlf_lines"] == 1 and st["decimals"] == {2: 4}


def test_parse_uem_no_trailing_newline_mixed_eol():
    u = O.parse_uem_text("a(1) 1 0.00 2574\r\nb(2) 1 0.00 4474.2")
    assert u == {"a(1)": (0, 257400), "b(2)": (0, 447420)}


def test_touching_segments_are_not_overlap_and_merge_into_one_turn():
    r = O.analyse([("A", 0, 100), ("A", 100, 200), ("B", 200, 300)])
    assert r.overlap_cs == 0 and r.speech_union_cs == 300
    assert r.speaker_turns["A"] == [(0, 200)]
    assert r.events == [] and r.pairwise_cs == {}


def test_cross_speaker_touching_no_overlap():
    r = O.analyse([("A", 0, 100), ("B", 100, 200)])
    assert r.overlap_cs == 0 and r.speaker_co_speakers == {"A": [], "B": []}


def test_containment():
    r = O.analyse([("A", 0, 1000), ("B", 200, 300)])
    assert r.speech_union_cs == 1000 and r.overlap_cs == 100
    assert r.speaker_clean_cs == {"A": 900, "B": 0}
    assert r.speaker_overlap_cs == {"A": 100, "B": 100}
    assert r.pairwise_cs == {("A", "B"): 100}
    assert len(r.events) == 1 and r.events[0]["start"] == 200 and r.events[0]["end"] == 300
    assert r.speaker_turns["A"] == [(0, 1000)]


def test_identical_triplet_counts_three_pairs():
    r = O.analyse([("speaker_1", 10, 60), ("speaker_2", 10, 60), ("speaker_3", 10, 60)])
    assert r.overlap_cs == 50 and r.exactly_cs[3] == 50 and r.exactly_cs[2] == 0
    assert sum(r.pairwise_cs.values()) == 150
    assert sum(r.speaker_overlap_cs.values()) == 150
    assert r.events[0]["max_count"] == 3 and r.events[0]["speakers"] == ["speaker_1", "speaker_2", "speaker_3"]
    st = O.structural([("speaker_1", 10, 60), ("speaker_2", 10, 60), ("speaker_3", 10, 60)])
    assert st["identical_group_sizes"] == {"3": 1} and st["partial_overlap_pairs"] == 0


def test_self_overlap_counted_once():
    r = O.analyse([("A", 0, 100), ("A", 50, 150), ("B", 120, 130)])
    assert r.speaker_total_cs["A"] == 150
    assert r.self_overlap_cs["A"] == 50
    assert r.overlap_cs == 10  # self-overlap is NOT cross-speaker overlap
    assert r.speaker_clean_cs["A"] + r.speaker_overlap_cs["A"] == r.speaker_total_cs["A"]
    st = O.structural([("A", 0, 100), ("A", 50, 150), ("B", 120, 130)])
    assert st["self_overlap_pairs"] == 1 and st["partial_overlap_pairs"] == 1


def test_event_merging_across_changing_speaker_sets():
    # A+B on [100,200), A+B+C on [200,250), A+C on [250,300) -> one event [100,300)
    r = O.analyse([("A", 0, 400), ("B", 100, 250), ("C", 200, 300)])
    assert len(r.events) == 1
    ev = r.events[0]
    assert (ev["start"], ev["end"], ev["max_count"], ev["min_count"]) == (100, 300, 3, 2)
    assert r.exactly_cs == {1: 200, 2: 150, 3: 50, "4+": 0}
    assert r.pairwise_cs == {("A", "B"): 150, ("A", "C"): 100, ("B", "C"): 50}
    assert r.pairwise_events == {("A", "B"): 1, ("A", "C"): 1, ("B", "C"): 1}


def test_adjacent_identical_groups_form_one_event():
    r = O.analyse([("A", 0, 100), ("B", 0, 100), ("A", 100, 200), ("C", 100, 200)])
    assert len(r.events) == 1 and r.events[0]["dur"] == 200
    assert r.speaker_overlap_events == {"A": 1, "B": 1, "C": 1}


def test_bins_half_open():
    assert [O.bin_of(x) for x in (0, 24, 25, 49, 50, 99, 100, 199, 200, 499, 500, 10_000)] == [
        0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5]


def test_uem_clip():
    r = O.analyse([("A", 0, 300), ("B", 250, 400)], clip=(0, 280))
    assert r.speech_union_cs == 280 and r.overlap_cs == 30
    r2 = O.analyse([("A", 0, 300), ("B", 350, 400)], clip=(0, 280))
    assert r2.speaker_total_cs == {"A": 280}


def test_internal_gap():
    r = O.analyse([("A", 100, 200), ("B", 500, 600), ("A", 650, 700)])
    assert r.first_start == 100 and r.last_end == 700
    assert r.largest_internal_gap_cs == 300 and r.internal_gaps == [(200, 500), (600, 650)]


def test_segment_overlap_fraction():
    segs = [("A", 0, 100), ("B", 0, 100), ("A", 100, 300), ("B", 250, 300)]
    assert O.segment_overlap_cs(segs) == [100, 100, 50, 50]


def test_structural_labels():
    st = O.structural([("speaker_1", 0, 1), ("speaker_3", 0, 1)])
    assert st["labels_contiguous"] is False
    st = O.structural([("speaker_2", 0, 1), ("speaker_1", 5, 6)])
    assert st["labels_contiguous"] is True
    st = O.structural([("speaker_1", 0, 10), ("speaker_1", 0, 10)])
    assert st["duplicate_rows"] == 1 and st["identical_group_sizes"] == {}


def test_empty():
    r = O.analyse([])
    assert r.speech_union_cs == 0 and r.events == [] and r.first_start is None
