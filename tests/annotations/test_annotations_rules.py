"""Unit tests for every A2 parsing / structural-QC rule, on in-test synthetic text."""
from __future__ import annotations

import json
from fractions import Fraction

import pytest

from convurl_audit.annotations.checks import (
    Thresholds, analyze, multi_speaker_intervals, subtract, union,
)
from convurl_audit.annotations.parse import parse_lst_text, parse_rttm_text, parse_uem_text
from convurl_audit.common import schemas as S

TH = Thresholds.from_mapping({"short_segment_sec": 0.25, "long_gap_sec": 20.0, "unannotated_tail_sec": 30.0,
                              "uem_tol_sec": 1.0, "out_of_bounds_tol_sec": 0.5})
REC = "rec(1)"


def L(start, dur, spk="speaker_1", rec=REC):
    return f"SPEAKER {rec} 1 {start} {dur} <NA> <NA> {spk} <NA> <NA>"


def run(lines, uem="0.00 1000", audio=None, known=None, sep="\r\n", rec=REC):
    rttm = parse_rttm_text(sep.join(lines), "train", "x.rttm")
    uems = parse_uem_text(f"{rec} 1 {uem}" if uem else "", "train", "x.uem")
    res = analyze(rttm, uems, known if known is not None else {rec: "train"}, {rec: audio}, TH)
    S.validate(res.segments, S.SEGMENTS)
    S.validate(res.flags, S.ANNOTATION_FLAGS)
    S.validate(res.summary, S.ANNOTATION_RECORDING_SUMMARY)
    return res


def types(res):
    return sorted(res.flags["flag_type"].tolist())


def flags_of(res, t):
    return res.flags[res.flags.flag_type == t].reset_index(drop=True)


# ------------------------------------------------------------------ parsing


def test_line_endings_and_no_trailing_newline():
    text = L("0.00", "1.00") + "\r\n" + L("1.00", "1.00") + "\n" + L("2.00", "1.00")  # CRLF, LF, no EOL
    recs = parse_rttm_text(text, "dev", "a.rttm")
    assert [r.line for r in recs] == [1, 2, 3]
    assert all(r.kept and not r.issues for r in recs)
    assert [r.end_cs for r in recs] == [100, 200, 300]


def test_blank_lines_skipped_but_counted():
    recs = parse_rttm_text(L("0.00", "1.00") + "\n\n" + L("1.00", "1.00") + "\n", "dev", "a.rttm")
    assert [r.line for r in recs] == [1, 3]


def test_real_line_shape_and_ids_with_parentheses():
    r = parse_rttm_text("SPEAKER politics(17) 1 0.01 86.65 <NA> <NA> speaker_1 <NA> <NA>", "dev", "a")[0]
    assert (r.recording_id, r.speaker, r.start_cs, r.dur_cs, r.end_cs) == ("politics(17)", "speaker_1", 1, 8665, 8666)


def test_uem_and_lst_parsing_mixed_endings():
    u = parse_uem_text("politics(17) 1 0.00 2574\nscholar(16) 1 0.00 4474.2", "dev", "a.uem")
    assert [(x.recording_id, x.start_cs, x.end_cs) for x in u] == [("politics(17)", 0, 257400), ("scholar(16)", 0, 447420)]
    assert parse_lst_text("politics(17)\r\npolitics(18)\nscholar(16)") == ["politics(17)", "politics(18)", "scholar(16)"]


def test_uem_malformed():
    u = parse_uem_text("r(1) 1 0.00", "dev", "a.uem")[0]
    assert not u.usable and u.issues[0].flag_type == "MALFORMED_LINE"


# ------------------------------------------------------------------ per-row rules


def test_clean_rows_valid_and_ids():
    res = run([L("0.00", "1.00"), L("1.00", "2.00", "speaker_2")])
    seg = res.segments
    assert seg.segment_id.tolist() == ["rec-1__00001", "rec-1__00002"]
    assert seg.structurally_valid.all() and seg.inside_uem.all()
    assert seg.end_cs.tolist() == [100, 300] and seg.duration_sec.tolist() == [1.0, 2.0]
    assert seg.exact_dup_group_id.isna().all() and (seg.exact_dup_group_size == 1).all()
    assert types(res) == []


def test_malformed_field_count_kept_and_invalid():
    res = run([L("0.00", "1.00") + " extra", L("5.00", "1.00")])
    assert types(res) == ["MALFORMED_LINE"]
    assert res.segments.structurally_valid.tolist() == [False, True]


def test_non_speaker_type_is_malformed():
    res = run([L("0.00", "1.00").replace("SPEAKER", "LEXEME"), L("5.00", "1.00")])
    assert types(res) == ["MALFORMED_LINE"]
    assert "type=LEXEME" in json.loads(flags_of(res, "MALFORMED_LINE").details[0])["reasons"]
    assert not res.segments.structurally_valid.iloc[0]


def test_unparseable_number_is_flag_only():
    res = run([L("abc", "1.00"), L("5.00", "1.00")])
    f = flags_of(res, "MALFORMED_LINE")
    assert len(f) == 1 and f.recording_id[0] == REC and f.segment_id.isna()[0]
    assert json.loads(f.details[0])["line"] == 1
    assert len(res.segments) == 1


def test_unreadable_recording_id_gives_null_recording():
    rttm = parse_rttm_text("SPEAKER", "train", "x.rttm")
    res = analyze(rttm, [], {}, {}, TH)
    assert res.flags.flag_type.tolist() == ["MALFORMED_LINE"] and res.flags.recording_id.isna().all()
    assert len(res.segments) == 0


def test_missing_speaker_id():
    res = run([L("0.00", "1.00", "<NA>"), L("5.00", "1.00")])
    assert types(res) == ["MISSING_SPEAKER_ID"]
    seg = res.segments
    assert seg.speaker_local_id.isna().iloc[0] and not seg.structurally_valid.iloc[0]


def test_timestamp_precision_lenient_rounded_and_invalid():
    res = run([L("1.005", "1.00"), L("5.00", "1.00")])
    assert types(res) == ["TIMESTAMP_PRECISION"]
    seg = res.segments.iloc[0]
    assert seg.start_cs == 101 and seg.end_cs == 201 and not seg.structurally_valid


def test_negative_start():
    res = run([L("-0.50", "1.00"), L("5.00", "1.00")])
    assert types(res) == ["NEGATIVE_START"]
    assert res.segments.structurally_valid.tolist() == [False, True]
    assert not res.segments.inside_uem.iloc[0]


@pytest.mark.parametrize("dur,neg", [("0.00", False), ("-1.00", True)])
def test_zero_and_negative_duration(dur, neg):
    res = run([L("2.00", dur), L("5.00", "1.00")])
    f = flags_of(res, "ZERO_DURATION")
    assert len(f) == 1 and json.loads(f.details[0])["negative"] is neg
    assert types(res) == ["ZERO_DURATION"]
    assert not res.segments.structurally_valid.iloc[0]


def test_out_of_bounds_within_tolerance_low_valid():
    res = run([L("995.00", "5.40")], audio=Fraction(1000), uem="0.00 1000")
    f = flags_of(res, "OUT_OF_BOUNDS")
    assert len(f) == 1 and f.severity[0] == "LOW"
    assert res.segments.structurally_valid.all()


def test_out_of_bounds_exactly_at_tolerance_is_low():
    res = run([L("995.00", "5.50")], audio=Fraction(1000))
    assert flags_of(res, "OUT_OF_BOUNDS").severity.tolist() == ["LOW"]


def test_out_of_bounds_beyond_tolerance_high_invalid():
    res = run([L("10.00", "1.00"), L("995.00", "5.51")], audio=Fraction(1000))
    f = flags_of(res, "OUT_OF_BOUNDS")
    assert f.severity.tolist() == ["HIGH"]
    assert res.segments.structurally_valid.tolist() == [True, False]


def test_end_equal_to_audio_is_not_out_of_bounds():
    res = run([L("990.00", "10.00")], audio=Fraction(1000))
    assert "OUT_OF_BOUNDS" not in types(res)


def test_duplicate_row_flags_later_copies_only():
    res = run([L("0.00", "1.00"), L("0.00", "1.00"), L("0.00", "1.00"), L("0.00", "1.00", "speaker_2")])
    f = flags_of(res, "DUPLICATE_ROW")
    assert sorted(f.segment_id) == ["rec-1__00002", "rec-1__00003"]
    assert res.segments.sort_values("rttm_line").structurally_valid.tolist() == [True, False, False, True]
    # the surviving copy + speaker_2 still form an exact-dup group of size 2; no self-overlap flags
    assert "SAME_SPEAKER_SELF_OVERLAP" not in types(res)
    assert sorted(res.segments.exact_dup_group_size.tolist()) == [1, 1, 2, 2]


def test_same_speaker_self_overlap_pair_and_intersection():
    res = run([L("0.00", "2.00"), L("1.50", "2.00"), L("10.00", "1.00")])
    f = flags_of(res, "SAME_SPEAKER_SELF_OVERLAP")
    assert len(f) == 1 and (f.start_sec[0], f.end_sec[0]) == (1.5, 2.0)
    assert res.segments.structurally_valid.all()


def test_self_overlap_one_flag_per_pair():
    res = run([L("0.00", "10.00"), L("1.00", "1.00"), L("5.00", "1.00")])
    f = flags_of(res, "SAME_SPEAKER_SELF_OVERLAP")
    assert len(f) == 2 and f.flag_id.is_unique


def test_touching_same_speaker_is_not_overlap():
    res = run([L("0.00", "1.00"), L("1.00", "1.00")])
    assert "SAME_SPEAKER_SELF_OVERLAP" not in types(res)


def test_different_speaker_overlap_is_never_flagged():
    res = run([L("0.00", "2.00"), L("1.00", "2.00", "speaker_2")])
    assert types(res) == []


def test_short_segment_bounds():
    res = run([L("0.00", "0.24"), L("1.00", "0.25"), L("2.00", "1.00")])
    f = flags_of(res, "SHORT_SEGMENT")
    assert f.segment_id.tolist() == ["rec-1__00001"]


def test_inside_uem():
    res = run([L("0.00", "1.00"), L("998.50", "1.50"), L("999.00", "1.50")], uem="0.00 1000", audio=Fraction(1001))
    assert res.segments.sort_values("rttm_line").inside_uem.tolist() == [True, True, False]


def test_exact_dup_groups_numbered_by_time():
    lines = [L("5.00", "1.00"), L("5.00", "1.00", "speaker_2"), L("5.00", "1.00", "speaker_3"),
             L("1.00", "1.00", "speaker_2"), L("1.00", "1.00", "speaker_4")]
    res = run(lines)
    seg = res.segments.set_index("rttm_line")
    assert seg.loc[4, "exact_dup_group_id"] == "rec-1__g00001" and seg.loc[4, "exact_dup_group_size"] == 2
    assert seg.loc[1, "exact_dup_group_id"] == "rec-1__g00002" and seg.loc[1, "exact_dup_group_size"] == 3
    f = flags_of(res, "IDENTICAL_INTERVAL_OVERLAP_CONVENTION")
    assert len(f) == 1 and f.severity[0] == "INFO"
    assert json.loads(f.details[0])["dup_groups_by_size"] == {"2": 1, "3": 1}


def test_convention_flag_absent_with_partial_overlap():
    res = run([L("0.00", "2.00"), L("0.00", "2.00", "speaker_2"), L("5.00", "2.00"), L("6.00", "2.00", "speaker_3")])
    assert "IDENTICAL_INTERVAL_OVERLAP_CONVENTION" not in types(res)


def test_convention_flag_absent_without_overlap():
    res = run([L("0.00", "2.00"), L("2.00", "2.00", "speaker_2")])
    assert "IDENTICAL_INTERVAL_OVERLAP_CONVENTION" not in types(res)


# ------------------------------------------------------------------ recording-level


def test_rttm_beyond_uem_low_and_medium():
    low = run([L("0.00", "1000.50")], uem="0.00 1000", audio=Fraction(1001))
    f = flags_of(low, "RTTM_BEYOND_UEM")
    assert f.severity.tolist() == ["LOW"] and (f.start_sec[0], f.end_sec[0]) == (1000.0, 1000.5)
    assert low.summary.rttm_beyond_uem_sec[0] == 0.5
    med = run([L("0.00", "1001.01")], uem="0.00 1000", audio=Fraction(1002))
    assert flags_of(med, "RTTM_BEYOND_UEM").severity.tolist() == ["MEDIUM"]


def test_uem_shorter_than_audio_strict():
    assert "UEM_SHORTER_THAN_AUDIO" not in types(run([L("0.00", "999.00")], uem="0.00 999", audio=Fraction(1000)))
    res = run([L("0.00", "998.00")], uem="0.00 998.99", audio=Fraction(1000))
    assert "UEM_SHORTER_THAN_AUDIO" in types(res)


def test_unannotated_tail_strict():
    assert "UNANNOTATED_TAIL" not in types(run([L("0.00", "970.00")], audio=Fraction(1000)))
    res = run([L("0.00", "969.99")], audio=Fraction(1000))
    f = flags_of(res, "UNANNOTATED_TAIL")
    assert len(f) == 1 and f.end_sec[0] == 1000.0
    assert res.summary.tail_unannotated_sec[0] == pytest.approx(30.01)


def test_long_internal_gap_strict_and_internal_only():
    res = run([L("30.00", "1.00"), L("51.00", "1.00", "speaker_2"), L("72.01", "1.00")], audio=Fraction(100), uem="0.00 100")
    f = flags_of(res, "LONG_INTERNAL_GAP")
    assert list(zip(f.start_sec, f.end_sec)) == [(52.0, 72.01)]  # 31->51 is exactly 20 s: not flagged
    assert res.summary.largest_internal_gap_sec[0] == pytest.approx(20.01)


def test_missing_rttm_and_uem():
    res = analyze([], [], {"r(3)": "test"}, {"r(3)": Fraction(10)}, TH)
    assert sorted(res.flags.flag_type) == ["MISSING_RTTM", "MISSING_UEM"]
    s = res.summary.iloc[0]
    assert s.num_segments == 0 and s.speaker_count == 0 and s.num_flags == 2


def test_summary_counts():
    res = run([L("0.00", "1.00"), L("0.00", "1.00", "speaker_2"), L("3.00", "0.00", "speaker_3")])
    s = res.summary.iloc[0]
    assert (s.num_segments, s.num_valid_segments, s.speaker_count) == (3, 2, 2)
    assert s.num_flags == len(res.flags)


def test_flag_ids_deterministic_and_unique():
    lines = [L("0.00", "2.00"), L("1.00", "2.00"), L("0.00", "2.00"), L("-1.00", "0.10", "<NA>")]
    a, b = run(lines), run(lines)
    assert a.flags.flag_id.is_unique and a.flags.flag_id.tolist() == b.flags.flag_id.tolist()
    for d in a.flags.details:
        assert json.dumps(json.loads(d), sort_keys=True, separators=(",", ":")) == d


# ------------------------------------------------------------------ interval helpers


def test_interval_helpers():
    assert union([(0, 1), (1, 2), (5, 6)]) == [(0, 2), (5, 6)]
    assert subtract([(0, 10)], [(2, 3), (5, 6)]) == [(0, 2), (3, 5), (6, 10)]
    assert multi_speaker_intervals([(0, 10, "a"), (5, 15, "b"), (5, 8, "a")]) == [(5, 10)]


def test_timestamp_precision_one_flag_per_line():
    res = run([L("7.000", "0.505"), L("9.00", "1.00")])
    f = flags_of(res, "TIMESTAMP_PRECISION")
    assert len(f) == 1 and set(json.loads(f.details[0])["fields"]) == {"start", "duration"}
    assert (res.segments.start_cs.iloc[0], res.segments.duration_cs.iloc[0]) == (700, 51)


def test_all_malformed_rows_are_not_missing_rttm():
    """L4: rows exist but none parse -> MALFORMED_LINE only, never MISSING_RTTM."""
    res = run([f"SPEAKER {REC} 1 abc 1.00 <NA> <NA> speaker_1 <NA> <NA>", f"SPEAKER {REC} 1 2.00"],
              audio=Fraction(100))
    assert "MISSING_RTTM" not in types(res)
    assert types(res).count("MALFORMED_LINE") == 2
    # a known recording with no RTTM row at all still gets MISSING_RTTM
    assert "MISSING_RTTM" in types(run([], audio=Fraction(100)))


def test_flag_id_collision_is_disambiguated(monkeypatch):
    """L5: a stable_id collision must not abort the stage; ids become unique deterministically."""
    from convurl_audit.annotations import checks

    lines = [L("1.00", "0.10"), L("5.00", "0.10"), L("9.00", "0.10")]  # three SHORT_SEGMENT flags
    normal = run(lines, audio=Fraction(100))
    real = checks.stable_id
    monkeypatch.setattr(checks, "stable_id",
                        lambda *parts, length=10: real(*parts, length=length) if "collision" in parts else "c0ffee")
    a, b = run(lines, audio=Fraction(100)), run(lines, audio=Fraction(100))
    assert a.flags["flag_id"].is_unique and len(a.flags) == len(normal.flags)
    assert list(a.flags["flag_id"]) == list(b.flags["flag_id"])  # deterministic
    assert "c0ffee" in set(a.flags["flag_id"])  # the first occurrence keeps its id
