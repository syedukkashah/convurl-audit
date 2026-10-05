import uuid

import numpy as np
import pandas as pd
import pytest

from convurl_audit.common import io, schemas as S


def _sample(name, sample_tables_dir):
    return io.read_table(sample_tables_dir / f"{name}.parquet", S.TABLES[name])


@pytest.mark.parametrize("name", sorted(S.TABLES))
def test_empty_frame_validates(name):
    S.validate(S.empty_frame(name), name, strict=True)


@pytest.mark.parametrize("name", sorted(S.TABLES))
def test_sample_tables_validate(name, sample_tables_dir):
    df = _sample(name, sample_tables_dir)
    assert 1 <= len(df) <= 3
    S.validate(df, name)


def test_all_null_nullable_columns_accepted():
    df = pd.DataFrame({
        "flag_id": ["a"],
        "recording_id": pd.array([None], dtype="string"),   # all-null pandas string dtype
        "start_sec": [None],                                # object dtype, all None (F64)
        "end_sec": pd.array([None], dtype="Float64"),
        "speaker_id": [None],
        "flag_type": ["CLIPPING"], "severity": ["LOW"], "source": ["audio_qc"], "details": ["{}"],
        "segment_id": pd.array([pd.NA], dtype="string"),
    })
    S.validate(df, "annotation_flags")


def test_one_row_frames_with_all_null_nullable_columns():
    fill = {S.STR: "x", S.I64: 1, S.F64: 1.0, S.BOOL: True, S.LIST_STR: ["a"]}
    for name, schema in S.TABLES.items():
        cols = {}
        for c in schema.columns:
            if c.nullable:
                cols[c.name] = pd.Series(pd.array([None], dtype="string")) if c.dtype == S.STR                     else pd.Series([None], dtype=object)
            else:
                cols[c.name] = pd.Series([c.enum[0] if c.enum else fill[c.dtype]],
                                         dtype=object if c.dtype == S.LIST_STR else None)
        S.validate(pd.DataFrame(cols), name)


def _flags_ok():
    return pd.DataFrame({
        "flag_id": ["f1", "f2"], "recording_id": ["r", None], "start_sec": [1.0, None],
        "end_sec": [2.0, None], "speaker_id": [None, None], "flag_type": ["CLIPPING", "EMPTY_METADATA_DIR"],
        "severity": ["LOW", "INFO"], "source": ["audio_qc", "inventory"], "details": ["{}", "{}"],
        "segment_id": [None, None],
    })


def test_validate_ok_and_extras():
    S.validate(_flags_ok(), "annotation_flags")
    df = _flags_ok().assign(extra=1)
    S.validate(df, "annotation_flags")
    with pytest.raises(S.SchemaError, match="unexpected columns"):
        S.validate(df, "annotation_flags", strict=True)


@pytest.mark.parametrize("mutate,msg", [
    (lambda d: d.drop(columns=["severity"]), "missing columns"),
    (lambda d: d.assign(flag_id=["f1", None]), "nulls in non-nullable"),
    (lambda d: d.assign(start_sec=["a", "b"]), "expected float64"),
    (lambda d: d.assign(flag_type=["CLIPPING", "NOT_A_FLAG"]), "outside vocabulary"),
    (lambda d: d.assign(flag_id=["f1", "f1"]), "duplicate key"),
    (lambda d: d.assign(details=[1, 2]), "expected string"),
])
def test_validate_catches_problems(mutate, msg):
    with pytest.raises(S.SchemaError, match=msg):
        S.validate(mutate(_flags_ok()), S.ANNOTATION_FLAGS)


def test_validate_int_bool_list_dtypes(sample_tables_dir):
    seg = _sample("segments", sample_tables_dir)
    with pytest.raises(S.SchemaError, match="rttm_line: expected int64"):
        S.validate(seg.assign(rttm_line=seg["rttm_line"].astype(float)), "segments")
    with pytest.raises(S.SchemaError, match="structurally_valid: expected bool"):
        S.validate(seg.assign(structurally_valid=["yes"] * len(seg)), "segments")
    ev = _sample("overlap_events", sample_tables_dir)
    with pytest.raises(S.SchemaError, match="speaker_ids: expected list"):
        S.validate(ev.assign(speaker_ids=["speaker_1"] * len(ev)), "overlap_events")
    S.validate(ev.assign(speaker_ids=[np.array(["a", "b"], dtype=object)] * len(ev)), "overlap_events")


def test_bins_consistent_with_config(fixture_cfg):
    assert tuple(fixture_cfg["overlap"]["bin_edges_sec"]) == S.DURATION_BIN_EDGES_SEC
    assert len(S.DURATION_BIN_LABELS) == len(S.DURATION_BIN_EDGES_SEC) - 1


def test_vocab_consistency():
    assert set(S.DEFAULT_SEVERITY) == set(S.FLAG_TYPES)
    assert set(S.DEFAULT_SEVERITY.values()) <= set(S.SEVERITY)
    assert S.INVALIDATING_FLAGS <= set(S.FLAG_TYPES)
    assert "SAME_SPEAKER_SELF_OVERLAP" not in S.INVALIDATING_FLAGS
    assert set(S.QUEUE_TASK) == set(S.CLIP_SUBDIR) == set(S.QUEUES[:3])
    for (task, stage) in S.ANSWER_FIELDS:
        assert task in S.TASK_TYPES and stage in S.REVIEW_STAGES


def _record(**kw):
    rec = {
        "schema_version": S.SCHEMA_VERSION, "record_id": uuid.UUID(int=1).hex, "review_id": "O0001",
        "queue": "overlap_validation", "reviewer_id": "perceptual_reviewer", "stage": "SINGLE",
        "answers": {"overlap_present": "YES", "audible_speaker_count": "2"}, "confidence": "HIGH",
        "notes": None, "clip_sha256": None, "queue_sha256": None, "submitted_at": "2026-10-05T12:00:00Z",
        "elapsed_ms": 1234, "supersedes_record_id": None, "revision_reason": None,
    }
    rec.update(kw)
    return rec


def test_validate_review_record_ok():
    assert S.validate_review_record(_record()) == []
    assert S.validate_review_record(_record(), task_type="OVERLAP") == []


@pytest.mark.parametrize("kw,task,fragment", [
    ({"reviewer_id": "someone"}, None, "unknown reviewer_id"),
    ({"queue": "nope"}, None, "unknown queue"),
    ({"stage": "LATER"}, None, "unknown stage"),
    ({"confidence": "SURE"}, None, "bad confidence"),
    ({"supersedes_record_id": "abc"}, None, "revision without revision_reason"),
    ({"elapsed_ms": True}, None, "elapsed_ms has type bool"),
    ({"answers": None}, None, "answers is null"),
    ({"answers": {"overlap_present": "MAYBE", "audible_speaker_count": "2"}}, "OVERLAP", "not in vocabulary"),
    ({"answers": {"overlap_present": "YES", "audible_speaker_count": "2", "x": 1}}, "OVERLAP", "unexpected answers.x"),
    ({"stage": "BLIND"}, "OVERLAP", "invalid for task"),
])
def test_validate_review_record_problems(kw, task, fragment):
    errs = S.validate_review_record(_record(**kw), task_type=task)
    assert any(fragment in e for e in errs), errs


def test_validate_review_record_missing_field():
    rec = _record()
    del rec["submitted_at"]
    assert "missing submitted_at" in S.validate_review_record(rec)


def test_qa_day1_medium_fixes(sample_tables_dir):
    """QA Day-1 M1-M4: null split allowed, NOT_RUN status, double_review findings, frozen UEM table."""
    rb = _sample("recordings_base", sample_tables_dir).copy()
    rb["split"] = rb["split"].astype(object)
    rb.loc[0, "split"] = None
    rb.loc[0, "audio_qc_status"] = "NOT_RUN"
    S.validate(rb, S.RECORDINGS_BASE)
    f = _sample("manual_audit_findings", sample_tables_dir).copy()
    f.loc[0, ["queue", "reviewer_id"]] = ["double_review", "audit_engineer"]
    S.validate(f, S.MANUAL_AUDIT_FINDINGS)
    assert S.TABLES["uem"] is S.UEM
    from convurl_audit.annotations.checks import UEM_TABLE
    assert UEM_TABLE is S.UEM
