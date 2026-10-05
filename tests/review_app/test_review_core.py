"""Unit tests for handoff_reviewer/review_app/review_core.py (no Streamlit)."""
from __future__ import annotations

import builtins
import json
import pathlib

import pytest

import review_core as rc
from convurl_audit.common import schemas

PR, AE = "perceptual_reviewer", "audit_engineer"


def _answers(labels, task, stage, pick=0):
    return {k: v[pick] for k, v in labels["answer_fields"][f"{task}|{stage}"].items()}


def _submit(handoff, labels, item, queue, reviewer, stage, **kw):
    kw.setdefault("answers", _answers(labels, item.task_type, stage))
    kw.setdefault("confidence", "HIGH")
    return rc.submit(handoff_dir=handoff, labels=labels, item=item, queue=queue, reviewer_id=reviewer,
                     stage=stage, notes=kw.pop("notes", None), elapsed_ms=kw.pop("elapsed_ms", 1234),
                     **kw)


def _complete(handoff, labels, item, queue, reviewer=PR):
    for stage in item.stages:
        _submit(handoff, labels, item, queue, reviewer, stage)


def _state(handoff, reviewer, queue):
    recs, warns = rc.read_records(handoff, reviewer)
    return rc.effective_records(recs), warns


# ---- labels / queues ------------------------------------------------------------------------

def test_labels_helper_matches_spec(labels):
    assert set(labels["answer_fields"]) == {"QUICK|SINGLE", "OVERLAP|SINGLE", "DEEP|BLIND", "DEEP|FINAL"}
    assert list(labels["review_record_fields"]) == list(rc.RECORD_FIELDS)
    assert {k: v[1] for k, v in rc.RECORD_FIELDS.items()} == \
        {k: v[1] for k, v in schemas.REVIEW_RECORD_FIELDS.items()}


def test_load_queue_sorted_by_order_index(handoff, labels):
    items = rc.load_queue(handoff, "quick_scan", labels)
    assert [it.order_index for it in items] == [0, 1, 2]
    assert items[0].review_id == "Q0002"
    assert items[0].timeline_file == ""
    assert items[0].clip_duration_sec == pytest.approx(9.1)
    assert rc.available_queues(handoff, labels) == list(labels["queues"])


def test_queue_lock(handoff):
    assert rc.locked_queue_sha256(handoff, "quick_scan") is None
    real = rc.sha256_file(rc.queue_csv_path(handoff, "quick_scan"))
    (handoff / "queues" / "queue_lock.json").write_text(
        json.dumps({"queues/quick_scan_queue.csv": real, "deep_audit_queue.csv": "0" * 64}))
    assert rc.locked_queue_sha256(handoff, "quick_scan") == real
    assert not rc.queue_lock_mismatch(handoff, "quick_scan")
    assert rc.queue_lock_mismatch(handoff, "deep_audit")


# ---- records --------------------------------------------------------------------------------

def test_record_validates_against_fields_and_vocab(handoff, labels):
    for queue in ("quick_scan", "deep_audit", "overlap_validation"):
        for item in rc.load_queue(handoff, queue, labels):
            _complete(handoff, labels, item, queue)
    recs, warns = rc.read_records(handoff, PR)
    assert not warns and len(recs) == 3 + 6 + 2
    tasks = {"Q": "QUICK", "D": "DEEP", "O": "OVERLAP"}
    for r in recs:
        assert list(r) == list(schemas.REVIEW_RECORD_FIELDS)
        assert schemas.validate_review_record(r, tasks[r["review_id"][0]]) == []
        assert rc.validate_record(r, labels, tasks[r["review_id"][0]]) == []
        assert len(r["record_id"]) == 32 and r["submitted_at"].endswith("Z")
        assert r["elapsed_ms"] == 1234 and r["supersedes_record_id"] is None


def test_submit_refuses_missing_or_bad_answers(handoff, labels):
    item = rc.load_queue(handoff, "quick_scan", labels)[0]
    with pytest.raises(rc.ReviewError, match="background"):
        _submit(handoff, labels, item, "quick_scan", PR, "SINGLE",
                answers={"audio_quality": "CLEAN", "language_condition": "OTHER", "background": None})
    with pytest.raises(rc.ReviewError, match="confidence"):
        _submit(handoff, labels, item, "quick_scan", PR, "SINGLE", confidence=None)
    with pytest.raises(rc.ReviewError, match="vocabulary"):
        _submit(handoff, labels, item, "quick_scan", PR, "SINGLE",
                answers={"audio_quality": "GREAT", "language_condition": "OTHER", "background": "NONE"})
    assert not rc.records_path(handoff, PR).exists()


def test_validate_record_catches_problems(labels, handoff):
    item = rc.load_queue(handoff, "deep_audit", labels)[0]
    rec = rc.build_record(labels=labels, item=item, queue="deep_audit", reviewer_id=PR, stage="FINAL",
                          answers={"annotation_result": "CORRECT"}, confidence="LOW", notes="  ",
                          clip_sha256=None, queue_sha256=None, elapsed_ms=5)
    assert rec["notes"] is None and rc.validate_record(rec, labels, "DEEP") == []
    assert rc.validate_record(dict(rec, stage="SINGLE"), labels, "DEEP")
    assert rc.validate_record(dict(rec, supersedes_record_id="x"), labels)
    assert rc.validate_record(dict(rec, elapsed_ms=True), labels)
    assert rc.validate_record(dict(rec, reviewer_id="someone"), labels)
    assert rc.validate_record(dict(rec, extra=1), labels)


# ---- stage order ----------------------------------------------------------------------------

def test_blind_required_before_final(handoff, labels):
    item = rc.load_queue(handoff, "deep_audit", labels)[0]
    with pytest.raises(rc.ReviewError, match="BLIND"):
        _submit(handoff, labels, item, "deep_audit", PR, "FINAL")
    assert not rc.records_path(handoff, PR).exists()
    eff, _ = _state(handoff, PR, "deep_audit")
    assert rc.next_stage(item, eff, "deep_audit") == "BLIND"
    _submit(handoff, labels, item, "deep_audit", PR, "BLIND")
    eff, _ = _state(handoff, PR, "deep_audit")
    assert rc.next_stage(item, eff, "deep_audit") == "FINAL"  # resume opens directly at FINAL
    with pytest.raises(rc.ReviewError, match="already saved"):
        _submit(handoff, labels, item, "deep_audit", PR, "BLIND")
    _submit(handoff, labels, item, "deep_audit", PR, "FINAL")
    eff, _ = _state(handoff, PR, "deep_audit")
    assert rc.is_complete(item, eff, "deep_audit")


def test_wrong_stage_for_task(handoff, labels):
    item = rc.load_queue(handoff, "quick_scan", labels)[0]
    with pytest.raises(rc.ReviewError):
        rc.check_stage_allowed(item, "BLIND", {}, "quick_scan")


# ---- resume ---------------------------------------------------------------------------------

def test_resume_after_crash_mid_queue(handoff, labels):
    items = rc.load_queue(handoff, "deep_audit", labels)
    _complete(handoff, labels, items[0], "deep_audit")
    _submit(handoff, labels, items[1], "deep_audit", PR, "BLIND")
    # "crash": all in-memory state is gone; only the file remains
    eff, warns = _state(handoff, PR, "deep_audit")
    assert not warns
    assert rc.progress(items, eff, "deep_audit") == (1, 3)
    i = rc.resume_index(items, eff, "deep_audit")
    assert items[i].review_id == "D0001" and rc.next_stage(items[i], eff, "deep_audit") == "FINAL"


def test_resume_with_torn_last_line(handoff, labels):
    items = rc.load_queue(handoff, "quick_scan", labels)
    _complete(handoff, labels, items[0], "quick_scan")
    path = rc.records_path(handoff, PR)
    with open(path, "ab") as fh:
        fh.write(b'{"schema_version": "schema-v1", "record_id": "abc", "revi')  # torn write
    eff, warns = _state(handoff, PR, "quick_scan")
    assert len(warns) == 1 and "last line" in warns[0]
    assert rc.progress(items, eff, "quick_scan") == (1, 3)
    assert rc.resume_index(items, eff, "quick_scan") == 1
    # next append must land on its own line, leaving the torn bytes untouched
    _submit(handoff, labels, items[1], "quick_scan", PR, "SINGLE")
    lines = path.read_bytes().split(b"\n")
    assert lines[1].endswith(b'"revi')
    recs, warns = rc.read_records(handoff, PR)
    assert len(recs) == 2 and len(warns) == 1 and "line 2" in warns[0]


def test_resume_skips_skipped_then_returns(handoff, labels):
    items = rc.load_queue(handoff, "quick_scan", labels)
    assert rc.resume_index(items, {}, "quick_scan", {"Q0002"}) == 1
    assert rc.resume_index(items, {}, "quick_scan", {i.review_id for i in items}) == 0
    for it in items:
        _complete(handoff, labels, it, "quick_scan")
    eff, _ = _state(handoff, PR, "quick_scan")
    assert rc.resume_index(items, eff, "quick_scan") is None


def test_append_only_never_rewrites(handoff, labels):
    items = rc.load_queue(handoff, "quick_scan", labels)
    _complete(handoff, labels, items[0], "quick_scan")
    before = rc.records_path(handoff, PR).read_bytes()
    _complete(handoff, labels, items[1], "quick_scan")
    assert rc.records_path(handoff, PR).read_bytes().startswith(before)


# ---- revisions ------------------------------------------------------------------------------

def test_revision_chain_resolves_to_latest(handoff, labels):
    item = rc.load_queue(handoff, "overlap_validation", labels)[0]
    a = _submit(handoff, labels, item, "overlap_validation", PR, "SINGLE")
    with pytest.raises(rc.ReviewError, match="reason"):
        _submit(handoff, labels, item, "overlap_validation", PR, "SINGLE", revise=True)
    b = _submit(handoff, labels, item, "overlap_validation", PR, "SINGLE", revise=True,
                answers=_answers(labels, "OVERLAP", "SINGLE", 1), revision_reason="misclick")
    c = _submit(handoff, labels, item, "overlap_validation", PR, "SINGLE", revise=True,
                answers=_answers(labels, "OVERLAP", "SINGLE", 2), revision_reason="relistened")
    assert b["supersedes_record_id"] == a["record_id"]
    assert c["supersedes_record_id"] == b["record_id"]
    recs, _ = rc.read_records(handoff, PR)
    eff = rc.effective_records(recs)
    assert eff[("overlap_validation", item.review_id, "SINGLE")]["record_id"] == c["record_id"]
    assert len(rc.record_history(recs, "overlap_validation", item.review_id, "SINGLE")) == 3


def test_revision_of_unsaved_item_refused(handoff, labels):
    item = rc.load_queue(handoff, "overlap_validation", labels)[1]
    with pytest.raises(rc.ReviewError, match="only a saved"):
        _submit(handoff, labels, item, "overlap_validation", PR, "SINGLE", revise=True,
                revision_reason="x")


def test_effective_records_out_of_order_chain():
    recs = [{"record_id": r, "queue": "q", "review_id": "X", "stage": "SINGLE",
             "supersedes_record_id": s} for r, s in (("A", None), ("C", "B"), ("B", "A"))]
    assert rc.effective_records(recs)[("q", "X", "SINGLE")]["record_id"] == "C"


# ---- reviewer isolation and double review ---------------------------------------------------

def test_other_reviewers_file_never_opened(handoff, labels, monkeypatch):
    items = rc.load_queue(handoff, "double_review", labels)
    # the Audit Engineer has a (garbage) file; reading it would produce warnings
    rc.records_path(handoff, AE).parent.mkdir(parents=True, exist_ok=True)
    rc.records_path(handoff, AE).write_text("not json\n")
    opened = []
    real_open, real_path_open = builtins.open, pathlib.Path.open

    def spy_open(file, *a, **k):
        opened.append(str(file))
        return real_open(file, *a, **k)

    def spy_path_open(self, *a, **k):
        opened.append(str(self))
        return real_path_open(self, *a, **k)

    monkeypatch.setattr(builtins, "open", spy_open)
    monkeypatch.setattr(pathlib.Path, "open", spy_path_open)
    _complete(handoff, labels, items[0], "double_review", PR)
    recs, warns = rc.read_records(handoff, PR)
    assert recs and not warns
    assert opened and not any(AE in p for p in opened)


def test_double_review_progress_independent(handoff, labels):
    deep = rc.load_queue(handoff, "deep_audit", labels)
    double = rc.load_queue(handoff, "double_review", labels)
    shared = next(it for it in deep if it.review_id == double[0].review_id)
    _complete(handoff, labels, shared, "deep_audit", AE)
    eff, _ = _state(handoff, AE, "double_review")
    assert rc.progress(double, eff, "double_review") == (0, 2)
    assert rc.resume_index(double, eff, "double_review") == 0
    assert rc.next_stage(double[0], eff, "double_review") == "BLIND"
    _complete(handoff, labels, double[0], "double_review", AE)
    _complete(handoff, labels, double[1], "double_review", AE)
    eff, _ = _state(handoff, AE, "double_review")
    assert rc.progress(double, eff, "double_review") == (2, 2)
    assert rc.progress(deep, eff, "deep_audit") == (1, 3)
    # the Perceptual Reviewer's progress is untouched
    eff_pr, _ = _state(handoff, PR, "double_review")
    assert rc.progress(double, eff_pr, "double_review") == (0, 2)


def test_format_abs_time():
    assert rc.format_abs_time(871.2) == "14:31.2"
    assert rc.format_abs_time(4500.06) == "1:15:00.1"
    assert rc.format_abs_time(0) == "00:00.0"


def test_reviewer_queue_assignment(handoff, labels):
    assert rc.available_queues(handoff, labels, PR) == ["quick_scan", "deep_audit", "overlap_validation"]
    assert rc.available_queues(handoff, labels, AE) == ["double_review"]
    custom = dict(labels, reviewer_queues={PR: ["quick_scan"], AE: ["deep_audit", "double_review"]})
    assert rc.available_queues(handoff, custom, PR) == ["quick_scan"]
    assert rc.available_queues(handoff, custom, AE) == ["deep_audit", "double_review"]
    assert rc.available_queues(handoff, labels, "someone_else") == []


def test_blind_revision_marked_post_reveal(handoff, labels):
    item = rc.load_queue(handoff, "deep_audit", labels)[0]
    a = _submit(handoff, labels, item, "deep_audit", PR, "BLIND")
    b = _submit(handoff, labels, item, "deep_audit", PR, "BLIND", revise=True, revision_reason="misclick")
    assert b["supersedes_record_id"] == a["record_id"]
    assert b["revision_reason"] == "POST_REVEAL: misclick"
    assert rc.validate_record(b, labels, "DEEP") == []
    c = _submit(handoff, labels, item, "deep_audit", PR, "BLIND", revise=True,
                revision_reason="POST_REVEAL: again")
    assert c["revision_reason"] == "POST_REVEAL: again"  # not double-prefixed
    _submit(handoff, labels, item, "deep_audit", PR, "FINAL")
    d = _submit(handoff, labels, item, "deep_audit", PR, "FINAL", revise=True, revision_reason="relistened")
    assert d["revision_reason"] == "relistened"  # FINAL/SINGLE revisions unchanged
