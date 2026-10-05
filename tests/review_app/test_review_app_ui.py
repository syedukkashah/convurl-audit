"""Streamlit AppTest tests for handoff_reviewer/review_app/app.py on a tmp handoff folder."""
from __future__ import annotations

import json

import pytest
from streamlit.testing.v1 import AppTest

import review_core as rc
from pathlib import Path

APP_DIR = Path(__file__).resolve().parents[2] / "handoff_reviewer" / "review_app"

PR = "perceptual_reviewer"


@pytest.fixture
def app(handoff, monkeypatch):
    monkeypatch.setenv(rc.HANDOFF_ENV, str(handoff))
    at = AppTest.from_file(str(APP_DIR / "app.py"), default_timeout=30)
    at.run()
    return at


def _start(at, queue, reviewer=PR):
    at.sidebar.radio(key="reviewer").set_value(reviewer).run()
    at.sidebar.selectbox(key=f"queue:{reviewer}").set_value(queue).run()
    assert not at.exception, at.exception
    return at


def _form_radios(at):
    return [r for r in at.radio if r.key and r.key.count("|") == 3]


TASK = {"quick_scan": "QUICK", "deep_audit": "DEEP", "overlap_validation": "OVERLAP"}


def _fill(at, labels, pick=0):
    """Answer every form radio with the pick-th raw vocabulary value."""
    for r in _form_radios(at):
        queue, _, stage, _ = r.key.split(":")[0].split("|")
        field = r.key.split(":")[-1]
        vocab = labels["confidence"] if field == "confidence" else             labels["answer_fields"][f"{TASK[queue]}|{stage}"][field]
        r.set_value(vocab[pick])


def _submit(at):
    btn = [b for b in at.button if b.proto.is_form_submitter]
    assert len(btn) == 1
    btn[0].click().run()
    assert not at.exception, at.exception


def _lines(handoff):
    p = rc.records_path(handoff, PR)
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines()] if p.exists() else []


def test_app_loads_and_asks_for_reviewer(app):
    assert not app.exception
    assert any("Choose who you are" in i.value for i in app.info)


def test_quick_refuses_empty_then_saves_one_line(app, handoff, labels):
    at = _start(app, "quick_scan")
    radios = _form_radios(at)
    assert {r.key.split(":")[-1] for r in radios} == {"audio_quality", "language_condition",
                                                       "background", "confidence"}
    assert all(r.value is None for r in radios)  # no default selection
    assert len(at.get("audio")) == 1
    assert not any("selection" in m.value.lower() or "reason" in m.value.lower() for m in at.markdown)
    first_rid = radios[0].key.split("|")[1]
    assert first_rid == "Q0002"  # order_index 0

    _submit(at)
    assert any("Please answer" in e.value for e in at.error)
    assert _lines(handoff) == []

    _fill(at, labels, 1)
    at.text_input(key=f"quick_scan|{first_rid}|SINGLE|new:notes").set_value("music at end")
    _submit(at)
    lines = _lines(handoff)
    assert len(lines) == 1
    rec = lines[0]
    assert rc.validate_record(rec, labels, "QUICK") == []
    assert rec["review_id"] == first_rid and rec["stage"] == "SINGLE" and rec["notes"] == "music at end"
    assert rec["clip_sha256"] == rc.sha256_file(handoff / f"clips/quick/{first_rid}.wav")
    assert isinstance(rec["elapsed_ms"], int) and rec["elapsed_ms"] >= 0
    # auto-advanced to the next item, fresh unanswered form
    radios = _form_radios(at)
    assert radios[0].key.split("|")[1] == "Q0001"
    assert all(r.value is None for r in radios)
    assert "1 / 3 done" in at.sidebar.get("progress")[0].proto.text


def test_deep_blind_before_timeline_then_final(app, handoff, labels):
    at = _start(app, "deep_audit")
    assert len(at.image) == 0  # annotation hidden before BLIND is saved
    radios = _form_radios(at)
    assert [r.key.split(":")[-1] for r in radios] == ["audible_speaker_count", "overlap_present",
                                                       "confidence"]
    assert all(r.key.split("|")[2] == "BLIND" for r in radios)
    _fill(at, labels)
    _submit(at)
    lines = _lines(handoff)
    assert [x["stage"] for x in lines] == ["BLIND"]
    assert len(at.image) == 1  # timeline revealed only now
    radios = _form_radios(at)
    assert [r.key.split(":")[-1] for r in radios] == ["annotation_result", "confidence"]
    assert all(r.key.split("|")[1:3] == ["D0000", "FINAL"] for r in radios)
    _fill(at, labels)
    _submit(at)
    lines = _lines(handoff)
    assert [x["stage"] for x in lines] == ["BLIND", "FINAL"]
    assert all(rc.validate_record(x, labels, "DEEP") == [] for x in lines)
    assert _form_radios(at)[0].key.split("|")[1:3] == ["D0001", "BLIND"]
    assert len(at.image) == 0


def test_deep_resume_opens_at_final(handoff, labels, monkeypatch):
    item = rc.load_queue(handoff, "deep_audit", labels)[0]
    rc.submit(handoff_dir=handoff, labels=labels, item=item, queue="deep_audit", reviewer_id=PR,
              stage="BLIND", answers={"audible_speaker_count": "2", "overlap_present": "YES"},
              confidence="HIGH", notes=None, elapsed_ms=10)
    monkeypatch.setenv(rc.HANDOFF_ENV, str(handoff))
    at = AppTest.from_file(str(APP_DIR / "app.py"), default_timeout=30)
    at.run()
    _start(at, "deep_audit")
    assert _form_radios(at)[0].key.split("|")[1:3] == ["D0000", "FINAL"]
    assert len(at.image) == 1


def test_revision_flow_appends_superseding_record(app, handoff, labels):
    at = _start(app, "overlap_validation")
    _fill(at, labels)
    _submit(at)
    first = _lines(handoff)[0]
    at.sidebar.selectbox(key="revise_pick:overlap_validation").select_index(0).run()
    next(b for b in at.sidebar.button if b.label == "Open for revision").click().run()
    radios = _form_radios(at)
    assert all(r.key.endswith(":confidence") or "|rev:" in r.key for r in radios)
    _fill(at, labels, 1)
    _submit(at)
    assert any("reason" in e.value.lower() for e in at.error)
    assert len(_lines(handoff)) == 1
    at.text_input(key=f"overlap_validation|{first['review_id']}|SINGLE|rev:reason").set_value("misclick")
    _submit(at)
    lines = _lines(handoff)
    assert len(lines) == 2
    assert lines[1]["supersedes_record_id"] == first["record_id"]
    assert lines[1]["revision_reason"] == "misclick"
    assert rc.validate_record(lines[1], labels, "OVERLAP") == []


def test_each_reviewer_sees_only_their_queues(app):
    at = _start(app, "quick_scan")
    assert at.sidebar.selectbox(key=f"queue:{PR}").options and \
        len(at.sidebar.selectbox(key=f"queue:{PR}").options) == 3
    assert not any("Double" in o for o in at.sidebar.selectbox(key=f"queue:{PR}").options)
    at.sidebar.radio(key="reviewer").set_value("audit_engineer").run()
    opts = at.sidebar.selectbox(key="queue:audit_engineer").options
    assert len(opts) == 1 and opts[0].startswith("Double Review")
    assert _form_radios(at)[0].key.startswith("double_review|D0001|BLIND")
