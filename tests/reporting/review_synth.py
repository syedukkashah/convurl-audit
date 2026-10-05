"""Synthetic queue_internal + review JSONL used by the A7 tests and the SIMULATED demo.

Nothing here is a real review: every record is built by code for testing.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from convurl_audit.common import schemas as S

ITEMS = [
    # review_id, queue, recording, stratum, is_control, in_double, inclusion_prob, start_sec
    ("Q0001", "quick_scan", "politics(1)", "third_1", False, False, 0.0015, 100.0),
    ("Q0002", "quick_scan", "scholar(1)", "third_2", False, False, 0.0015, 900.0),
    ("D0001", "deep_audit", "politics(2)", "random_speech_control", True, True, 0.003, 200.0),
    ("D0002", "deep_audit", "scholar(2)", "overlap_2spk", False, True, 0.006, 300.0),
    ("D0003", "deep_audit", "scholar(3)", "short_turn", False, False, 0.01, 400.0),
    ("O0001", "overlap_validation", "politics(3)", "2spk|1.00-2.00", False, True, 0.01, 500.0),
    ("O0002", "overlap_validation", "scholar(4)", "control_clean", True, False, 0.002, 600.0),
]


def queue_internal(items=ITEMS) -> pd.DataFrame:
    rows = []
    order = {}
    for rid, q, rec, stratum, ctrl, dbl, p, start in items:
        s_cs = int(round(start * 100))
        e_cs = s_cs + 400
        order[q] = order.get(q, -1) + 1
        rows.append({
            "review_id": rid, "queue": q, "order_index": order[q], "recording_id": rec,
            "domain": rec.split("(")[0], "target_start_cs": s_cs, "target_start_sec": s_cs / 100,
            "target_end_cs": e_cs, "target_end_sec": e_cs / 100, "target_duration_cs": 400,
            "target_duration_sec": 4.0, "clip_start_cs": s_cs - 200, "clip_end_cs": e_cs + 200,
            "clip_start_sec": (s_cs - 200) / 100, "clip_end_sec": (e_cs + 200) / 100, "stratum": stratum,
            "selection_reason": "synthetic", "inclusion_prob": p, "is_control": ctrl, "in_double_review": dbl,
            "source_ref": None,
        })
    df = pd.DataFrame(rows)
    df["source_ref"] = df["source_ref"].astype("string")
    S.validate(df, S.QUEUE_INTERNAL)
    return df


_N = [0]


def rec(review_id, queue, reviewer, stage, answers, t, conf="HIGH", sup=None, reason=None, rid=None, notes=None):
    _N[0] += 1
    return {
        "schema_version": "schema-v1", "record_id": rid or f"r{_N[0]:04d}{review_id}{stage}{reviewer[:2]}",
        "review_id": review_id, "queue": queue, "reviewer_id": reviewer, "stage": stage, "answers": answers,
        "confidence": conf, "notes": notes, "clip_sha256": None, "queue_sha256": None,
        "submitted_at": f"2026-10-06T{t}:00.000Z", "elapsed_ms": 1000, "supersedes_record_id": sup,
        "revision_reason": reason,
    }


PR, AE = "perceptual_reviewer", "audit_engineer"


def write_scenario(review_dir: Path) -> None:
    """The scenario used by test_review_import (expected results documented there)."""
    review_dir.mkdir(parents=True, exist_ok=True)
    qa = rec("Q0001", "quick_scan", PR, "SINGLE",
             {"audio_quality": "CLEAN", "language_condition": "URDU_DOMINANT", "background": "NONE"}, "10:00", rid="qA")
    qb = rec("Q0001", "quick_scan", PR, "SINGLE",
             {"audio_quality": "MODERATE", "language_condition": "URDU_DOMINANT", "background": "NONE"}, "10:05",
             sup="qA", reason="misclick", rid="qB")
    qc = rec("Q0001", "quick_scan", PR, "SINGLE",
             {"audio_quality": "DIFFICULT", "language_condition": "URDU_ENGLISH_MIXED", "background": "MUSIC"},
             "10:10", sup="qB", reason="relistened", rid="qC", notes="music bed")
    b1 = rec("D0001", "deep_audit", PR, "BLIND", {"audible_speaker_count": "2", "overlap_present": "YES"}, "11:00", rid="b1")
    b2 = rec("D0001", "deep_audit", PR, "BLIND", {"audible_speaker_count": "1", "overlap_present": "NO"}, "11:01", rid="b2")
    f1 = rec("D0001", "deep_audit", PR, "FINAL", {"annotation_result": "MISSED_OVERLAP"}, "11:02", conf="MEDIUM", rid="f1")
    b3 = rec("D0002", "deep_audit", PR, "BLIND", {"audible_speaker_count": "2", "overlap_present": "YES"}, "12:00", rid="b3")
    f2 = rec("D0002", "deep_audit", PR, "FINAL", {"annotation_result": "CORRECT"}, "12:01", rid="f2")
    b3r = rec("D0002", "deep_audit", PR, "BLIND", {"audible_speaker_count": "3+", "overlap_present": "YES"}, "12:02",
              sup="b3", reason="POST_REVEAL: heard a third voice", rid="b3r")
    b4 = rec("D0003", "deep_audit", PR, "BLIND", {"audible_speaker_count": "1", "overlap_present": "NO"}, "13:00", rid="b4")
    o1 = rec("O0001", "overlap_validation", PR, "SINGLE", {"overlap_present": "YES", "audible_speaker_count": "2"}, "14:00", rid="o1")
    o2 = rec("O0002", "overlap_validation", PR, "SINGLE", {"overlap_present": "NO", "audible_speaker_count": "1"}, "14:01", rid="o2")
    unknown = rec("X9999", "deep_audit", PR, "BLIND", {"audible_speaker_count": "1", "overlap_present": "NO"}, "15:00", rid="x1")
    badvocab = rec("Q0002", "quick_scan", PR, "SINGLE",
                   {"audio_quality": "GREAT", "language_condition": "URDU_DOMINANT", "background": "NONE"}, "15:01", rid="bad")
    lines = [qa, qc, "{not json at all", qb, b1, b2, f1, b3, f2, b3r, b4, o1, o2, unknown, badvocab, o1]
    with open(review_dir / f"review_results__{PR}.jsonl", "w", encoding="utf-8", newline="\n") as fh:
        for x in lines:
            fh.write((x if isinstance(x, str) else json.dumps(x)) + "\n")
        fh.write('{"schema_version": "schema-v1", "record_id": "torn')  # torn last line, no newline
    ae = [
        rec("D0001", "double_review", AE, "BLIND", {"audible_speaker_count": "2", "overlap_present": "YES"}, "16:00", rid="ae1"),
        rec("D0001", "double_review", AE, "FINAL", {"annotation_result": "MISSED_OVERLAP"}, "16:01", rid="ae2"),
        rec("D0002", "double_review", AE, "BLIND", {"audible_speaker_count": "2", "overlap_present": "NO"}, "16:02", rid="ae3"),
        rec("D0002", "double_review", AE, "FINAL", {"annotation_result": "CORRECT"}, "16:03", rid="ae4"),
        rec("O0001", "double_review", AE, "SINGLE", {"overlap_present": "YES", "audible_speaker_count": "2"}, "16:04", rid="ae5"),
        rec("D0003", "double_review", AE, "BLIND", {"audible_speaker_count": "1", "overlap_present": "NO"}, "16:05", rid="ae6"),
        rec("Q0002", "quick_scan", AE, "SINGLE",
            {"audio_quality": "CLEAN", "language_condition": "URDU_DOMINANT", "background": "NONE"}, "16:06", rid="ae7"),
    ]
    with open(review_dir / f"review_results__{AE}.jsonl", "w", encoding="utf-8", newline="\n") as fh:
        for x in ae:
            fh.write(json.dumps(x) + "\n")
