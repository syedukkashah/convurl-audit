"""Review import: quarantine, revision chains, BLIND/FINAL merge, join with queue_internal."""
from __future__ import annotations

import json

import pandas as pd
import pytest
from review_synth import AE, PR, queue_internal, write_scenario

from convurl_audit.common import io, paths
from convurl_audit.common import schemas as S
from convurl_audit.review_import import core
from convurl_audit.review_import import stage as ri_stage


@pytest.fixture
def scenario(tmp_path):
    d = tmp_path / "review_data"
    write_scenario(d)
    recs, preq, files = core.load_review_files(d)
    return core.import_reviews(recs, queue_internal(), preq), files


def _row(df, rid, reviewer):
    r = df[(df["review_id"] == rid) & (df["reviewer_id"] == reviewer)]
    assert len(r) == 1, (rid, reviewer)
    return r.iloc[0]


def test_files_and_quarantine(scenario):
    res, files = scenario
    assert files == [f"review_results__{AE}.jsonl", f"review_results__{PR}.jsonl"]
    reasons = sorted(q["reason"] for q in res.quarantine)
    assert len(reasons) == 6, reasons
    assert sum("malformed JSON" in r for r in reasons) == 2  # garbage + torn last line
    assert sum(r.startswith("unknown review_id") for r in reasons) == 1
    assert sum("answers.audio_quality='GREAT'" in r for r in reasons) == 1
    assert sum("not part of the double_review subset" in r for r in reasons) == 1
    assert sum("not assigned to queue quick_scan" in r for r in reasons) == 1
    assert res.stats["exact_duplicate_lines"] == 1


def test_expected_findings_table(scenario):
    res, _ = scenario
    f = res.findings
    S.validate(f, S.MANUAL_AUDIT_FINDINGS)
    assert sorted(zip(f["review_id"], f["reviewer_id"])) == sorted([
        ("Q0001", PR), ("D0001", PR), ("D0002", PR), ("D0003", PR), ("O0001", PR), ("O0002", PR),
        ("D0001", AE), ("D0002", AE), ("O0001", AE)])

    q = _row(f, "Q0001", PR)  # chain A -> B -> C written out of order resolves to C
    assert (q["audio_quality"], q["language_condition"], q["background"]) == ("DIFFICULT", "URDU_ENGLISH_MIXED", "MUSIC")
    assert q["final_record_id"] == "qC" and q["num_revisions"] == 2 and q["notes"] == "music bed"
    assert q["queue"] == "quick_scan" and q["task_type"] == "QUICK" and q["stratum"] == "third_1"
    assert q["target_start_sec"] == 100.0 and q["target_end_sec"] == 104.0

    d1 = _row(f, "D0001", PR)  # two BLIND tabs: effective = last, original blind = first
    assert d1["blind_record_id"] == "b2" and d1["audible_speaker_count"] == "1" and d1["overlap_present"] == "NO"
    assert d1["blind_original_record_id"] == "b1"
    assert (d1["agree_audible_speaker_count"], d1["agree_overlap_present"]) == ("2", "YES")
    assert d1["annotation_result"] == "MISSED_OVERLAP" and d1["confidence"] == "MEDIUM"
    assert bool(d1["complete"]) and bool(d1["is_control"]) and not bool(d1["blind_revised_post_reveal"])
    assert d1["num_revisions"] == 0 and d1["review_timestamp"] == "2026-10-06T11:02:00.000Z"

    d2 = _row(f, "D0002", PR)  # POST_REVEAL revision: effective 3+, agreement keeps original 2
    assert d2["audible_speaker_count"] == "3+" and d2["blind_record_id"] == "b3r"
    assert d2["agree_audible_speaker_count"] == "2" and bool(d2["blind_revised_post_reveal"])
    assert d2["num_revisions"] == 1 and d2["annotation_result"] == "CORRECT"

    d3 = _row(f, "D0003", PR)  # BLIND only -> incomplete
    assert not bool(d3["complete"]) and pd.isna(d3["annotation_result"])

    o1 = _row(f, "O0001", PR)
    assert (o1["overlap_present"], o1["audible_speaker_count"]) == ("YES", "2")
    assert o1["agree_overlap_present"] == "YES" and pd.isna(o1["annotation_result"])

    a2 = _row(f, "D0002", AE)
    assert a2["queue"] == "double_review" and a2["item_queue"] == "deep_audit" and a2["task_type"] == "DEEP"
    assert (a2["agree_overlap_present"], a2["annotation_result"]) == ("NO", "CORRECT")


def test_revision_to_other_item_is_quarantined():
    from review_synth import rec
    a = rec("D0001", "deep_audit", PR, "BLIND", {"audible_speaker_count": "2", "overlap_present": "YES"}, "10:00", rid="a")
    b = rec("D0002", "deep_audit", PR, "BLIND", {"audible_speaker_count": "1", "overlap_present": "NO"}, "10:01",
            sup="a", reason="POST_REVEAL: x", rid="b")
    res = core.import_reviews([core._Rec(a, "f", 1), core._Rec(b, "f", 2)], queue_internal())
    assert [q["reason"] for q in res.quarantine] == ["supersedes record a of a different item/stage"]
    assert list(res.findings["review_id"]) == ["D0001"]


def test_stage_roundtrip_and_empty_paths(fixture_cfg):
    # no queue_internal, no review files -> empty, schema-valid table + notes, no failure
    out = ri_stage.run(fixture_cfg, None)
    df = io.read_table(out["manual_audit_findings"], S.MANUAL_AUDIT_FINDINGS)
    assert df.empty
    summary = json.loads(out["import_summary"].read_text(encoding="utf-8"))
    assert any("not yet done" in n for n in summary["notes"]) and any("queue_internal" in n for n in summary["notes"])

    # with queue_internal + scenario files
    qdir = paths.ensure(paths.intermediate_dir(fixture_cfg, "sampling"))
    io.write_table(queue_internal(), qdir / "queue_internal.parquet", S.QUEUE_INTERNAL)
    write_scenario(paths.handoff_dir(fixture_cfg) / "review_data")
    out = ri_stage.run(fixture_cfg, None)
    df = io.read_table(out["manual_audit_findings"], S.MANUAL_AUDIT_FINDINGS)
    assert len(df) == 9
    q = [json.loads(x) for x in out["quarantine"].read_text(encoding="utf-8").splitlines()]
    assert len(q) == 6 and all("reason" in x for x in q)
    h1 = io.frame_content_hash(df)
    out2 = ri_stage.run(fixture_cfg, None)
    assert io.frame_content_hash(io.read_table(out2["manual_audit_findings"])) == h1
    assert out["manual_audit_findings"].read_bytes() == out2["manual_audit_findings"].read_bytes()
