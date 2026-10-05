"""Pure functions for review import (no file system access except ``load_review_files``).

Rules (documented decisions):
* A record is valid when it parses, passes ``schemas.validate_review_record`` for the task type of
  its item, refers to a review_id present in ``queue_internal``, and its (reviewer, queue) pair is
  allowed: the Perceptual Reviewer answers the item's own queue; the Audit Engineer answers only
  ``double_review`` and only items flagged ``in_double_review``.
* The same ``record_id`` appearing twice with identical content is an exact duplicate line and is
  ignored (counted); with different content the later copy is quarantined.
* A revision (``supersedes_record_id`` set) must point to a record of the SAME
  (review_id, reviewer_id, stage) group, else it is quarantined. A revision whose target is unknown
  (e.g. the target was itself quarantined) is kept and simply supersedes nothing.
* Effective record of a group = latest non-superseded record, ordered by (submitted_at, file, line)
  -- the same "last one wins" rule as the review app, but robust to out-of-order lines.
* Original BLIND answer (for agreement) = EARLIEST BLIND record of the group that is not itself a
  revision. With two BLIND saves from two browser tabs, the first one is the blind answer.
  Revisions of a BLIND record are POST_REVEAL (the app prefixes the reason) and are never used as
  blind answers.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from ..common import io
from ..common import schemas as S

POST_REVEAL_PREFIX = "POST_REVEAL: "
REVIEWER_QUEUES = {
    "perceptual_reviewer": ("quick_scan", "deep_audit", "overlap_validation"),
    "audit_engineer": ("double_review",),
}
EXTRA_COLUMNS = (
    "item_queue", "task_type", "domain", "stratum", "is_control", "inclusion_prob", "complete",
    "agree_audible_speaker_count", "agree_overlap_present",
    "blind_original_audible_speaker_count", "blind_original_overlap_present",
    "blind_original_confidence", "blind_original_record_id", "blind_revised_post_reveal",
    "blind_confidence", "final_confidence",
)


@dataclass
class ImportResult:
    findings: pd.DataFrame
    quarantine: list[dict] = field(default_factory=list)
    stats: dict = field(default_factory=dict)


@dataclass
class _Rec:
    rec: dict
    source: str
    line: int

    @property
    def sort_key(self) -> tuple:
        return (str(self.rec.get("submitted_at") or ""), self.source, self.line)


def load_review_files(review_dir: Path) -> tuple[list[_Rec], list[dict], list[str]]:
    """Read every review_results__*.jsonl. Returns (records, quarantine entries, file names)."""
    recs: list[_Rec] = []
    quarantine: list[dict] = []
    files = sorted(Path(review_dir).glob("review_results__*.jsonl")) if Path(review_dir).is_dir() else []
    for f in files:
        good, bad = io.read_jsonl(f)
        # read_jsonl drops line numbers of good records; recover them by re-scanning
        line_no = _good_line_numbers(f)
        for i, rec in enumerate(good):
            recs.append(_Rec(rec, f.name, line_no[i] if i < len(line_no) else -1))
        for n, text in bad:
            quarantine.append({"source": f.name, "line": n, "reason": "malformed JSON line (torn or garbage)",
                               "raw": text[:2000]})
    return recs, quarantine, [f.name for f in files]


def _good_line_numbers(path: Path) -> list[int]:
    out = []
    with open(path, "rb") as fh:
        for i, raw in enumerate(fh, start=1):
            text = raw.decode("utf-8", errors="replace").rstrip("\r\n")
            if not text.strip():
                continue
            try:
                obj = json.loads(text)
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict):
                out.append(i)
    return out


def _q(r: _Rec, reason: str) -> dict:
    return {"source": r.source, "line": r.line, "reason": reason,
            "raw": json.dumps(r.rec, sort_keys=True, ensure_ascii=False)[:2000]}


def import_reviews(records: list[_Rec], queue_internal: pd.DataFrame,
                   pre_quarantine: list[dict] | None = None) -> ImportResult:
    quarantine = list(pre_quarantine or [])
    items = {str(r["review_id"]): r for r in queue_internal.to_dict("records")}

    # 1. validation ------------------------------------------------------------------------
    valid: list[_Rec] = []
    seen: dict[str, str] = {}
    exact_dups = 0
    for r in sorted(records, key=lambda x: (x.source, x.line)):
        rec = r.rec
        rid = rec.get("record_id")
        canon = json.dumps(rec, sort_keys=True, ensure_ascii=False)
        if isinstance(rid, str) and rid in seen:
            if seen[rid] == canon:
                exact_dups += 1
                continue
            quarantine.append(_q(r, f"record_id {rid} reused with different content"))
            continue
        item = items.get(str(rec.get("review_id")))
        if item is None:
            errs = S.validate_review_record(rec, None)
            quarantine.append(_q(r, "unknown review_id" + (f"; {'; '.join(errs)}" if errs else "")))
            continue
        task = S.QUEUE_TASK[item["queue"]]
        errs = S.validate_review_record(rec, task)
        if errs:
            quarantine.append(_q(r, "; ".join(errs)))
            continue
        reviewer, queue = rec["reviewer_id"], rec["queue"]
        if queue not in REVIEWER_QUEUES.get(reviewer, ()):
            quarantine.append(_q(r, f"{reviewer} is not assigned to queue {queue}"))
            continue
        if queue == "double_review":
            if not bool(item["in_double_review"]):
                quarantine.append(_q(r, "review_id is not part of the double_review subset"))
                continue
        elif queue != item["queue"]:
            quarantine.append(_q(r, f"queue {queue} does not match item queue {item['queue']}"))
            continue
        seen[rid] = canon
        valid.append(r)

    # 2. group + revision chains ----------------------------------------------------------
    by_id = {r.rec["record_id"]: r for r in valid}
    groups: dict[tuple[str, str, str], list[_Rec]] = {}
    kept: list[_Rec] = []
    for r in valid:
        sup = r.rec.get("supersedes_record_id")
        key = (r.rec["review_id"], r.rec["reviewer_id"], r.rec["stage"])
        if sup and sup in by_id:
            t = by_id[sup].rec
            if (t["review_id"], t["reviewer_id"], t["stage"]) != key:
                quarantine.append(_q(r, f"supersedes record {sup} of a different item/stage"))
                continue
        kept.append(r)
    superseded = {r.rec["supersedes_record_id"] for r in kept if r.rec.get("supersedes_record_id")}
    for r in kept:
        groups.setdefault((r.rec["review_id"], r.rec["reviewer_id"], r.rec["stage"]), []).append(r)

    effective: dict[tuple, _Rec] = {}
    original: dict[tuple, _Rec] = {}
    revisions: dict[tuple, int] = {}
    for key, rs in groups.items():
        rs = sorted(rs, key=lambda x: x.sort_key)
        live = [r for r in rs if r.rec["record_id"] not in superseded]
        effective[key] = (live or rs)[-1]
        originals = [r for r in rs if not r.rec.get("supersedes_record_id")]
        original[key] = (originals or rs)[0]
        revisions[key] = sum(1 for r in rs if r.rec.get("supersedes_record_id"))

    # 3. rows per (review_id, reviewer) -----------------------------------------------------
    rows = []
    pairs = sorted({(k[0], k[1]) for k in groups})
    for review_id, reviewer in pairs:
        item = items[review_id]
        task = S.QUEUE_TASK[item["queue"]]
        stages = {s: effective.get((review_id, reviewer, s)) for s in S.REVIEW_STAGES}
        effs = [r for r in stages.values() if r is not None]
        row = {c.name: None for c in S.MANUAL_AUDIT_FINDINGS.columns}
        row.update({
            "review_id": review_id, "reviewer_id": reviewer, "recording_id": str(item["recording_id"]),
            "target_start_sec": float(item["target_start_sec"]), "target_end_sec": float(item["target_end_sec"]),
            "queue": "double_review" if reviewer == "audit_engineer" else item["queue"],
            "review_timestamp": max(str(r.rec["submitted_at"]) for r in effs),
            "num_revisions": int(sum(revisions.get((review_id, reviewer, s), 0) for s in S.REVIEW_STAGES)),
            "item_queue": item["queue"], "task_type": task, "domain": str(item["domain"]),
            "stratum": str(item["stratum"]), "is_control": bool(item["is_control"]),
            "inclusion_prob": float(item["inclusion_prob"]),
        })
        for c in EXTRA_COLUMNS:
            row.setdefault(c, None)
        notes = []
        if task in ("QUICK", "OVERLAP"):
            e = stages["SINGLE"]
            if e is None:  # only BLIND/FINAL for a SINGLE task cannot happen (validated) -> skip
                continue
            a = e.rec["answers"]
            for k in a:
                row[k] = a[k]
            row["confidence"] = e.rec["confidence"]
            row["final_record_id"] = e.rec["record_id"]
            if e.rec.get("notes"):
                notes.append(e.rec["notes"])
            row["complete"] = True
            if task == "OVERLAP":
                row["agree_audible_speaker_count"] = a.get("audible_speaker_count")
                row["agree_overlap_present"] = a.get("overlap_present")
        else:  # DEEP
            b, f = stages["BLIND"], stages["FINAL"]
            if b is not None:
                row["audible_speaker_count"] = b.rec["answers"]["audible_speaker_count"]
                row["overlap_present"] = b.rec["answers"]["overlap_present"]
                row["blind_record_id"] = b.rec["record_id"]
                row["blind_confidence"] = b.rec["confidence"]
                if b.rec.get("notes"):
                    notes.append(f"BLIND: {b.rec['notes']}")
                o = original[(review_id, reviewer, "BLIND")]
                row["blind_original_record_id"] = o.rec["record_id"]
                row["blind_original_audible_speaker_count"] = o.rec["answers"]["audible_speaker_count"]
                row["blind_original_overlap_present"] = o.rec["answers"]["overlap_present"]
                row["blind_original_confidence"] = o.rec["confidence"]
                row["agree_audible_speaker_count"] = row["blind_original_audible_speaker_count"]
                row["agree_overlap_present"] = row["blind_original_overlap_present"]
                # any BLIND revision happened after the timeline was revealed (app prefixes POST_REVEAL)
                row["blind_revised_post_reveal"] = revisions.get((review_id, reviewer, "BLIND"), 0) > 0
            if f is not None:
                row["annotation_result"] = f.rec["answers"]["annotation_result"]
                row["final_record_id"] = f.rec["record_id"]
                row["final_confidence"] = f.rec["confidence"]
                if f.rec.get("notes"):
                    notes.append(f"FINAL: {f.rec['notes']}")
            row["confidence"] = (f or b).rec["confidence"]
            row["complete"] = b is not None and f is not None
        row["notes"] = " | ".join(notes) if notes else None
        rows.append(row)

    findings = finalize(pd.DataFrame(rows))
    stats = {
        "records_read": len(records) + len(pre_quarantine or []),
        "records_valid": len(kept), "exact_duplicate_lines": exact_dups,
        "records_quarantined": len(quarantine), "findings_rows": int(len(findings)),
    }
    return ImportResult(findings, quarantine, stats)


def finalize(df: pd.DataFrame) -> pd.DataFrame:
    """Typed findings frame with every schema + extra column (empty frame when no rows)."""
    if df.empty:
        out = S.empty_frame(S.MANUAL_AUDIT_FINDINGS)
        for c in EXTRA_COLUMNS:
            out[c] = pd.Series(dtype="bool" if c in ("is_control", "complete", "blind_revised_post_reveal")
                               else "float64" if c == "inclusion_prob" else "string")
        return out
    out = df.copy()
    str_cols = [c.name for c in S.MANUAL_AUDIT_FINDINGS.columns if c.dtype == S.STR] + [
        c for c in EXTRA_COLUMNS if c not in ("is_control", "complete", "blind_revised_post_reveal", "inclusion_prob")]
    for c in str_cols:
        out[c] = out[c].astype("string")
    out["num_revisions"] = out["num_revisions"].astype("int64")
    for c in ("target_start_sec", "target_end_sec", "inclusion_prob"):
        out[c] = out[c].astype("float64")
    for c in ("is_control", "complete"):
        out[c] = out[c].astype(bool)
    out["blind_revised_post_reveal"] = out["blind_revised_post_reveal"].astype("boolean")
    return out
