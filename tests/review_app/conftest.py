"""Fixtures for the Perceptual Reviewer app tests: a synthetic handoff_reviewer/ tree."""
from __future__ import annotations

import csv
import json
import struct
import sys
import wave
import zlib
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
APP_DIR = REPO / "handoff_reviewer" / "review_app"
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

QUEUE_COLUMNS = [
    "review_id", "queue", "task_type", "order_index", "recording_id", "clip_file", "timeline_file",
    "clip_start_sec", "clip_end_sec", "target_start_sec", "target_end_sec",
    "target_start_in_clip_sec", "target_end_in_clip_sec", "display_label",
]


def labels_from_schemas() -> dict:
    """Equivalent of P0's labels.json, generated from the frozen schemas module."""
    from convurl_audit.common import schemas as s

    return {
        "schema_version": s.SCHEMA_VERSION,
        "reviewers": list(s.REVIEWERS),
        "queues": list(s.QUEUES),
        "queue_task": dict(s.QUEUE_TASK),
        "clip_subdir": dict(s.CLIP_SUBDIR),
        "review_stages": list(s.REVIEW_STAGES),
        "confidence": list(s.CONFIDENCE),
        "answer_fields": {f"{t}|{st}": {k: list(v) for k, v in spec.items()}
                          for (t, st), spec in s.ANSWER_FIELDS.items()},
        "review_record_fields": list(s.REVIEW_RECORD_FIELDS),
        "display_label": "STANDARD_AUDIT_SAMPLE",
    }


def write_wav(path: Path, seconds: float = 0.5, sr: int = 8000) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(b"\x00\x00" * int(seconds * sr))


def write_png(path: Path) -> None:
    """1x1 PNG, stdlib only."""
    path.parent.mkdir(parents=True, exist_ok=True)

    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data))

    raw = b"\x00\xff\x80\x00"
    png = (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0))
           + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))
    path.write_bytes(png)


def _row(rid, queue, task, order, rec, sub, timeline=""):
    return {
        "review_id": rid, "queue": queue, "task_type": task, "order_index": order,
        "recording_id": rec, "clip_file": f"clips/{sub}/{rid}.wav", "timeline_file": timeline,
        "clip_start_sec": 100.0, "clip_end_sec": 109.1, "target_start_sec": 103.2,
        "target_end_sec": 106.1, "target_start_in_clip_sec": 3.2, "target_end_in_clip_sec": 6.1,
        "display_label": "STANDARD_AUDIT_SAMPLE",
    }


def write_queue(handoff: Path, queue: str, rows: list[dict]) -> Path:
    p = handoff / "queues" / f"{queue}_queue.csv"
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=QUEUE_COLUMNS)
        w.writeheader()
        w.writerows(rows)
    return p


@pytest.fixture
def labels() -> dict:
    return labels_from_schemas()


@pytest.fixture
def handoff(tmp_path, labels) -> Path:
    """tmp handoff_reviewer/ with all four queues, clips, timelines and labels.json."""
    h = tmp_path / "handoff_reviewer"
    (h / "review_app").mkdir(parents=True)
    (h / "review_app" / "labels.json").write_text(json.dumps(labels, indent=2), encoding="utf-8")
    quick = [_row(f"Q{i:04d}", "quick_scan", "QUICK", i, "politics(1)", "quick") for i in range(3)]
    # order_index deliberately not in file order
    quick[0]["order_index"], quick[2]["order_index"] = 2, 0
    deep = [_row(f"D{i:04d}", "deep_audit", "DEEP", i, "scholar(2)", "deep",
                 timeline=f"clips/deep/D{i:04d}.png") for i in range(3)]
    overlap = [_row(f"O{i:04d}", "overlap_validation", "OVERLAP", i, "politics(17)", "overlap")
               for i in range(2)]
    double = [dict(deep[1], queue="double_review", order_index=0),
              dict(overlap[0], queue="double_review", order_index=1)]
    for q, rows in (("quick_scan", quick), ("deep_audit", deep), ("overlap_validation", overlap),
                    ("double_review", double)):
        write_queue(h, q, rows)
    for r in quick + deep + overlap:
        write_wav(h / r["clip_file"])
        if r["timeline_file"]:
            write_png(h / r["timeline_file"])
    return h
