"""The reviewer zip: right contents, nothing hidden leaks, deterministic, opens without the repo."""
from __future__ import annotations

import importlib.util
import json
import zipfile
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
HANDOFF = REPO / "handoff_reviewer"
spec = importlib.util.spec_from_file_location("package_handoff", REPO / "scripts" / "package_handoff.py")
pkg = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pkg)

needs_queues = pytest.mark.skipif(not (HANDOFF / "queues" / "quick_scan_queue.csv").exists(),
                                  reason="main handoff queues not built")


@needs_queues
def test_zip_contents_and_determinism(tmp_path):
    z1, m1 = pkg.build(HANDOFF, tmp_path / "a")
    z2, _ = pkg.build(HANDOFF, tmp_path / "b")
    assert z1.read_bytes() == z2.read_bytes()
    names = zipfile.ZipFile(z1).namelist()
    assert all(n.startswith("handoff_reviewer/") for n in names)
    rel = {n.split("/", 1)[1] for n in names}
    for must in ("README_FOR_REVIEWER.md", "review_app/app.py", "review_app/review_core.py",
                 "review_app/labels.json", "review_app/run_review.bat", "queues/queue_lock.json",
                 "queues/quick_scan_queue.csv", "queues/deep_audit_queue.csv",
                 "queues/overlap_validation_queue.csv", "review_data/"):
        assert must in rel, must
    assert not any("double_review" in n or n.endswith(".jsonl") or "__pycache__" in n for n in names)
    m = json.loads(m1.read_text(encoding="utf-8"))
    assert m["num_files"] == len(names) - 1  # + the empty review_data/ directory entry
    assert m["num_clips"] == sum(n.endswith(".wav") for n in names)


@needs_queues
def test_every_queued_clip_is_shipped(tmp_path):
    import csv
    z, _ = pkg.build(HANDOFF, tmp_path)
    names = set(zipfile.ZipFile(z).namelist())
    for q in pkg.QUEUES:
        with open(HANDOFF / "queues" / q, encoding="utf-8", newline="") as fh:
            for row in csv.DictReader(fh):
                assert f"handoff_reviewer/{row['clip_file']}" in names
                if row.get("timeline_file"):
                    assert f"handoff_reviewer/{row['timeline_file']}" in names


def test_missing_queues_fail_clearly(tmp_path):
    (tmp_path / "review_app").mkdir()
    with pytest.raises(SystemExit, match="queues missing"):
        pkg.build(tmp_path, tmp_path / "out")
