"""The original CONVURL release must never change.

First run writes the baseline ``outputs/logs/qa/original_hashes.json`` (only if absent); every later
run recomputes sha256 of every file under the release root and compares.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

pytestmark = pytest.mark.real_data

REPO = Path(__file__).resolve().parents[2]
BASELINE = REPO / "outputs" / "logs" / "qa" / "original_hashes.json"


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        while chunk := fh.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def _release_root(real_root: Path) -> Path:
    # hash the whole "Conversations in the wild" tree when it is the parent of the data root
    for parent in real_root.parents:
        if parent.name == "Conversations in the wild":
            return parent
    return real_root


def snapshot(root: Path) -> dict[str, dict]:
    out = {}
    for p in sorted(root.rglob("*")):
        if p.is_file():
            out[p.relative_to(root).as_posix()] = {"size": p.stat().st_size, "sha256": _sha256(p)}
    return out


def test_original_release_unchanged(real_root):
    root = _release_root(real_root)
    snap = snapshot(root)
    assert snap, f"no files under {root}"
    if not BASELINE.exists():
        BASELINE.parent.mkdir(parents=True, exist_ok=True)
        BASELINE.write_text(json.dumps({"root": root.relative_to(REPO).as_posix() if root.is_relative_to(REPO)
                                        else root.name, "files": snap}, indent=1, sort_keys=True) + "\n",
                            encoding="utf-8")
        pytest.skip(f"baseline written with {len(snap)} files; later runs compare against it")
    base = json.loads(BASELINE.read_text(encoding="utf-8"))["files"]
    added = sorted(set(snap) - set(base))
    removed = sorted(set(base) - set(snap))
    changed = sorted(k for k in set(snap) & set(base) if snap[k] != base[k])
    assert not (added or removed or changed), f"added={added} removed={removed} changed={changed}"
