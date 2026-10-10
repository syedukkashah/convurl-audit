"""Build the zip that is sent to the Perceptual Reviewer.

    python scripts/package_handoff.py [--handoff handoff_reviewer] [--out outputs/handoff]

The zip contains everything the reviewer needs (app, README, labels, their three queues, clips)
and nothing they must not see:
  * no double_review_queue.csv (the Audit Engineer's hidden agreement subset),
  * no existing review_data/*.jsonl answers (an empty review_data/ folder is included),
  * no __pycache__ or other build debris.
The zip is deterministic (sorted entries, fixed timestamps), and a manifest with the sha256 of every
packed file is written next to it so the delivery can be verified later.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import zipfile
from pathlib import Path

from convurl_audit.common.io import _replace_with_retry

REPO = Path(__file__).resolve().parents[1]
QUEUES = ("quick_scan_queue.csv", "deep_audit_queue.csv", "overlap_validation_queue.csv")
FIXED_TIME = (2020, 1, 1, 0, 0, 0)


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def select_files(handoff: Path) -> list[Path]:
    """Files to ship, as paths relative to the handoff folder."""
    missing = [q for q in QUEUES if not (handoff / "queues" / q).exists()]
    if missing:
        raise SystemExit(f"queues missing in {handoff}: {missing}. Run the sampling and clips stages first.")
    picked = [Path("README_FOR_REVIEWER.md")]
    for p in sorted((handoff / "review_app").rglob("*")):
        rel = p.relative_to(handoff)
        if p.is_file() and "__pycache__" not in rel.parts and p.suffix != ".pyc":
            picked.append(rel)
    picked += [Path("queues") / q for q in QUEUES] + [Path("queues/queue_lock.json")]
    picked += sorted(p.relative_to(handoff) for p in (handoff / "clips").rglob("*") if p.is_file())
    for rel in picked:
        if not (handoff / rel).is_file():
            raise SystemExit(f"required file missing: {handoff / rel}")
    if not (handoff / "review_app" / "labels.json").is_file():
        raise SystemExit("review_app/labels.json missing: run scripts/export_labels.py")
    return picked


def check_clips(handoff: Path) -> None:
    """Every clip/timeline referenced by the shipped queues must be shipped too."""
    import csv
    for q in QUEUES:
        with open(handoff / "queues" / q, encoding="utf-8", newline="") as fh:
            for row in csv.DictReader(fh):
                for col in ("clip_file", "timeline_file"):
                    if row.get(col) and not (handoff / row[col]).is_file():
                        raise SystemExit(f"{q}: {row['review_id']} references missing {row[col]}")


def build(handoff: Path, out_dir: Path) -> tuple[Path, Path]:
    files = select_files(handoff)
    check_clips(handoff)
    out_dir.mkdir(parents=True, exist_ok=True)
    zpath = out_dir / "handoff_reviewer.zip"
    tmp = zpath.with_suffix(".zip.tmp")
    entries = []
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
        d = zipfile.ZipInfo("handoff_reviewer/review_data/", FIXED_TIME)
        d.external_attr = 0o40755 << 16
        z.writestr(d, b"")
        for rel in files:
            src = handoff / rel
            info = zipfile.ZipInfo(f"handoff_reviewer/{rel.as_posix()}", FIXED_TIME)
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            z.writestr(info, src.read_bytes())
            entries.append({"path": rel.as_posix(), "size": src.stat().st_size, "sha256": _sha256(src)})
    _replace_with_retry(tmp, zpath)  # Windows: target may be briefly held by AV/indexer
    manifest = {
        "zip": zpath.name,
        "zip_sha256": _sha256(zpath),
        "num_files": len(entries),
        "num_clips": sum(e["path"].startswith("clips/") and e["path"].endswith(".wav") for e in entries),
        "excluded": ["queues/double_review_queue.csv", "review_data/*.jsonl", "__pycache__"],
        "files": entries,
    }
    mpath = out_dir / "handoff_manifest.json"
    mpath.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return zpath, mpath


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--handoff", default=str(REPO / "handoff_reviewer"))
    ap.add_argument("--out", default=str(REPO / "outputs" / "handoff"))
    a = ap.parse_args(argv)
    zpath, mpath = build(Path(a.handoff), Path(a.out))
    m = json.loads(mpath.read_text(encoding="utf-8"))
    print(f"{zpath}  ({zpath.stat().st_size / 1e6:.1f} MB, {m['num_files']} files, {m['num_clips']} clips)")
    print(f"manifest: {mpath}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
