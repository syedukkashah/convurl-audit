"""Export the controlled review vocabularies from common/schemas.py to the review app.

    python scripts/export_labels.py [--config path] [--out path]

Writes handoff_reviewer/review_app/labels.json (deterministic, sorted keys). The review app reads
this file instead of importing the package, so the reviewer machine needs no pipeline install.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from convurl_audit.common import io, schemas as S
from convurl_audit.common.config import REPO_ROOT, load_config

DEFAULT_OUT = REPO_ROOT / "handoff_reviewer" / "review_app" / "labels.json"


def build_labels(cfg) -> dict:
    return {
        "schema_version": S.SCHEMA_VERSION,
        "reviewers": list(S.REVIEWERS),
        "queues": list(S.QUEUES),
        "queue_task": dict(S.QUEUE_TASK),
        "clip_subdir": dict(S.CLIP_SUBDIR),
        "review_stages": list(S.REVIEW_STAGES),
        "confidence": list(S.CONFIDENCE),
        "answer_fields": {
            f"{task}|{stage}": {k: list(v) for k, v in fields.items()}
            for (task, stage), fields in S.ANSWER_FIELDS.items()
        },
        "review_record_fields": list(S.REVIEW_RECORD_FIELDS),
        "display_label": cfg["review"]["display_label"],
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default=None)
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    args = ap.parse_args(argv)
    cfg = load_config(path=args.config)
    out = io.write_json(build_labels(cfg), Path(args.out))
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
