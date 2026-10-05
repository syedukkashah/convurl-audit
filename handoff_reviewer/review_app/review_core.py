"""Pure-python logic for the Perceptual Reviewer app (no Streamlit, no convurl_audit imports).

Everything the Streamlit UI needs lives here so it can be unit-tested:
loading labels/queues, resume computation, revision-chain resolution, record building and
validation, and the append-only JSONL log.

Only the stdlib and pandas are used so the whole ``handoff_reviewer/`` folder can be zipped
and run on another machine with ``pip install streamlit pandas``.
"""
from __future__ import annotations

import datetime as _dt
import hashlib
import json
import os
import uuid
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

APP_DIR = Path(__file__).resolve().parent
HANDOFF_ENV = "CONVURL_HANDOFF_DIR"

QUEUE_COLUMNS = (
    "review_id", "queue", "task_type", "order_index", "recording_id", "clip_file", "timeline_file",
    "clip_start_sec", "clip_end_sec", "target_start_sec", "target_end_sec",
    "target_start_in_clip_sec", "target_end_in_clip_sec", "display_label",
)
FLOAT_COLUMNS = (
    "clip_start_sec", "clip_end_sec", "target_start_sec", "target_end_sec",
    "target_start_in_clip_sec", "target_end_in_clip_sec",
)
STAGES_FOR_TASK = {"QUICK": ("SINGLE",), "OVERLAP": ("SINGLE",), "DEEP": ("BLIND", "FINAL")}

RECORD_FIELDS = {  # name -> (type, nullable); mirrors schemas.REVIEW_RECORD_FIELDS
    "schema_version": (str, False),
    "record_id": (str, False),
    "review_id": (str, False),
    "queue": (str, False),
    "reviewer_id": (str, False),
    "stage": (str, False),
    "answers": (dict, False),
    "confidence": (str, False),
    "notes": (str, True),
    "clip_sha256": (str, True),
    "queue_sha256": (str, True),
    "submitted_at": (str, False),
    "elapsed_ms": (int, True),
    "supersedes_record_id": (str, True),
    "revision_reason": (str, True),
}


class ReviewError(ValueError):
    """Raised when a submission is refused (invalid record or stage order)."""


# --------------------------------------------------------------------------------------------
# Paths and labels
# --------------------------------------------------------------------------------------------


def resolve_handoff_dir() -> Path:
    """Handoff root: $CONVURL_HANDOFF_DIR if set, else the parent of this app folder."""
    env = os.environ.get(HANDOFF_ENV, "").strip()
    return Path(env).resolve() if env else APP_DIR.parent


def labels_path(handoff_dir: Path) -> Path:
    p = Path(handoff_dir) / "review_app" / "labels.json"
    return p if p.exists() else APP_DIR / "labels.json"


def load_labels(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as fh:
        labels = json.load(fh)
    required = ("schema_version", "reviewers", "queues", "queue_task", "review_stages",
                "confidence", "answer_fields", "display_label")
    missing = [k for k in required if k not in labels]
    if missing:
        raise ValueError(f"labels.json is missing keys {missing}")
    return labels


def answer_spec(labels: dict, task_type: str, stage: str) -> dict[str, list[str]]:
    spec = labels["answer_fields"].get(f"{task_type}|{stage}")
    if spec is None:
        raise ReviewError(f"stage {stage} is not valid for task {task_type}")
    return spec


def queue_csv_path(handoff_dir: Path, queue: str) -> Path:
    return Path(handoff_dir) / "queues" / f"{queue}_queue.csv"


DEFAULT_REVIEWER_QUEUES = {
    "perceptual_reviewer": ("quick_scan", "deep_audit", "overlap_validation"),
    "audit_engineer": ("double_review",),
}
POST_REVEAL_PREFIX = "POST_REVEAL: "


def reviewer_queues(labels: dict, reviewer_id: str) -> list[str]:
    """Queues assigned to a reviewer: labels["reviewer_queues"] if present, else the default map."""
    mapping = labels.get("reviewer_queues") or DEFAULT_REVIEWER_QUEUES
    assigned = mapping.get(reviewer_id, ())
    return [q for q in labels["queues"] if q in assigned]


def available_queues(handoff_dir: Path, labels: dict, reviewer_id: str | None = None) -> list[str]:
    """Queues whose CSV exists, restricted to the reviewer's assignment when reviewer_id is given."""
    qs = labels["queues"] if reviewer_id is None else reviewer_queues(labels, reviewer_id)
    return [q for q in qs if queue_csv_path(handoff_dir, q).exists()]


def review_data_dir(handoff_dir: Path) -> Path:
    return Path(handoff_dir) / "review_data"


def records_path(handoff_dir: Path, reviewer_id: str) -> Path:
    return review_data_dir(handoff_dir) / f"review_results__{reviewer_id}.jsonl"


# --------------------------------------------------------------------------------------------
# Queues
# --------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Item:
    review_id: str
    queue: str
    task_type: str
    order_index: int
    recording_id: str
    clip_file: str
    timeline_file: str  # "" when absent
    clip_start_sec: float
    clip_end_sec: float
    target_start_sec: float
    target_end_sec: float
    target_start_in_clip_sec: float
    target_end_in_clip_sec: float
    display_label: str

    @property
    def stages(self) -> tuple[str, ...]:
        return STAGES_FOR_TASK[self.task_type]

    @property
    def clip_duration_sec(self) -> float:
        return self.clip_end_sec - self.clip_start_sec


def load_queue(handoff_dir: Path, queue: str, labels: dict | None = None) -> list[Item]:
    path = queue_csv_path(handoff_dir, queue)
    df = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8")
    missing = [c for c in QUEUE_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"{path.name} is missing columns {missing}")
    items = []
    for row in df.to_dict("records"):
        task = row["task_type"].strip()
        if task not in STAGES_FOR_TASK:
            raise ValueError(f"{path.name}: unknown task_type {task!r} for {row['review_id']}")
        items.append(Item(
            review_id=row["review_id"].strip(),
            queue=row["queue"].strip() or queue,
            task_type=task,
            order_index=int(float(row["order_index"])),
            recording_id=row["recording_id"],
            clip_file=row["clip_file"].strip(),
            timeline_file=row["timeline_file"].strip(),
            display_label=row["display_label"].strip()
            or (labels or {}).get("display_label", "STANDARD_AUDIT_SAMPLE"),
            **{c: float(row[c]) for c in FLOAT_COLUMNS},
        ))
    ids = [it.review_id for it in items]
    if len(ids) != len(set(ids)):
        raise ValueError(f"{path.name} contains duplicate review_ids")
    return sorted(items, key=lambda it: (it.order_index, it.review_id))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def locked_queue_sha256(handoff_dir: Path, queue: str) -> str | None:
    """sha256 recorded for this queue in queues/queue_lock.json, or None if unknown.

    Keys may be bare file names or paths; matched on the file name. Values may be a hex
    string or an object with a ``sha256`` key.
    """
    lock = Path(handoff_dir) / "queues" / "queue_lock.json"
    if not lock.exists():
        return None
    try:
        with open(lock, "r", encoding="utf-8") as fh:
            data = json.load(fh)
    except (OSError, ValueError):
        return None
    if isinstance(data, dict) and isinstance(data.get("files"), dict):
        data = data["files"]
    if not isinstance(data, dict):
        return None
    target = queue_csv_path(handoff_dir, queue).name
    for key, val in data.items():
        if Path(str(key).replace("\\", "/")).name == target:
            if isinstance(val, dict):
                val = val.get("sha256")
            return val if isinstance(val, str) else None
    return None


def queue_lock_mismatch(handoff_dir: Path, queue: str) -> bool:
    """True when a lock exists for the queue and the CSV on disk no longer matches it."""
    locked = locked_queue_sha256(handoff_dir, queue)
    return locked is not None and locked != sha256_file(queue_csv_path(handoff_dir, queue))


# --------------------------------------------------------------------------------------------
# JSONL log (append-only)
# --------------------------------------------------------------------------------------------


def read_records(handoff_dir: Path, reviewer_id: str) -> tuple[list[dict], list[str]]:
    """Read ONLY this reviewer's own file. Unparseable lines are skipped with a warning."""
    path = records_path(handoff_dir, reviewer_id)
    records, warnings = [], []
    if not path.exists():
        return records, warnings
    with open(path, "rb") as fh:
        raw = fh.read()
    lines = raw.split(b"\n")
    for n, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            rec = json.loads(line.decode("utf-8"))
            if not isinstance(rec, dict) or "review_id" not in rec or "stage" not in rec:
                raise ValueError("not a review record")
        except (ValueError, UnicodeDecodeError):
            where = "last line" if n >= len(lines) - 1 else f"line {n}"
            warnings.append(f"Skipped an unreadable {where} in {path.name} "
                            "(probably an interrupted save). Nothing else was affected.")
            continue
        records.append(rec)
    return records, warnings


def append_record(handoff_dir: Path, record: dict) -> Path:
    """Append one JSON line; flush + fsync. Never rewrites existing content."""
    path = records_path(handoff_dir, record["reviewer_id"])
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(record, ensure_ascii=False, sort_keys=False) + "\n"
    needs_newline = False
    if path.exists() and path.stat().st_size > 0:
        with open(path, "rb") as fh:
            fh.seek(-1, os.SEEK_END)
            needs_newline = fh.read(1) != b"\n"  # torn last line: keep it on its own line
    with open(path, "a", encoding="utf-8", newline="\n") as fh:
        if needs_newline:
            fh.write("\n")
        fh.write(line)
        fh.flush()
        os.fsync(fh.fileno())
    return path


# --------------------------------------------------------------------------------------------
# Revision chains, progress and resume
# --------------------------------------------------------------------------------------------


def effective_records(records: list[dict]) -> dict[tuple[str, str, str], dict]:
    """Map (queue, review_id, stage) -> latest effective record.

    A record is superseded when a later record names it in ``supersedes_record_id``.
    Among non-superseded records of one key (e.g. an accidental double save) the last
    one in file order wins. Chain A -> B -> C resolves to C.
    """
    superseded = {r.get("supersedes_record_id") for r in records if r.get("supersedes_record_id")}
    out: dict[tuple[str, str, str], dict] = {}
    for r in records:  # file order
        if r.get("record_id") in superseded:
            continue
        out[(r.get("queue"), r.get("review_id"), r.get("stage"))] = r
    return out


def record_history(records: list[dict], queue: str, review_id: str, stage: str) -> list[dict]:
    return [r for r in records
            if (r.get("queue"), r.get("review_id"), r.get("stage")) == (queue, review_id, stage)]


def completed_stages(item: Item, effective: dict, queue: str) -> list[str]:
    return [s for s in item.stages if (queue, item.review_id, s) in effective]


def next_stage(item: Item, effective: dict, queue: str) -> str | None:
    """First required stage not yet done (stages are strictly ordered)."""
    for s in item.stages:
        if (queue, item.review_id, s) not in effective:
            return s
    return None


def is_complete(item: Item, effective: dict, queue: str) -> bool:
    return next_stage(item, effective, queue) is None


def progress(items: list[Item], effective: dict, queue: str) -> tuple[int, int]:
    return sum(is_complete(it, effective, queue) for it in items), len(items)


def resume_index(items: list[Item], effective: dict, queue: str,
                 skipped: set[str] | frozenset = frozenset()) -> int | None:
    """Index of the first item (in order_index) that is not complete and not skipped.

    If every incomplete item has been skipped, the first skipped one is returned so the
    reviewer is brought back to it; None means the queue is finished.
    """
    first_skipped = None
    for i, it in enumerate(items):
        if is_complete(it, effective, queue):
            continue
        if it.review_id in skipped:
            if first_skipped is None:
                first_skipped = i
            continue
        return i
    return first_skipped


def check_stage_allowed(item: Item, stage: str, effective: dict, queue: str,
                        revision: bool = False) -> None:
    """Raise ReviewError unless ``stage`` may be submitted now for ``item``."""
    if stage not in item.stages:
        raise ReviewError(f"stage {stage} is not valid for a {item.task_type} item")
    done = (queue, item.review_id, stage) in effective
    if revision:
        if not done:
            raise ReviewError("only a saved answer can be revised")
        return
    if done:
        raise ReviewError("this answer is already saved; use 'Revise a previous answer' to change it")
    idx = item.stages.index(stage)
    for prev in item.stages[:idx]:
        if (queue, item.review_id, prev) not in effective:
            raise ReviewError(f"the {prev} step must be saved before {stage}")


# --------------------------------------------------------------------------------------------
# Records
# --------------------------------------------------------------------------------------------


def utc_now_iso() -> str:
    return _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def build_record(*, labels: dict, item: Item, queue: str, reviewer_id: str, stage: str,
                 answers: dict, confidence: str | None, notes: str | None,
                 clip_sha256: str | None, queue_sha256: str | None, elapsed_ms: int | None,
                 supersedes_record_id: str | None = None,
                 revision_reason: str | None = None) -> dict:
    notes = (notes or "").strip() or None
    reason = (revision_reason or "").strip() or None
    return {
        "schema_version": labels["schema_version"],
        "record_id": uuid.uuid4().hex,
        "review_id": item.review_id,
        "queue": queue,
        "reviewer_id": reviewer_id,
        "stage": stage,
        "answers": dict(answers),
        "confidence": confidence,
        "notes": notes,
        "clip_sha256": clip_sha256,
        "queue_sha256": queue_sha256,
        "submitted_at": utc_now_iso(),
        "elapsed_ms": None if elapsed_ms is None else int(elapsed_ms),
        "supersedes_record_id": supersedes_record_id,
        "revision_reason": reason,
    }


def validate_record(rec: dict, labels: dict, task_type: str | None = None) -> list[str]:
    """Problems with a record (empty list = valid). Same rules as schemas.validate_review_record."""
    errs = []
    extra = [k for k in rec if k not in RECORD_FIELDS]
    if extra:
        errs.append(f"unexpected fields {extra}")
    for name, (typ, nullable) in RECORD_FIELDS.items():
        if name not in rec:
            errs.append(f"missing {name}")
            continue
        v = rec[name]
        if v is None:
            if not nullable:
                errs.append(f"{name} is null")
        elif not isinstance(v, typ) or (typ is int and isinstance(v, bool)):
            errs.append(f"{name} has type {type(v).__name__}")
    if errs:
        return errs
    if rec["reviewer_id"] not in labels["reviewers"]:
        errs.append(f"unknown reviewer_id {rec['reviewer_id']!r}")
    if rec["queue"] not in labels["queues"]:
        errs.append(f"unknown queue {rec['queue']!r}")
    if rec["stage"] not in labels["review_stages"]:
        errs.append(f"unknown stage {rec['stage']!r}")
    if rec["confidence"] not in labels["confidence"]:
        errs.append(f"bad confidence {rec['confidence']!r}")
    if rec["supersedes_record_id"] and not rec["revision_reason"]:
        errs.append("revision without revision_reason")
    if task_type is not None:
        spec = labels["answer_fields"].get(f"{task_type}|{rec['stage']}")
        if spec is None:
            errs.append(f"stage {rec['stage']} invalid for task {task_type}")
        else:
            for k, allowed in spec.items():
                if rec["answers"].get(k) not in allowed:
                    errs.append(f"answers.{k}={rec['answers'].get(k)!r} not in vocabulary")
            for k in rec["answers"]:
                if k not in spec:
                    errs.append(f"unexpected answers.{k}")
    return errs


def missing_fields(labels: dict, task_type: str, stage: str, answers: dict,
                   confidence: str | None) -> list[str]:
    """Names of required questions the reviewer has not answered yet."""
    spec = answer_spec(labels, task_type, stage)
    out = [k for k in spec if answers.get(k) is None]
    if confidence is None:
        out.append("confidence")
    return out


def submit(*, handoff_dir: Path, labels: dict, item: Item, queue: str, reviewer_id: str,
           stage: str, answers: dict, confidence: str | None, notes: str | None,
           elapsed_ms: int | None, clip_sha256: str | None = None,
           queue_sha256: str | None = None, revise: bool = False,
           revision_reason: str | None = None) -> dict:
    """Validate and append one record; returns it. Raises ReviewError on refusal.

    Re-reads the reviewer's own log so stage order and the supersede target are always
    computed from what is on disk (safe across reruns and multiple tabs).

    Revising a DEEP BLIND record: allowed (for mis-clicks), but the annotation timeline is
    revealed as soon as BLIND is first saved, so any BLIND revision is no longer blind. Its
    ``revision_reason`` is therefore automatically prefixed with ``"POST_REVEAL: "`` so the
    record is identifiable as non-blind; agreement analysis (A7) uses the original BLIND.
    """
    missing = missing_fields(labels, item.task_type, stage, answers, confidence)
    if missing:
        raise ReviewError("Please answer: " + ", ".join(m.replace("_", " ") for m in missing))
    records, _ = read_records(handoff_dir, reviewer_id)
    eff = effective_records(records)
    check_stage_allowed(item, stage, eff, queue, revision=revise)
    supersedes = None
    if revise:
        if not (revision_reason or "").strip():
            raise ReviewError("Please give a short reason for the revision.")
        supersedes = eff[(queue, item.review_id, stage)]["record_id"]
        revision_reason = revision_reason.strip()
        if stage == "BLIND" and not revision_reason.startswith(POST_REVEAL_PREFIX):
            revision_reason = POST_REVEAL_PREFIX + revision_reason
    rec = build_record(labels=labels, item=item, queue=queue, reviewer_id=reviewer_id, stage=stage,
                       answers=answers, confidence=confidence, notes=notes,
                       clip_sha256=clip_sha256, queue_sha256=queue_sha256, elapsed_ms=elapsed_ms,
                       supersedes_record_id=supersedes,
                       revision_reason=revision_reason if revise else None)
    errs = validate_record(rec, labels, item.task_type)
    if errs:
        raise ReviewError("Record refused: " + "; ".join(errs))
    append_record(handoff_dir, rec)
    return rec


# --------------------------------------------------------------------------------------------
# Display helpers
# --------------------------------------------------------------------------------------------


def format_abs_time(sec: float) -> str:
    """mm:ss.s, or h:mm:ss.s for recordings longer than an hour."""
    tenths = int(round(float(sec) * 10))
    h, rem = divmod(tenths, 36000)
    m, rem = divmod(rem, 600)
    s, t = divmod(rem, 10)
    return f"{h}:{m:02d}:{s:02d}.{t}" if h else f"{m:02d}:{s:02d}.{t}"


def pretty(value: str) -> str:
    """CROWD_OR_APPLAUSE -> 'Crowd Or Applause'; '3+' stays '3+'."""
    return " ".join(w.capitalize() for w in str(value).split("_"))
