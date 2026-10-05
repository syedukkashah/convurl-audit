"""Frozen table schemas and controlled vocabularies (schema-v1).

CLAUDE.md §9 fields are kept verbatim; everything else here is additive.
Conventions:
  * Every time column exists twice: ``*_cs`` (int64 centiseconds, exact) and ``*_sec`` (float64 = cs / 100).
  * ``validate`` checks required columns, dtypes, nullability and enum membership. Extra columns are
    allowed (stages may add diagnostics) unless ``strict=True``.
  * Changing anything in this file after the ``schema-v1`` tag needs an approved change request.

Pre-tag changes applied from the QA Day-1 review (2026-10-05):
  M1 recordings_base.split / annotation_recording_summary.split nullable (WAV in no split file = H1 case).
  M2 UEM table frozen here (was private to annotations).  M3 QC_STATUS gains NOT_RUN (inventory placeholder).
  M4 manual_audit_findings.queue accepts double_review.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

SCHEMA_VERSION = "schema-v1"

# --------------------------------------------------------------------------------------------
# Controlled vocabularies
# --------------------------------------------------------------------------------------------

SPLITS = ("train", "dev", "test")
DOMAINS = ("politics", "scholar", "unknown")

SEVERITY = ("INFO", "LOW", "MEDIUM", "HIGH")
QC_STATUS = ("PASS", "WARN", "FAIL", "NOT_RUN")  # NOT_RUN: inventory placeholder before audio_qc
SCOPE = ("FULL", "UEM")  # FULL = all structurally valid RTTM; UEM = clipped to the UEM span
FLAG_SOURCE = ("inventory", "audio_qc", "annotations")

FLAG_TYPES = (
    # spec §9.3
    "NEGATIVE_START",
    "ZERO_DURATION",
    "OUT_OF_BOUNDS",
    "DUPLICATE_ROW",
    "MISSING_SPEAKER_ID",
    "SAME_SPEAKER_SELF_OVERLAP",
    "MISSING_RTTM",
    "MISSING_UEM",
    # schema-v1 additions (annotations)
    "RTTM_BEYOND_UEM",
    "UEM_SHORTER_THAN_AUDIO",
    "UNANNOTATED_TAIL",
    "LONG_INTERNAL_GAP",
    "SHORT_SEGMENT",
    "TIMESTAMP_PRECISION",
    "IDENTICAL_INTERVAL_OVERLAP_CONVENTION",
    "MALFORMED_LINE",
    # schema-v1 additions (inventory / audio QC)
    "EMPTY_METADATA_DIR",
    "MISSING_AUDIO",
    "ID_SET_MISMATCH",
    "MULTI_SPLIT_RECORDING",
    "ZIP_CRC_MISMATCH",
    "HEADER_FRAME_MISMATCH",
    "TELEPHONE_BANDWIDTH_8K",
    "CLIPPING",
    "LOW_RMS",
    "DC_OFFSET",
    "DIGITAL_SILENCE",
)

# Flags whose presence makes a segment structurally_valid = False.
INVALIDATING_FLAGS = frozenset(
    {"NEGATIVE_START", "ZERO_DURATION", "OUT_OF_BOUNDS", "DUPLICATE_ROW", "MISSING_SPEAKER_ID",
     "TIMESTAMP_PRECISION", "MALFORMED_LINE"}
)

DEFAULT_SEVERITY = {
    "NEGATIVE_START": "HIGH",
    "ZERO_DURATION": "HIGH",
    "OUT_OF_BOUNDS": "HIGH",  # LOW when within annotations.out_of_bounds_tol_sec (segment stays valid)
    "DUPLICATE_ROW": "MEDIUM",
    "MISSING_SPEAKER_ID": "HIGH",
    "SAME_SPEAKER_SELF_OVERLAP": "MEDIUM",
    "MISSING_RTTM": "HIGH",
    "MISSING_UEM": "MEDIUM",
    "RTTM_BEYOND_UEM": "LOW",  # MEDIUM when overshoot > annotations.uem_tol_sec
    "UEM_SHORTER_THAN_AUDIO": "LOW",
    "UNANNOTATED_TAIL": "MEDIUM",
    "LONG_INTERNAL_GAP": "LOW",
    "SHORT_SEGMENT": "LOW",
    "TIMESTAMP_PRECISION": "MEDIUM",
    "IDENTICAL_INTERVAL_OVERLAP_CONVENTION": "INFO",
    "MALFORMED_LINE": "HIGH",
    "EMPTY_METADATA_DIR": "INFO",
    "MISSING_AUDIO": "HIGH",
    "ID_SET_MISMATCH": "HIGH",
    "MULTI_SPLIT_RECORDING": "HIGH",
    "ZIP_CRC_MISMATCH": "HIGH",
    "HEADER_FRAME_MISMATCH": "HIGH",
    "TELEPHONE_BANDWIDTH_8K": "INFO",
    "CLIPPING": "MEDIUM",
    "LOW_RMS": "LOW",
    "DC_OFFSET": "LOW",
    "DIGITAL_SILENCE": "LOW",
}

# Half-open [lo, hi) bins; must line up with configs/audit.yaml overlap.bin_edges_sec.
DURATION_BIN_EDGES_SEC = (0.0, 0.25, 0.5, 1.0, 2.0, 5.0, float("inf"))
DURATION_BIN_LABELS = ("<0.25", "0.25-0.50", "0.50-1.00", "1.00-2.00", "2.00-5.00", ">=5.00")

# Review workflow
QUEUES = ("quick_scan", "deep_audit", "overlap_validation", "double_review")
TASK_TYPES = ("QUICK", "DEEP", "OVERLAP")
QUEUE_TASK = {"quick_scan": "QUICK", "deep_audit": "DEEP", "overlap_validation": "OVERLAP"}
CLIP_SUBDIR = {"quick_scan": "quick", "deep_audit": "deep", "overlap_validation": "overlap"}
REVIEW_STAGES = ("BLIND", "FINAL", "SINGLE")  # DEEP = BLIND then FINAL; QUICK/OVERLAP = SINGLE
REVIEWERS = ("perceptual_reviewer", "audit_engineer")

ANNOTATION_RESULT = (
    "CORRECT",
    "MINOR_BOUNDARY_ERROR",
    "WRONG_SPEAKER",
    "MISSED_SPEECH",
    "FALSE_SPEECH",
    "MISSED_OVERLAP",
    "FALSE_OVERLAP",
    "UNCERTAIN",
)
AUDIBLE_SPEAKER_COUNT = ("0", "1", "2", "3+", "UNCERTAIN")
OVERLAP_PRESENT = ("YES", "NO", "UNCERTAIN")
CONFIDENCE = ("HIGH", "MEDIUM", "LOW")
LANGUAGE_CONDITION = ("URDU_DOMINANT", "URDU_ENGLISH_MIXED", "ENGLISH_DOMINANT", "OTHER", "UNCERTAIN")
AUDIO_QUALITY = ("CLEAN", "MODERATE", "DIFFICULT", "UNCERTAIN")
BACKGROUND = ("NONE", "MUSIC", "NOISE", "CROWD_OR_APPLAUSE", "MULTIPLE", "UNCERTAIN")

# Which answer fields each (task, stage) records. Keys are the JSONL ``answers`` keys.
ANSWER_FIELDS = {
    ("QUICK", "SINGLE"): {
        "audio_quality": AUDIO_QUALITY,
        "language_condition": LANGUAGE_CONDITION,
        "background": BACKGROUND,
    },
    ("OVERLAP", "SINGLE"): {
        "overlap_present": OVERLAP_PRESENT,
        "audible_speaker_count": AUDIBLE_SPEAKER_COUNT,
    },
    ("DEEP", "BLIND"): {
        "audible_speaker_count": AUDIBLE_SPEAKER_COUNT,
        "overlap_present": OVERLAP_PRESENT,
    },
    ("DEEP", "FINAL"): {
        "annotation_result": ANNOTATION_RESULT,
    },
}

# --------------------------------------------------------------------------------------------
# Table schemas
# --------------------------------------------------------------------------------------------

STR, I64, F64, BOOL, LIST_STR = "string", "int64", "float64", "bool", "list<string>"


@dataclass(frozen=True)
class Col:
    name: str
    dtype: str
    nullable: bool = False
    enum: tuple[str, ...] | None = None


@dataclass(frozen=True)
class TableSchema:
    name: str
    columns: tuple[Col, ...]
    key: tuple[str, ...]          # unique key, also the deterministic sort order
    doc: str = ""
    sort_by: tuple[str, ...] = field(default=())

    @property
    def names(self) -> list[str]:
        return [c.name for c in self.columns]

    @property
    def order(self) -> list[str]:
        return list(self.sort_by or self.key)


def _t(prefix: str, nullable: bool = False) -> tuple[Col, ...]:
    """start/end/duration in both cs and sec."""
    out = []
    for part in ("start", "end", "duration"):
        out.append(Col(f"{prefix}{part}_cs", I64, nullable))
        out.append(Col(f"{prefix}{part}_sec", F64, nullable))
    return tuple(out)


FLAG_COLUMNS = (
    Col("flag_id", STR),
    Col("recording_id", STR, nullable=True),  # null only for corpus-level flags (e.g. EMPTY_METADATA_DIR)
    Col("start_sec", F64, nullable=True),
    Col("end_sec", F64, nullable=True),
    Col("speaker_id", STR, nullable=True),
    Col("flag_type", STR, enum=FLAG_TYPES),
    Col("severity", STR, enum=SEVERITY),
    Col("source", STR, enum=FLAG_SOURCE),
    Col("details", STR),  # compact JSON object, sort_keys=True
    Col("segment_id", STR, nullable=True),
)

RECORDINGS_BASE = TableSchema(
    "recordings_base",
    (
        Col("recording_id", STR),
        Col("safe_id", STR),
        Col("domain", STR, enum=DOMAINS),
        Col("split", STR, nullable=True, enum=SPLITS),  # null = in no split file (H1 case)
        Col("audio_path", STR, nullable=True),  # repo-relative POSIX
        Col("duration_sec", F64, nullable=True),
        Col("num_frames", I64, nullable=True),
        Col("sample_rate", I64, nullable=True),
        Col("channels", I64, nullable=True),
        Col("sample_width_bytes", I64, nullable=True),
        Col("codec", STR, nullable=True),
        Col("file_size", I64, nullable=True),
        Col("sha256", STR, nullable=True),
        Col("zip_crc32_match", BOOL, nullable=True),
        Col("header_frames_match", BOOL, nullable=True),
        Col("rttm_path", STR, nullable=True),
        Col("uem_path", STR, nullable=True),
        Col("transcript_path", STR, nullable=True),
        Col("audio_qc_status", STR, enum=QC_STATUS),
        Col("audio_qc_flags", LIST_STR),
        Col("peak_dbfs", F64, nullable=True),
        Col("rms_dbfs", F64, nullable=True),
        Col("clip_fraction", F64, nullable=True),
        Col("dc_offset", F64, nullable=True),
        Col("longest_digital_silence_sec", F64, nullable=True),
    ),
    key=("recording_id",),
    doc="A1 output. One row per recording ID seen in any lst/uem/rttm/wav.",
)

RECORDINGS = TableSchema(
    "recordings",
    RECORDINGS_BASE.columns
    + (
        Col("speech_duration_sec", F64, nullable=True),
        Col("speaker_count", I64, nullable=True),
        Col("overlap_duration_sec", F64, nullable=True),
        Col("overlap_ratio", F64, nullable=True),  # overlap / speech union, FULL scope
        Col("manual_quality_category", STR, nullable=True, enum=AUDIO_QUALITY),
    ),
    key=("recording_id",),
    doc="Final §9.1 table assembled by A7 from recordings_base + overlap summary + review findings.",
)

SEGMENTS = TableSchema(
    "segments",
    (
        Col("segment_id", STR),  # {safe_id}__{rttm_line:05d}; rttm_line is the 1-based physical line in its split file
        Col("recording_id", STR),
        Col("speaker_local_id", STR, nullable=True),
        *_t(""),
        Col("split", STR, enum=SPLITS),
        Col("rttm_line", I64),
        Col("inside_uem", BOOL),  # segment lies entirely within [uem_start, uem_end]
        Col("source_annotation", STR),  # repo-relative rttm path
        Col("structurally_valid", BOOL),
        Col("exact_dup_group_id", STR, nullable=True),  # identical (start,end) shared by >=2 speakers
        Col("exact_dup_group_size", I64),  # 1 when not part of a group
    ),
    key=("segment_id",),
    sort_by=("recording_id", "start_cs", "end_cs", "speaker_local_id", "segment_id"),
    doc="A2 output. Every RTTM row, invalid ones included (structurally_valid=False). "
        "Unparseable times are stored as the lenient-rounded value.",
)

ANNOTATION_FLAGS = TableSchema(
    "annotation_flags", FLAG_COLUMNS, key=("flag_id",),
    sort_by=("recording_id", "start_sec", "flag_type", "flag_id"),
    doc="A2 output. Different-speaker overlap is NOT a flag.",
)

AUDIO_QC_FLAGS = TableSchema(
    "audio_qc_flags", FLAG_COLUMNS, key=("flag_id",),
    sort_by=("recording_id", "start_sec", "flag_type", "flag_id"),
    doc="A1 output. Same columns as annotation_flags.",
)

ANNOTATION_RECORDING_SUMMARY = TableSchema(
    "annotation_recording_summary",
    (
        Col("recording_id", STR),
        Col("split", STR, nullable=True, enum=SPLITS),  # null = in no split file (H1 case)
        Col("num_segments", I64),
        Col("num_valid_segments", I64),
        Col("speaker_count", I64),
        Col("uem_start_sec", F64, nullable=True),
        Col("uem_end_sec", F64, nullable=True),
        Col("annotated_start_sec", F64, nullable=True),  # min start of valid segments
        Col("annotated_end_sec", F64, nullable=True),    # max end of valid segments
        Col("tail_unannotated_sec", F64, nullable=True),  # audio duration - annotated_end
        Col("largest_internal_gap_sec", F64, nullable=True),
        Col("rttm_beyond_uem_sec", F64, nullable=True),  # max(0, annotated_end - uem_end)
        Col("num_flags", I64),
    ),
    key=("recording_id",),
)

ACTIVITY_ATOMS = TableSchema(
    "activity_atoms",
    (
        Col("recording_id", STR),
        Col("scope", STR, enum=SCOPE),
        Col("atom_index", I64),
        *_t(""),
        Col("active_speaker_count", I64),  # >= 1; silence is not stored
        Col("speaker_ids", LIST_STR),      # natural-sorted
        Col("event_id", STR, nullable=True),  # overlap event containing this atom (count >= 2)
    ),
    key=("recording_id", "scope", "atom_index"),
    doc="A4 output. Maximal intervals with a constant active-speaker set, from structurally valid segments.",
)

OVERLAP_EVENTS = TableSchema(
    "overlap_events",
    (
        Col("event_id", STR),  # {safe_id}__{scope}__ov{n:05d}
        Col("recording_id", STR),
        Col("scope", STR, enum=SCOPE),
        *_t(""),
        Col("active_speaker_count", I64),  # max over atoms
        Col("min_active_speaker_count", I64),
        Col("num_atoms", I64),
        Col("speaker_ids", LIST_STR),  # union over atoms, natural-sorted
        Col("duration_bin", STR, enum=DURATION_BIN_LABELS),
    ),
    key=("event_id",),
    sort_by=("recording_id", "scope", "start_cs"),
    doc="A4 output (§9.4). Maximal contiguous intervals with >= 2 active speakers.",
)

PAIRWISE_OVERLAP = TableSchema(
    "pairwise_overlap",
    (
        Col("recording_id", STR),
        Col("scope", STR, enum=SCOPE),
        Col("speaker_a", STR),  # natural order: speaker_a < speaker_b
        Col("speaker_b", STR),
        Col("overlap_cs", I64),
        Col("overlap_sec", F64),
        Col("num_events", I64),
    ),
    key=("recording_id", "scope", "speaker_a", "speaker_b"),
    doc="A4 output. 3-speaker time counts toward each of its 3 pairs.",
)

OVERLAP_RECORDING_SUMMARY = TableSchema(
    "overlap_recording_summary",
    (
        Col("recording_id", STR),
        Col("scope", STR, enum=SCOPE),
        Col("recording_duration_sec", F64),  # audio duration (FULL) or UEM span (UEM)
        Col("speech_union_cs", I64),
        Col("speech_union_sec", F64),
        Col("overlap_cs", I64),
        Col("overlap_sec", F64),
        Col("overlap_ratio_speech", F64),
        Col("overlap_ratio_recording", F64),
        Col("num_overlap_events", I64),
        Col("mean_event_sec", F64, nullable=True),
        Col("median_event_sec", F64, nullable=True),
        Col("max_event_sec", F64, nullable=True),
        Col("overlap_2spk_sec", F64),
        Col("overlap_3spk_sec", F64),
        Col("overlap_4plus_sec", F64),
        # plus per-bin columns: events_bin_{i} (int64) and sec_bin_{i} (float64), i = index into DURATION_BIN_LABELS
    ),
    key=("recording_id", "scope"),
)

UEM = TableSchema(
    "uem",
    (
        Col("recording_id", STR),
        Col("split", STR, enum=SPLITS),
        Col("uem_start_cs", I64),
        Col("uem_start_sec", F64),
        Col("uem_end_cs", I64),
        Col("uem_end_sec", F64),
        Col("uem_path", STR),  # repo-relative
        Col("uem_line", I64),  # physical line of the first usable row
        Col("num_uem_rows", I64),  # >1 means several usable rows were merged (min start, max end)
    ),
    key=("recording_id",),
    doc="A2 output, read by A4. One row per recording with a usable UEM line.",
)

TURNS = TableSchema(
    "turns",
    (
        Col("turn_id", STR),  # {safe_id}__{speaker_local_id}__t{n:04d}
        Col("recording_id", STR),
        Col("speaker_local_id", STR),
        *_t(""),
        Col("num_segments", I64),
        Col("merge_gap_sec", F64),
    ),
    key=("turn_id",),
    sort_by=("recording_id", "start_cs", "speaker_local_id"),
    doc="A3 output. Valid segments of one speaker merged when gap <= merge_gap_sec.",
)

SPEAKER_OCCURRENCES = TableSchema(
    "speaker_occurrences",
    (
        Col("recording_id", STR),
        Col("speaker_local_id", STR),
        Col("total_speech_cs", I64),  # union of the speaker's valid segments (self-overlap counted once)
        Col("total_speech_sec", F64),
        Col("clean_speech_cs", I64),
        Col("clean_speech_sec", F64),
        Col("overlap_speech_cs", I64),
        Col("overlap_speech_sec", F64),
        Col("overlap_ratio", F64),
        Col("overlap_2spk_sec", F64),
        Col("overlap_3plus_sec", F64),
        Col("num_segments", I64),
        Col("turn_count", I64),
        Col("mean_turn_sec", F64),
        Col("median_turn_sec", F64),
        Col("num_overlap_events", I64),
        Col("num_unique_co_speakers", I64),
        Col("speech_share", F64),  # total_speech / sum of total_speech in recording
        Col("dominance_rank", I64),  # 1 = most speech in recording
        Col("possible_global_speaker_id", STR, nullable=True),
        Col("possible_repeat_speaker", BOOL, nullable=True),
        Col("identity_confidence", F64, nullable=True),
    ),
    key=("recording_id", "speaker_local_id"),
    doc="A3 output (§9.5). One row per speaker with >= 1 structurally valid segment (FULL scope). "
        "Identity fields stay null unless a recurrence module runs.",
)

QUEUE_INTERNAL = TableSchema(
    "queue_internal",
    (
        Col("review_id", STR),  # e.g. Q0001 / D0001 / O0001; unique across all queues
        Col("queue", STR, enum=QUEUES[:3]),
        Col("order_index", I64),  # 0-based presentation order inside the queue (seeded shuffle)
        Col("recording_id", STR),
        Col("domain", STR, enum=DOMAINS),
        *_t("target_"),
        Col("clip_start_cs", I64),
        Col("clip_end_cs", I64),
        Col("clip_start_sec", F64),
        Col("clip_end_sec", F64),
        Col("stratum", STR),
        Col("selection_reason", STR),
        Col("inclusion_prob", F64),
        Col("is_control", BOOL),
        Col("in_double_review", BOOL),
        Col("source_ref", STR, nullable=True),  # event_id / segment_id / turn_id / flag_id
    ),
    key=("review_id",),
    sort_by=("queue", "order_index"),
    doc="A5 output. NEVER copied to handoff_reviewer/ (contains stratum and selection reason).",
)

HANDOFF_QUEUE = TableSchema(
    "handoff_queue",
    (
        Col("review_id", STR),
        Col("queue", STR, enum=QUEUES),
        Col("task_type", STR, enum=TASK_TYPES),
        Col("order_index", I64),
        Col("recording_id", STR),
        Col("clip_file", STR),       # relative to handoff_reviewer/
        Col("timeline_file", STR, nullable=True),  # DEEP only, revealed after BLIND
        Col("clip_start_sec", F64),
        Col("clip_end_sec", F64),
        Col("target_start_sec", F64),
        Col("target_end_sec", F64),
        Col("target_start_in_clip_sec", F64),
        Col("target_end_in_clip_sec", F64),
        Col("display_label", STR),
    ),
    key=("queue", "review_id"),
    sort_by=("queue", "order_index"),
    doc="CSV handed to the reviewer. No stratum/reason columns. double_review rows reuse "
        "review_ids from deep_audit / overlap_validation.",
)

CLIPS_MANIFEST = TableSchema(
    "clips_manifest",
    (
        Col("review_id", STR),
        Col("queue", STR, enum=QUEUES[:3]),
        Col("recording_id", STR),
        Col("source_audio_path", STR),
        Col("source_audio_sha256", STR),
        Col("clip_path", STR),  # repo-relative
        Col("clip_sha256", STR),
        Col("timeline_path", STR, nullable=True),
        Col("clip_start_sec", F64),
        Col("clip_end_sec", F64),
        Col("target_start_sec", F64),
        Col("target_end_sec", F64),
        Col("start_frame", I64),
        Col("num_frames", I64),
        Col("sample_rate", I64),
    ),
    key=("review_id",),
)

MANUAL_AUDIT_FINDINGS = TableSchema(
    "manual_audit_findings",
    (
        Col("review_id", STR),
        Col("reviewer_id", STR, enum=REVIEWERS),
        Col("recording_id", STR),
        Col("target_start_sec", F64),
        Col("target_end_sec", F64),
        Col("audible_speaker_count", STR, nullable=True, enum=AUDIBLE_SPEAKER_COUNT),
        Col("overlap_present", STR, nullable=True, enum=OVERLAP_PRESENT),
        Col("annotation_result", STR, nullable=True, enum=ANNOTATION_RESULT),
        Col("audio_quality", STR, nullable=True, enum=AUDIO_QUALITY),
        Col("language_condition", STR, nullable=True, enum=LANGUAGE_CONDITION),
        Col("confidence", STR, nullable=True, enum=CONFIDENCE),
        Col("notes", STR, nullable=True),
        Col("review_timestamp", STR),  # ISO-8601 UTC of the effective (latest non-superseded) record
        # schema-v1 additions
        Col("queue", STR, enum=QUEUES),  # double_review = audit_engineer answers; join agreement on review_id
        Col("background", STR, nullable=True, enum=BACKGROUND),
        Col("blind_record_id", STR, nullable=True),
        Col("final_record_id", STR, nullable=True),
        Col("num_revisions", I64),
    ),
    key=("review_id", "reviewer_id"),
    doc="A7 output (§9.6). One row per (item, reviewer) after revisions are resolved and BLIND+FINAL merged.",
)

TABLES: dict[str, TableSchema] = {
    s.name: s
    for s in (
        RECORDINGS_BASE, RECORDINGS, SEGMENTS, ANNOTATION_FLAGS, AUDIO_QC_FLAGS,
        ANNOTATION_RECORDING_SUMMARY, UEM, ACTIVITY_ATOMS, OVERLAP_EVENTS, PAIRWISE_OVERLAP,
        OVERLAP_RECORDING_SUMMARY, TURNS, SPEAKER_OCCURRENCES, QUEUE_INTERNAL, HANDOFF_QUEUE,
        CLIPS_MANIFEST, MANUAL_AUDIT_FINDINGS,
    )
}

# --------------------------------------------------------------------------------------------
# Review JSONL record (handoff_reviewer/review_data/review_results__{reviewer_id}.jsonl)
# --------------------------------------------------------------------------------------------

REVIEW_RECORD_FIELDS = {
    "schema_version": (str, False),
    "record_id": (str, False),         # uuid4 hex
    "review_id": (str, False),
    "queue": (str, False),             # queue file the item was answered from
    "reviewer_id": (str, False),
    "stage": (str, False),             # REVIEW_STAGES
    "answers": (dict, False),          # keys/values per ANSWER_FIELDS[(task, stage)]
    "confidence": (str, False),        # CONFIDENCE
    "notes": (str, True),
    "clip_sha256": (str, True),
    "queue_sha256": (str, True),
    "submitted_at": (str, False),      # ISO-8601 UTC
    "elapsed_ms": (int, True),
    "supersedes_record_id": (str, True),
    "revision_reason": (str, True),    # required when supersedes_record_id is set
}


def validate_review_record(rec: dict, task_type: str | None = None) -> list[str]:
    """Return a list of problems (empty = valid)."""
    errs = []
    for name, (typ, nullable) in REVIEW_RECORD_FIELDS.items():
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
    if rec["reviewer_id"] not in REVIEWERS:
        errs.append(f"unknown reviewer_id {rec['reviewer_id']!r}")
    if rec["queue"] not in QUEUES:
        errs.append(f"unknown queue {rec['queue']!r}")
    if rec["stage"] not in REVIEW_STAGES:
        errs.append(f"unknown stage {rec['stage']!r}")
    if rec["confidence"] not in CONFIDENCE:
        errs.append(f"bad confidence {rec['confidence']!r}")
    if rec["supersedes_record_id"] and not rec["revision_reason"]:
        errs.append("revision without revision_reason")
    if task_type is not None:
        spec = ANSWER_FIELDS.get((task_type, rec["stage"]))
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


# --------------------------------------------------------------------------------------------
# DataFrame validation
# --------------------------------------------------------------------------------------------


class SchemaError(ValueError):
    pass


def _all(s: pd.Series, pred) -> bool:
    """True if pred holds for every (non-null) value; vacuously True when empty. Never calls .map on
    extension dtypes (an all-null pandas "string" column used to raise TypeError here)."""
    return all(bool(pred(v)) for v in s.tolist())


def _dtype_ok(series: pd.Series, dtype: str) -> bool:
    s = series.dropna()
    if dtype == I64:
        return pd.api.types.is_integer_dtype(series.dtype) or (
            series.dtype == object
            and _all(s, lambda v: isinstance(v, (int, np.integer)) and not isinstance(v, (bool, np.bool_)))
        )
    if dtype == F64:
        # object dtype is accepted when every non-null value is a real number (e.g. an all-None column)
        return pd.api.types.is_float_dtype(series.dtype) or pd.api.types.is_integer_dtype(series.dtype) or (
            series.dtype == object
            and _all(s, lambda v: isinstance(v, (int, float, np.integer, np.floating))
                     and not isinstance(v, (bool, np.bool_)))
        )
    if dtype == BOOL:
        return pd.api.types.is_bool_dtype(series.dtype) or _all(s, lambda v: isinstance(v, (bool, np.bool_)))
    if dtype == STR:
        return pd.api.types.is_string_dtype(series.dtype) and _all(s, lambda v: isinstance(v, str))
    if dtype == LIST_STR:
        return _all(
            s,
            lambda v: hasattr(v, "__iter__") and not isinstance(v, (str, bytes))
            and all(isinstance(x, str) for x in v),
        )
    raise ValueError(dtype)


def validate(df: pd.DataFrame, schema: TableSchema | str, strict: bool = False) -> None:
    """Raise SchemaError listing every problem found."""
    if isinstance(schema, str):
        schema = TABLES[schema]
    problems = []
    missing = [c.name for c in schema.columns if c.name not in df.columns]
    if missing:
        problems.append(f"missing columns {missing}")
    if strict:
        extra = [c for c in df.columns if c not in schema.names]
        if extra:
            problems.append(f"unexpected columns {extra}")
    for c in schema.columns:
        if c.name not in df.columns:
            continue
        col = df[c.name]
        if not c.nullable and col.isna().any():
            problems.append(f"{c.name}: {int(col.isna().sum())} nulls in non-nullable column")
        if len(col) and not _dtype_ok(col, c.dtype):
            problems.append(f"{c.name}: expected {c.dtype}, got {col.dtype}")
        if c.enum is not None:
            bad = sorted(set(col.dropna()) - set(c.enum))
            if bad:
                problems.append(f"{c.name}: values outside vocabulary {bad[:5]}")
    key = [k for k in schema.key if k in df.columns]
    if len(key) == len(schema.key) and df.duplicated(key).any():
        problems.append(f"duplicate key {schema.key}: {int(df.duplicated(key).sum())} rows")
    if problems:
        raise SchemaError(f"{schema.name}: " + "; ".join(problems))


def empty_frame(schema: TableSchema | str) -> pd.DataFrame:
    """Typed zero-row DataFrame, so empty outputs still carry the schema."""
    if isinstance(schema, str):
        schema = TABLES[schema]
    pd_types = {STR: "string", I64: "int64", F64: "float64", BOOL: "bool", LIST_STR: "object"}
    return pd.DataFrame({c.name: pd.Series(dtype=pd_types[c.dtype]) for c in schema.columns})
