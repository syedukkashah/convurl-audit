"""Shared flag-row builder for inventory and audio QC (AUDIO_QC_FLAGS schema)."""
from __future__ import annotations

import json

import pandas as pd

from convurl_audit.common import schemas
from convurl_audit.common.ids import natural_key, stable_id

_PREFIX = {"inventory": "inv", "audio_qc": "aqc"}


def _r(x):
    return None if x is None else round(float(x), 6)


def make_flag(recording_id, flag_type, source, details: dict, start_sec=None, end_sec=None,
              severity=None) -> dict:
    assert flag_type in schemas.FLAG_TYPES, flag_type
    det = json.dumps(details, sort_keys=True, separators=(",", ":"), default=str)
    start_sec, end_sec = _r(start_sec), _r(end_sec)
    return {
        "flag_id": f"{_PREFIX[source]}_{stable_id(recording_id, flag_type, start_sec, end_sec, det, length=12)}",
        "recording_id": recording_id,
        "start_sec": start_sec,
        "end_sec": end_sec,
        "speaker_id": None,
        "flag_type": flag_type,
        "severity": severity or schemas.DEFAULT_SEVERITY[flag_type],
        "source": source,
        "details": det,
        "segment_id": None,
    }


def flags_frame(rows: list[dict]) -> pd.DataFrame:
    if not rows:
        return schemas.empty_frame(schemas.AUDIO_QC_FLAGS)
    df = pd.DataFrame(rows, columns=schemas.AUDIO_QC_FLAGS.names)
    for c in ("flag_id", "recording_id", "speaker_id", "flag_type", "severity", "source", "details",
              "segment_id"):
        df[c] = df[c].astype(object).where(df[c].notna(), None)
    for c in ("start_sec", "end_sec"):
        df[c] = df[c].astype("float64")
    # deterministic order: corpus-level (null recording) first, then natural recording order
    rec_ids = sorted({r for r in df["recording_id"].dropna()}, key=natural_key)
    rank = {r: i + 1 for i, r in enumerate(rec_ids)}
    key = df["recording_id"].map(lambda r: 0 if pd.isna(r) else rank[r]).astype("int64")
    df = df.assign(_k=key, _s=df["start_sec"].fillna(-1.0))
    df = df.sort_values(["_k", "_s", "flag_type", "flag_id"], kind="mergesort").drop(columns=["_k", "_s"])
    if df["flag_id"].duplicated().any():
        df = df.drop_duplicates("flag_id")
    return df.reset_index(drop=True)
