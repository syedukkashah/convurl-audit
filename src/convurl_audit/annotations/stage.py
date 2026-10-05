"""Annotations stage (A2): parse RTTM/UEM/lst, run structural QC, write tables.

Outputs in ``paths.intermediate_dir(cfg, "annotations")``:

* ``segments.parquet``                       schemas.SEGMENTS (every RTTM row, invalid ones included)
* ``annotation_flags.parquet``               schemas.ANNOTATION_FLAGS
* ``annotation_recording_summary.parquet``   schemas.ANNOTATION_RECORDING_SUMMARY (+ diagnostic
  extras: audio_duration_sec, overlap_cross_speaker_sec, num_exact_dup_groups)
* ``uem.parquet``                            checks.UEM_TABLE: recording_id, split, uem_start_cs/sec,
  uem_end_cs/sec, uem_path (repo-relative), uem_line, num_uem_rows. One row per recording with a
  usable UEM line (several usable rows are merged as min start / max end and counted).
* ``run_manifest.json``                      provenance

Audio durations come from ``intermediate_dir(cfg, "inventory")/recordings_base.parquet``
(num_frames / sample_rate, exact). If that file is absent the WAV headers are read with stdlib
``wave`` and a warning is logged. The original release is only ever opened read-only.
"""
from __future__ import annotations

import logging
import wave
from fractions import Fraction
from pathlib import Path

import pandas as pd

from ..common import io, paths, provenance
from ..common import schemas as S
from ..common.config import AuditConfig
from .checks import UEM_TABLE, AnalysisResult, Thresholds, analyze
from .parse import parse_lst_text, parse_rttm_text, parse_uem_text

log = logging.getLogger("convurl_audit.annotations")

STAGE = "annotations"


def _read_text(p: Path) -> str:
    return p.read_bytes().decode("utf-8-sig")


def _inventory(cfg: AuditConfig) -> pd.DataFrame | None:
    p = paths.intermediate_dir(cfg, "inventory") / "recordings_base.parquet"
    if not p.exists():
        return None
    return io.read_table(p)


def _durations_from_inventory(inv: pd.DataFrame) -> dict[str, Fraction | None]:
    out: dict[str, Fraction | None] = {}
    for row in inv.itertuples(index=False):
        nf, sr, dur = getattr(row, "num_frames", None), getattr(row, "sample_rate", None), getattr(row, "duration_sec", None)
        if pd.notna(nf) and pd.notna(sr) and int(sr) > 0:
            out[row.recording_id] = Fraction(int(nf), int(sr))
        elif pd.notna(dur):
            out[row.recording_id] = Fraction(repr(float(dur)))
        else:
            out[row.recording_id] = None
    return out


def _durations_from_wav(cfg: AuditConfig, ids) -> dict[str, Fraction | None]:
    out: dict[str, Fraction | None] = {}
    for rid in ids:
        p = paths.audio_path(cfg, rid)
        try:
            with wave.open(str(p), "rb") as w:
                out[rid] = Fraction(w.getnframes(), w.getframerate())
        except (OSError, wave.Error, EOFError) as e:
            log.warning("cannot read WAV header for %s (%s); duration-based checks skipped", rid, e)
            out[rid] = None
    return out


def load_inputs(cfg: AuditConfig):
    """Read lst/rttm/uem for every split. Returns (rttm_records, uem_records, lst_splits, inputs)."""
    rttm_records, uem_records, lst_splits, inputs = [], [], {}, []
    for split in cfg["splits"]:
        for kind in ("lst", "rttm", "uem"):
            p = paths.split_file(cfg, kind, split)
            if not p.exists():
                log.warning("missing %s file for split %s: %s", kind, split, paths.rel_to_repo(cfg, p))
                continue
            inputs.append(p)
            text, rel = _read_text(p), paths.rel_to_repo(cfg, p)
            if kind == "lst":
                for rid in parse_lst_text(text):
                    lst_splits.setdefault(rid, split)
            elif kind == "rttm":
                rttm_records.extend(parse_rttm_text(text, split, rel))
            else:
                uem_records.extend(parse_uem_text(text, split, rel))
    return rttm_records, uem_records, lst_splits, inputs


def compute(cfg: AuditConfig, recording_ids: list[str] | None = None) -> tuple[AnalysisResult, list[Path]]:
    rttm_records, uem_records, known, inputs = load_inputs(cfg)
    inv = _inventory(cfg)
    if inv is not None:
        inputs.append(paths.intermediate_dir(cfg, "inventory") / "recordings_base.parquet")
        for row in inv.itertuples(index=False):
            if pd.notna(row.split):
                known.setdefault(row.recording_id, row.split)
    if recording_ids is not None:
        wanted = set(recording_ids)
        rttm_records = [r for r in rttm_records if r.recording_id in wanted]
        uem_records = [u for u in uem_records if u.recording_id in wanted]
        known = {k: v for k, v in known.items() if k in wanted}
    all_ids = set(known) | {r.recording_id for r in rttm_records if r.recording_id} \
        | {u.recording_id for u in uem_records if u.recording_id}
    if inv is not None:
        durations = _durations_from_inventory(inv)
        for rid in all_ids - set(durations):
            log.warning("%s not in inventory; duration-based checks skipped", rid)
    else:
        log.warning("inventory/recordings_base.parquet absent; reading WAV headers directly")
        durations = _durations_from_wav(cfg, sorted(all_ids))
    th = Thresholds.from_mapping(cfg["annotations"])
    res = analyze(rttm_records, uem_records, known, durations, th, tuple(cfg["splits"]))
    return res, inputs


def run(cfg: AuditConfig, recording_ids: list[str] | None = None) -> dict[str, Path]:
    started = provenance.utc_now()
    res, inputs = compute(cfg, recording_ids)
    out_dir = paths.ensure(paths.intermediate_dir(cfg, STAGE))
    outputs = {
        "segments": io.write_table(res.segments, out_dir / "segments.parquet", S.SEGMENTS),
        "annotation_flags": io.write_table(res.flags, out_dir / "annotation_flags.parquet", S.ANNOTATION_FLAGS),
        "annotation_recording_summary": io.write_table(
            res.summary, out_dir / "annotation_recording_summary.parquet", S.ANNOTATION_RECORDING_SUMMARY),
        "uem": io.write_table(res.uem, out_dir / "uem.parquet", UEM_TABLE),
    }
    flag_counts = res.flags["flag_type"].value_counts().sort_index().to_dict() if len(res.flags) else {}
    provenance.write_run_manifest(
        cfg, STAGE, inputs=inputs, outputs=list(outputs.values()),
        extra={"started_at": started, "recording_ids": recording_ids,
               "num_segments": int(len(res.segments)),
               "num_valid_segments": int(res.segments["structurally_valid"].sum()) if len(res.segments) else 0,
               "flag_counts": {str(k): int(v) for k, v in flag_counts.items()},
               "thresholds": dict(cfg["annotations"])},
    )
    log.info("annotations: %d segments, %d flags", len(res.segments), len(res.flags))
    return outputs
