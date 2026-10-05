"""Overlap stage: read A2 segments / UEM (+ A1 durations), run the exact engine, write Parquet + manifest."""
from __future__ import annotations

import logging
import wave
from pathlib import Path
from typing import Iterable

import pandas as pd

from ..common import io, paths
from ..common import schemas as S
from ..common.config import AuditConfig
from ..common.provenance import utc_now, write_run_manifest
from .engine import compute_overlap

log = logging.getLogger(__name__)

STAGE = "overlap"
OUTPUT_SCHEMAS = {
    "activity_atoms": S.ACTIVITY_ATOMS,
    "overlap_events": S.OVERLAP_EVENTS,
    "pairwise_overlap": S.PAIRWISE_OVERLAP,
    "overlap_recording_summary": S.OVERLAP_RECORDING_SUMMARY,
}


def input_paths(cfg: AuditConfig) -> dict[str, Path]:
    ann = paths.intermediate_dir(cfg, "annotations")
    return {
        "segments": ann / "segments.parquet",
        "uem": ann / "uem.parquet",
        "recordings_base": paths.intermediate_dir(cfg, "inventory") / "recordings_base.parquet",
    }


def _durations_cs(cfg: AuditConfig, recording_ids: Iterable[str], base_path: Path) -> dict[str, float]:
    """Audio duration in cs = num_frames * 100 / sample_rate (exact for 8 kHz: 80 frames per cs)."""
    out: dict[str, float] = {}
    if base_path.exists():
        base = io.read_table(base_path)
        for rid, nf, sr in zip(base["recording_id"], base["num_frames"], base["sample_rate"]):
            if pd.notna(nf) and pd.notna(sr) and int(sr) > 0:
                out[str(rid)] = int(nf) * 100 / int(sr)
    fallback = []
    for rid in recording_ids:
        if rid in out:
            continue
        wav = paths.audio_path(cfg, rid)
        if wav.exists():  # fallback when A1 has not run: WAV header via stdlib
            with wave.open(str(wav), "rb") as w:
                out[rid] = w.getnframes() * 100 / w.getframerate()
            fallback.append(rid)
    if fallback:
        log.warning("recordings_base lacks %d recordings; durations read from WAV headers", len(fallback))
    return out


def run(cfg: AuditConfig, recording_ids: Iterable[str] | None = None) -> dict[str, Path]:
    started = utc_now()
    inp = input_paths(cfg)
    if not inp["segments"].exists():
        raise FileNotFoundError(f"overlap stage needs A2 output {inp['segments']}")
    segments = io.read_table(inp["segments"])
    uem: dict[str, tuple[int, int]] = {}
    if inp["uem"].exists():
        u = io.read_table(inp["uem"], S.UEM)
        for rid, s, e in zip(u["recording_id"], u["uem_start_cs"], u["uem_end_cs"]):
            if pd.notna(s) and pd.notna(e):
                uem[str(rid)] = (int(s), int(e))

    ids = sorted(set(segments["recording_id"].astype(str)) | set(uem)) if recording_ids is None \
        else sorted(set(recording_ids))
    durations = _durations_cs(cfg, ids, inp["recordings_base"])
    if recording_ids is not None:
        uem = {k: v for k, v in uem.items() if k in set(ids)}

    frames = compute_overlap(segments, durations, uem, recording_ids=ids)

    out_dir = paths.ensure(paths.intermediate_dir(cfg, STAGE))
    outputs: dict[str, Path] = {}
    for name, schema in OUTPUT_SCHEMAS.items():
        outputs[name] = io.write_table(frames[name], out_dir / f"{name}.parquet", schema)

    summ = frames["overlap_recording_summary"]
    extra = {"started_at": started, "num_recordings": len(ids), "recording_ids": ids}
    for scope in S.SCOPE:
        sc = summ[summ["scope"] == scope]
        extra[f"{scope.lower()}_totals_cs"] = {
            "speech_union": int(sc["speech_union_cs"].sum()),
            "overlap": int(sc["overlap_cs"].sum()),
            "num_events": int(sc["num_overlap_events"].sum()),
        }
    write_run_manifest(cfg, STAGE, [p for p in inp.values() if p.exists()], list(outputs.values()), extra)
    return outputs
