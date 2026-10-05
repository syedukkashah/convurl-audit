"""A1 audio QC stage: completes the QC fields of recordings_base and adds signal-level flags.

Reads ``intermediate_dir(cfg, "inventory")/{recordings_base,inventory_flags}.parquet`` and writes to
``intermediate_dir(cfg, "audio_qc")``:
  * recordings_base.parquet  (RECORDINGS_BASE, QC fields completed)
  * audio_qc_flags.parquet   (inventory flags + audio QC flags; AUDIO_QC_FLAGS schema)
  * audio_qc_report.csv      (human-readable per-recording QC summary)

audio_qc_status / audio_qc_flags consider only *audio* flags (MISSING_AUDIO, ZIP_CRC_MISMATCH,
HEADER_FRAME_MISMATCH and the signal flags). Annotation-side inventory flags (ID_SET_MISMATCH,
MULTI_SPLIT_RECORDING) and corpus-level EMPTY_METADATA_DIR stay in the flag table but do not change
a recording's audio status. Status: FAIL if any HIGH, WARN if any MEDIUM, else PASS.
"""
from __future__ import annotations

import logging
import math
from pathlib import Path

import pandas as pd

from convurl_audit.common import io, paths, provenance, schemas
from convurl_audit.common.config import AuditConfig
from convurl_audit.common.ids import natural_key
from convurl_audit.audio_qc.metrics import compute_metrics
from convurl_audit.inventory.flags import flags_frame, make_flag

log = logging.getLogger(__name__)
STAGE = "audio_qc"
SOURCE = "audio_qc"

AUDIO_FLAG_TYPES = frozenset({
    "MISSING_AUDIO", "ZIP_CRC_MISMATCH", "HEADER_FRAME_MISMATCH", "TELEPHONE_BANDWIDTH_8K",
    "CLIPPING", "LOW_RMS", "DC_OFFSET", "DIGITAL_SILENCE",
})


def _clean(v):
    return None if v is None or (isinstance(v, float) and math.isnan(v)) else v


def qc_flags(recording_id: str, m: dict, qc_cfg) -> list[dict]:
    """Signal-level flags from one recording's metrics."""
    out = []
    if m["sample_rate"] == 8000:
        out.append(make_flag(recording_id, "TELEPHONE_BANDWIDTH_8K", SOURCE, {"sample_rate": 8000}))
    if m["clip_fraction"] is not None and m["clip_fraction"] > float(qc_cfg["clip_frac_flag"]):
        out.append(make_flag(recording_id, "CLIPPING", SOURCE, {
            "clip_fraction": round(m["clip_fraction"], 8), "clipped_samples": m["clipped_samples"],
            "clip_abs": int(qc_cfg["clip_abs"]), "threshold": float(qc_cfg["clip_frac_flag"])},
            start_sec=m["first_clip_sec"], end_sec=m["last_clip_sec"]))
    if m["rms_dbfs"] is not None and m["rms_dbfs"] < float(qc_cfg["low_rms_dbfs"]):
        out.append(make_flag(recording_id, "LOW_RMS", SOURCE, {
            "rms_dbfs": round(m["rms_dbfs"], 4) if math.isfinite(m["rms_dbfs"]) else "-inf",
            "threshold": float(qc_cfg["low_rms_dbfs"])}))
    if m["dc_offset"] is not None and abs(m["dc_offset"]) > float(qc_cfg["dc_offset_flag"]):
        out.append(make_flag(recording_id, "DC_OFFSET", SOURCE, {
            "dc_offset": round(m["dc_offset"], 8), "threshold": float(qc_cfg["dc_offset_flag"])}))
    if (m["longest_digital_silence_sec"] or 0) >= float(qc_cfg["digital_silence_min_sec"]):
        out.append(make_flag(recording_id, "DIGITAL_SILENCE", SOURCE, {
            "duration_sec": round(m["longest_digital_silence_sec"], 6),
            "threshold": float(qc_cfg["digital_silence_min_sec"])},
            start_sec=m["silence_start_sec"], end_sec=m["silence_end_sec"]))
    return out


def status_of(severities) -> str:
    sev = set(severities)
    if "HIGH" in sev:
        return "FAIL"
    if "MEDIUM" in sev:
        return "WARN"
    return "PASS"


def build(cfg: AuditConfig, rec: pd.DataFrame, inv_flags: pd.DataFrame,
          recording_ids: list[str] | None = None):
    qc_cfg = cfg["audio_qc"]
    if recording_ids is not None:
        keep = set(recording_ids)
        rec = rec[rec["recording_id"].isin(keep)]
        inv_flags = inv_flags[inv_flags["recording_id"].isna() | inv_flags["recording_id"].isin(keep)]
    rec = rec.copy().reset_index(drop=True)
    new_flags: list[dict] = []
    report = []
    for i, r in rec.iterrows():
        rid = r["recording_id"]
        m = None
        ap = _clean(r["audio_path"])
        if ap is not None:
            src = cfg.repo_root / ap if not Path(ap).is_absolute() else Path(ap)
            try:
                m = compute_metrics(src, int(qc_cfg["chunk_frames"]), int(qc_cfg["clip_abs"]))
            except Exception as e:  # unreadable audio -> H1 candidate
                new_flags.append(make_flag(rid, "HEADER_FRAME_MISMATCH", SOURCE,
                                           {"error": f"{type(e).__name__}: {e}"}))
        if m is not None:
            for k in ("peak_dbfs", "rms_dbfs", "clip_fraction", "dc_offset", "longest_digital_silence_sec"):
                rec.at[i, k] = m[k]
            new_flags.extend(qc_flags(rid, m, qc_cfg))
            if _clean(r["num_frames"]) is not None and m["frames_read"] != int(r["num_frames"]):
                new_flags.append(make_flag(rid, "HEADER_FRAME_MISMATCH", SOURCE, {
                    "header_frames": int(r["num_frames"]), "frames_decoded": m["frames_read"]}))
        report.append({"recording_id": rid, **({k: m[k] for k in (
            "peak_dbfs", "rms_dbfs", "clip_fraction", "clipped_samples", "dc_offset",
            "longest_digital_silence_sec", "silence_start_sec", "silence_end_sec")} if m else {})})

    all_flags = pd.concat([inv_flags, flags_frame(new_flags)], ignore_index=True) \
        if len(new_flags) else inv_flags.copy()
    all_flags = flags_frame(all_flags.astype(object).where(all_flags.notna(), None).to_dict("records"))

    audio = all_flags[all_flags["flag_type"].isin(AUDIO_FLAG_TYPES) & all_flags["recording_id"].notna()]
    by_rec = {rid: g for rid, g in audio.groupby("recording_id")}
    statuses, lists = [], []
    for rid in rec["recording_id"]:
        g = by_rec.get(rid)
        if g is None:
            statuses.append("PASS")
            lists.append([])
        else:
            statuses.append(status_of(g["severity"]))
            lists.append(sorted(set(g["flag_type"])))
    rec["audio_qc_status"] = pd.Series(statuses, dtype=object)
    rec["audio_qc_flags"] = lists
    rep = pd.DataFrame(report)
    if len(rep):
        rep.insert(1, "audio_qc_status", statuses)
        rep.insert(2, "audio_qc_flags", [";".join(x) for x in lists])
    order = sorted(range(len(rec)), key=lambda j: natural_key(rec.at[j, "recording_id"]))
    rec = rec.iloc[order].reset_index(drop=True)
    return rec, all_flags, rep


def run(cfg: AuditConfig, recording_ids: list[str] | None = None) -> dict[str, Path]:
    started = provenance.utc_now()
    inv_dir = paths.intermediate_dir(cfg, "inventory")
    in_rec = inv_dir / "recordings_base.parquet"
    in_flags = inv_dir / "inventory_flags.parquet"
    rec = io.read_table(in_rec, schemas.RECORDINGS_BASE)
    inv_flags = io.read_table(in_flags, schemas.AUDIO_QC_FLAGS)
    rec, flags, rep = build(cfg, rec, inv_flags, recording_ids)
    out_dir = paths.ensure(paths.intermediate_dir(cfg, STAGE))
    outputs = {
        "recordings_base": out_dir / "recordings_base.parquet",
        "audio_qc_flags": out_dir / "audio_qc_flags.parquet",
        "audio_qc_report": out_dir / "audio_qc_report.csv",
    }
    io.write_table(rec, outputs["recordings_base"], schemas.RECORDINGS_BASE)
    io.write_table(flags, outputs["audio_qc_flags"], schemas.AUDIO_QC_FLAGS)
    io.write_csv(rep, outputs["audio_qc_report"])
    provenance.write_run_manifest(
        cfg, STAGE, inputs=[in_rec, in_flags], outputs=list(outputs.values()),
        extra={"started_at": started, "recording_ids": rec["recording_id"].tolist(),
               "thresholds": dict(cfg["audio_qc"]),
               "status_counts": rec["audio_qc_status"].value_counts().sort_index().to_dict()},
        hash_inputs=True,
    )
    log.info("audio_qc: %d recordings, %d flags", len(rec), len(flags))
    return outputs
