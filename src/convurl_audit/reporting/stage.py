"""reporting stage: final tables, measured / observed findings, agreement, figures, markdown reports.

Works with or without sampling / clips / review_import outputs (the main run has no queues until the
Audit Engineer promotes them): human-evidence sections then say "pending".
If ``handoff_reviewer/review_data/SIMULATED`` exists, every human-evidence output is labelled
SIMULATED (used only by demo runs; never present in the real handoff).
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterable

import pandas as pd

from ..common import io, paths
from ..common import schemas as S
from ..common.config import AuditConfig
from ..common.provenance import utc_now, write_run_manifest
from ..review_import import core as RI
from . import figures, measured, observed, reports

STAGE = "reporting"


def input_paths(cfg: AuditConfig) -> dict[str, Path]:
    i = lambda st, f: paths.intermediate_dir(cfg, st) / f  # noqa: E731
    return {
        "recordings_base": i("audio_qc", "recordings_base.parquet"),
        "audio_qc_flags": i("audio_qc", "audio_qc_flags.parquet"),
        "segments": i("annotations", "segments.parquet"),
        "annotation_flags": i("annotations", "annotation_flags.parquet"),
        "annotation_summary": i("annotations", "annotation_recording_summary.parquet"),
        "uem": i("annotations", "uem.parquet"),
        "overlap_events": i("overlap", "overlap_events.parquet"),
        "overlap_summary": i("overlap", "overlap_recording_summary.parquet"),
        "pairwise": i("overlap", "pairwise_overlap.parquet"),
        "speaker_occurrences": i("speakers", "speaker_occurrences.parquet"),
        "turns": i("speakers", "turns.parquet"),
        "turn_sensitivity": i("speakers", "turn_sensitivity.csv"),
        "speaker_corpus_stats": i("speakers", "speaker_corpus_stats.csv"),
    }


OPTIONAL = {
    "queue_internal": ("sampling", "queue_internal.parquet"),
    "manual_audit_findings": ("review_import", "manual_audit_findings.parquet"),
    "import_summary": ("review_import", "import_summary.json"),
    "clips_manifest": ("clips", "clips_manifest.parquet"),
}

SCHEMA_OF = {
    "recordings_base": S.RECORDINGS_BASE, "audio_qc_flags": S.AUDIO_QC_FLAGS, "segments": S.SEGMENTS,
    "annotation_flags": S.ANNOTATION_FLAGS, "annotation_summary": S.ANNOTATION_RECORDING_SUMMARY, "uem": S.UEM,
    "overlap_events": S.OVERLAP_EVENTS, "overlap_summary": S.OVERLAP_RECORDING_SUMMARY,
    "pairwise": S.PAIRWISE_OVERLAP, "speaker_occurrences": S.SPEAKER_OCCURRENCES, "turns": S.TURNS,
}


def load_tables(cfg: AuditConfig, recording_ids: Iterable[str] | None) -> measured.Tables:
    inp = input_paths(cfg)
    missing = [str(p) for p in inp.values() if not p.exists()]
    if missing:
        raise FileNotFoundError(f"reporting stage needs upstream outputs: {missing}")
    frames = {}
    for k, p in inp.items():
        frames[k] = io.read_table(p, SCHEMA_OF[k]) if k in SCHEMA_OF else pd.read_csv(p)
    if recording_ids is not None:
        keep = set(recording_ids)
        for k, df in frames.items():
            if "recording_id" in df.columns and k != "turn_sensitivity":
                frames[k] = df[df["recording_id"].isin(keep) | df["recording_id"].isna()].reset_index(drop=True)
            elif k == "turn_sensitivity":
                frames[k] = df[df["recording_id"].isin(keep | {"ALL"})].reset_index(drop=True)
    return measured.Tables(**frames)


def build_recordings(t: measured.Tables, quality: dict[str, str]) -> pd.DataFrame:
    rec = t.recordings_base.copy()
    full = t.overlap_summary[t.overlap_summary["scope"] == "FULL"].set_index("recording_id")
    spk = t.speaker_occurrences.groupby("recording_id").size()
    rid = rec["recording_id"]
    rec["speech_duration_sec"] = rid.map(full["speech_union_sec"]).astype("float64")
    rec["speaker_count"] = rid.map(spk).astype("Int64")
    rec["overlap_duration_sec"] = rid.map(full["overlap_sec"]).astype("float64")
    rec["overlap_ratio"] = rid.map(full["overlap_ratio_speech"]).astype("float64")
    rec["manual_quality_category"] = rid.map(quality).astype("string")
    return rec


def queue_sizes(cfg: AuditConfig, qi: pd.DataFrame | None) -> dict[str, int] | None:
    if qi is not None:
        sizes = qi.groupby("queue").size().to_dict()
        sizes["double_review"] = int(qi["in_double_review"].sum())
        return {k: int(v) for k, v in sizes.items()}
    qdir = paths.handoff_dir(cfg) / "queues"
    found = {}
    for q in S.QUEUES:
        p = qdir / f"{q}_queue.csv"
        if p.exists():
            found[q] = int(len(pd.read_csv(p)))
    return found or None


def run(cfg: AuditConfig, recording_ids: Iterable[str] | None = None) -> dict[str, Path]:
    started = utc_now()
    ids = None if recording_ids is None else sorted(set(recording_ids))
    t = load_tables(cfg, ids)
    opt = {k: paths.intermediate_dir(cfg, st) / f for k, (st, f) in OPTIONAL.items()}
    qi = io.read_table(opt["queue_internal"], S.QUEUE_INTERNAL) if opt["queue_internal"].exists() else None
    findings = (io.read_table(opt["manual_audit_findings"], S.MANUAL_AUDIT_FINDINGS)
                if opt["manual_audit_findings"].exists() else RI.finalize(pd.DataFrame()))
    if ids is not None and len(findings):
        findings = findings[findings["recording_id"].isin(set(ids))].reset_index(drop=True)
    simulated = (paths.handoff_dir(cfg) / "review_data" / "SIMULATED").exists()
    status = "NO_REVIEWS" if findings.empty else ("SIMULATED" if simulated else "REAL")
    seed = int(cfg["sampling"]["seed"])
    sizes = queue_sizes(cfg, qi)

    tdir, fdir, rdir = (paths.ensure(d(cfg)) for d in (paths.tables_dir, paths.figures_dir, paths.reports_dir))
    out: dict[str, Path] = {}

    # final tables -------------------------------------------------------------------------
    recs = build_recordings(t, observed.modal_quality(findings))
    out["recordings"] = io.write_table(recs, tdir / "recordings.parquet", S.RECORDINGS)
    for name, df, schema in (
        ("segments", t.segments, S.SEGMENTS), ("annotation_flags", t.annotation_flags, S.ANNOTATION_FLAGS),
        ("audio_qc_flags", t.audio_qc_flags, S.AUDIO_QC_FLAGS),
        ("speaker_occurrences", t.speaker_occurrences, S.SPEAKER_OCCURRENCES), ("turns", t.turns, S.TURNS),
        ("overlap_events", t.overlap_events, S.OVERLAP_EVENTS), ("pairwise_overlap", t.pairwise, S.PAIRWISE_OVERLAP),
        ("overlap_recording_summary", t.overlap_summary, S.OVERLAP_RECORDING_SUMMARY),
        ("manual_audit_findings", findings, S.MANUAL_AUDIT_FINDINGS),
    ):
        out[name] = io.write_table(df, tdir / f"{name}.parquet", schema)

    # findings -----------------------------------------------------------------------------
    meas = measured.measured_findings(t)
    out["measured_findings"] = io.write_csv(meas, rdir / "measured_findings.csv")
    obs = observed.observed_findings(findings, seed, queue_sizes=sizes,
                                     overlap_cell_events=observed.overlap_cell_event_counts(t.overlap_events))
    agr, confusions = observed.agreement(findings, seed)
    obs.insert(len(obs.columns), "data_status", status)
    agr.insert(len(agr.columns), "data_status", status)
    out["observed_findings"] = io.write_csv(obs, rdir / "observed_findings.csv")
    out["agreement_summary"] = io.write_csv(agr, rdir / "agreement_summary.csv")
    for k, cm in sorted(confusions.items()):
        out[f"agreement_confusion__{k}"] = io.write_csv(cm, rdir / f"agreement_confusion__{k}.csv")

    # figures + reports --------------------------------------------------------------------
    for k, p in figures.make_all(t, fdir).items():
        out[f"figure__{k}"] = p
    ctx = reports.Context(meas=meas, obs=obs, agr=agr, findings=findings, status=status, queue_sizes=sizes,
                          tables=t, recordings=recs)
    out["audit_summary"] = io.write_lines(reports.audit_summary(ctx).splitlines(), rdir / "audit_summary.md")
    out["research_readiness"] = io.write_lines(reports.research_readiness(ctx).splitlines(),
                                               rdir / "research_readiness.md")

    inputs = list(input_paths(cfg).values()) + [p for p in opt.values() if p.exists()]
    write_run_manifest(cfg, STAGE, inputs, list(out.values()),
                       {"started_at": started, "data_status": status, "recording_ids": ids,
                        "num_findings_rows": int(len(findings))})
    return out
