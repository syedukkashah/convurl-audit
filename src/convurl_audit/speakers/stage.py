"""Speakers stage: read A2 segments + A4 FULL-scope overlap tables, write turns / speaker occurrences."""
from __future__ import annotations

from pathlib import Path
from typing import Iterable

from ..common import io, paths
from ..common import schemas as S
from ..common.config import AuditConfig
from ..common.provenance import utc_now, write_run_manifest
from . import compute as C

STAGE = "speakers"
OUTPUT_SCHEMAS = {"turns": S.TURNS, "speaker_occurrences": S.SPEAKER_OCCURRENCES}


def input_paths(cfg: AuditConfig) -> dict[str, Path]:
    ov = paths.intermediate_dir(cfg, "overlap")
    return {
        "segments": paths.intermediate_dir(cfg, "annotations") / "segments.parquet",
        "activity_atoms": ov / "activity_atoms.parquet",
        "overlap_events": ov / "overlap_events.parquet",
        "pairwise_overlap": ov / "pairwise_overlap.parquet",
    }


def run(cfg: AuditConfig, recording_ids: Iterable[str] | None = None) -> dict[str, Path]:
    started = utc_now()
    inp = input_paths(cfg)
    missing = [str(p) for p in inp.values() if not p.exists()]
    if missing:
        raise FileNotFoundError(f"speakers stage needs upstream outputs: {missing}")
    seg = io.read_table(inp["segments"], S.SEGMENTS)
    atoms = io.read_table(inp["activity_atoms"], S.ACTIVITY_ATOMS)
    events = io.read_table(inp["overlap_events"], S.OVERLAP_EVENTS)
    pw = io.read_table(inp["pairwise_overlap"], S.PAIRWISE_OVERLAP)
    atoms, events, pw = (t[t["scope"] == "FULL"] for t in (atoms, events, pw))

    ids = sorted(set(seg["recording_id"].astype(str)) if recording_ids is None else set(recording_ids))
    keep = set(ids)
    seg, atoms, events, pw = (t[t["recording_id"].astype(str).isin(keep)] for t in (seg, atoms, events, pw))

    tcfg = cfg["turns"]
    turns = C.build_turns(seg, tcfg["merge_gap_sec"])
    occ = C.speaker_occurrences(seg, atoms, events, pw, turns)
    sens = C.turn_sensitivity(seg, tcfg["sensitivity_gaps_sec"], tcfg["short_turn_sec"], tcfg["long_turn_sec"], ids)
    split_of = {str(r): str(s) for r, s in zip(seg["recording_id"], seg["split"])}
    summary = C.speaker_summary(occ, split_of, float(tcfg["merge_gap_sec"]))
    stats = C.corpus_stats(occ, ids)

    out_dir = paths.ensure(paths.intermediate_dir(cfg, STAGE))
    outputs = {name: io.write_table(df, out_dir / f"{name}.parquet", OUTPUT_SCHEMAS[name])
               for name, df in (("turns", turns), ("speaker_occurrences", occ))}
    outputs["turn_sensitivity"] = io.write_csv(sens, out_dir / "turn_sensitivity.csv")
    outputs["speaker_summary"] = io.write_csv(summary, out_dir / "speaker_summary.csv")
    outputs["speaker_corpus_stats"] = io.write_csv(stats, out_dir / "speaker_corpus_stats.csv")

    corpus_sens = sens[sens["recording_id"] == C.CORPUS]
    extra = {
        "started_at": started, "num_recordings": len(ids), "recording_ids": ids,
        "merge_gap_sec": float(tcfg["merge_gap_sec"]),
        "totals_cs": {k: int(occ[f"{k}_speech_cs"].sum()) for k in ("total", "clean", "overlap")},
        "num_speaker_occurrences": int(len(occ)), "num_turns": int(len(turns)),
        "turns_by_gap": {str(g): int(n) for g, n in zip(corpus_sens["merge_gap_sec"], corpus_sens["num_turns"])},
    }
    write_run_manifest(cfg, STAGE, list(inp.values()), list(outputs.values()), extra)
    return outputs
