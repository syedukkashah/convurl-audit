"""Load upstream stage outputs into per-recording structures the sampler needs (exact cs times)."""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from ..common import io, paths
from ..common import schemas as S
from ..common.config import AuditConfig
from ..common.ids import natural_key, sanitize_id
from .intervals import Coverage, merge

log = logging.getLogger(__name__)


def input_paths(cfg: AuditConfig) -> dict[str, Path]:
    ann = paths.intermediate_dir(cfg, "annotations")
    ov = paths.intermediate_dir(cfg, "overlap")
    sp = paths.intermediate_dir(cfg, "speakers")
    return {
        "recordings_base": paths.intermediate_dir(cfg, "audio_qc") / "recordings_base.parquet",
        "segments": ann / "segments.parquet",
        "annotation_flags": ann / "annotation_flags.parquet",
        "activity_atoms": ov / "activity_atoms.parquet",
        "overlap_events": ov / "overlap_events.parquet",
        "turns": sp / "turns.parquet",
    }


@dataclass
class Rec:
    recording_id: str
    safe_id: str
    domain: str
    duration_cs: int            # floor(num_frames * 100 / sr): the clamp bound for every time
    sample_rate: int
    audio_path: str             # repo-relative
    audio_sha256: str | None
    union: list[tuple[int, int]] = field(default_factory=list)  # speech union (FULL scope)
    overlap_union: list[tuple[int, int]] = field(default_factory=list)  # >= 2 active
    atoms: pd.DataFrame | None = None
    tertile: int = 0            # 0/1/2 by overlap ratio within the run

    @property
    def coverage(self) -> Coverage:
        if not hasattr(self, "_cov"):
            self._cov = Coverage(self.union)
        return self._cov

    @property
    def annotated(self) -> tuple[int, int] | None:
        return (self.union[0][0], self.union[-1][1]) if self.union else None

    @property
    def speech_cs(self) -> int:
        return sum(e - s for s, e in self.union)

    @property
    def overlap_ratio(self) -> float:
        sp = self.speech_cs
        return sum(e - s for s, e in self.overlap_union) / sp if sp else 0.0

    @property
    def cell(self) -> str:
        return f"{self.domain}|T{self.tertile + 1}"


@dataclass
class Corpus:
    recs: dict[str, Rec]
    segments: pd.DataFrame     # structurally valid only
    events: pd.DataFrame       # FULL scope
    turns: pd.DataFrame
    flags: pd.DataFrame
    notes: list[str] = field(default_factory=list)

    @property
    def ids(self) -> list[str]:
        return sorted(self.recs, key=natural_key)


def _restrict(df: pd.DataFrame, ids: set[str]) -> pd.DataFrame:
    return df[df["recording_id"].astype(str).isin(ids)].reset_index(drop=True)


def load_corpus(cfg: AuditConfig, recording_ids: list[str] | None) -> Corpus:
    inp = input_paths(cfg)
    missing = [k for k, p in inp.items() if not p.exists()]
    if missing:
        raise FileNotFoundError(
            "sampling needs upstream outputs that are missing: "
            + ", ".join(f"{k} ({inp[k]})" for k in missing)
        )
    base = io.read_table(inp["recordings_base"], S.RECORDINGS_BASE)
    segments = io.read_table(inp["segments"], S.SEGMENTS)
    flags = io.read_table(inp["annotation_flags"], S.ANNOTATION_FLAGS)
    atoms = io.read_table(inp["activity_atoms"], S.ACTIVITY_ATOMS)
    events = io.read_table(inp["overlap_events"], S.OVERLAP_EVENTS)
    turns = io.read_table(inp["turns"], S.TURNS)

    notes: list[str] = []
    wanted = set(base["recording_id"].astype(str)) if recording_ids is None else set(recording_ids)
    recs: dict[str, Rec] = {}
    for row in base.itertuples(index=False):
        rid = str(row.recording_id)
        if rid not in wanted:
            continue
        if pd.isna(row.num_frames) or pd.isna(row.sample_rate) or row.audio_path is None:
            notes.append(f"{rid}: no readable audio in recordings_base; excluded from sampling")
            continue
        sr = int(row.sample_rate)
        recs[rid] = Rec(
            recording_id=rid, safe_id=sanitize_id(rid), domain=str(row.domain),
            duration_cs=int(row.num_frames) * 100 // sr, sample_rate=sr,
            audio_path=str(row.audio_path), audio_sha256=row.sha256,
        )
    for rid in sorted(wanted - set(recs), key=natural_key):
        if rid not in set(base["recording_id"].astype(str)):
            notes.append(f"{rid}: requested but absent from recordings_base; excluded")
    ids = set(recs)

    segments = _restrict(segments[segments["structurally_valid"]], ids)
    atoms = _restrict(atoms[atoms["scope"] == "FULL"], ids)
    events = _restrict(events[events["scope"] == "FULL"], ids)
    turns = _restrict(turns, ids)
    flags = flags[flags["recording_id"].notna()]
    flags = _restrict(flags, ids)

    for rid, grp in atoms.groupby("recording_id", sort=False):
        rec = recs[str(rid)]
        grp = grp.sort_values("start_cs", kind="mergesort").reset_index(drop=True)
        rec.atoms = grp
        rec.union = merge(zip(grp["start_cs"], grp["end_cs"]))
        ov = grp[grp["active_speaker_count"] >= 2]
        rec.overlap_union = merge(zip(ov["start_cs"], ov["end_cs"]))
    for rec in recs.values():
        if rec.atoms is None:
            rec.atoms = atoms.iloc[0:0]
            notes.append(f"{rec.recording_id}: no structurally valid speech annotated")

    # overlap-ratio tertiles within this run (rank based so ties/odd counts are deterministic)
    order = sorted(recs.values(), key=lambda r: (r.overlap_ratio, natural_key(r.recording_id)))
    n = len(order)
    for i, rec in enumerate(order):
        rec.tertile = min(2, (3 * i) // n) if n else 0

    return Corpus(recs=recs, segments=segments, events=events, turns=turns, flags=flags, notes=notes)
