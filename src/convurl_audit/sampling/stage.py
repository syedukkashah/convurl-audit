"""Sampling stage: upstream tables -> queue_internal.parquet + sampling report + H2 sanity list.

Everything is written to ``intermediate_dir(cfg, "sampling")``; nothing goes to the handoff folder.
"""
from __future__ import annotations

import logging
from pathlib import Path

from ..common import io, paths
from ..common import schemas as S
from ..common.config import AuditConfig
from ..common.provenance import utc_now, write_run_manifest
from .corpus import input_paths, load_corpus
from .queues import build_queues
from .report import h2_sample, report_frame, report_markdown

log = logging.getLogger(__name__)
STAGE = "sampling"


def run(cfg: AuditConfig, recording_ids: list[str] | None = None) -> dict[str, Path]:
    started = utc_now()
    scfg = cfg["sampling"]
    corpus = load_corpus(cfg, None if recording_ids is None else list(recording_ids))
    if not corpus.recs:
        raise ValueError("sampling: no recordings with readable audio in the requested subset")
    internal, rep = build_queues(corpus, scfg, cfg.get("turns") or {})

    handoff = paths.handoff_dir(cfg).resolve()
    out_dir = paths.ensure(paths.intermediate_dir(cfg, STAGE))
    if handoff == out_dir.resolve() or handoff in out_dir.resolve().parents:
        raise RuntimeError("sampling output dir lies inside the handoff folder; refusing to write strata there")

    outputs = {
        "queue_internal": io.write_table(internal, out_dir / "queue_internal.parquet", S.QUEUE_INTERNAL, strict=True),
        "sampling_report_csv": io.write_csv(report_frame(rep), out_dir / "sampling_report.csv"),
        "sampling_report_md": io.write_lines(
            report_markdown(rep, internal, int(scfg["seed"]), corpus.ids), out_dir / "sampling_report.md"),
        "h2_sanity_sample": io.write_csv(h2_sample(internal, corpus), out_dir / "h2_sanity_sample.csv"),
    }
    counts = {q: int((internal["queue"] == q).sum()) for q in S.QUEUES[:3]}
    counts["double_review"] = int(internal["in_double_review"].sum())
    log.info("sampling: items %s", counts)
    inp = input_paths(cfg)
    write_run_manifest(cfg, STAGE, [p for p in inp.values() if p.exists()], list(outputs.values()),
                       {"started_at": started, "recording_ids": corpus.ids, "item_counts": counts,
                        "seed": int(scfg["seed"]), "notes": rep.notes})
    return outputs
