"""Clips stage: queue_internal -> review clips, DEEP timelines, handoff queue CSVs + queue lock.

* Clips are frame slices of the original WAV at the native rate (PCM_16), clip = target +/- context,
  clamped to [0, audio duration] (already done by sampling, re-checked here).
* Idempotent: identical inputs give identical bytes; a file is only (re)written when its bytes differ,
  and a clip whose sha256 + slice parameters match the previous manifest is not re-read at all.
* Files in the handoff clip folders that no current item references are removed (stale reruns).
* Handoff CSVs carry exactly the HANDOFF_QUEUE columns: no stratum / reason / control information.
"""
from __future__ import annotations

import logging
import os
from pathlib import Path

import pandas as pd

from ..common import io, paths
from ..common import schemas as S
from ..common.config import AuditConfig
from ..common.ids import natural_key
from ..common.provenance import utc_now, write_run_manifest
from ..common.timecodes import cs_to_frames
from ..sampling.queues import double_review_order
from .cut import read_frames, sha256_bytes, wav_bytes
from .naming import clip_relpath, timeline_relpath
from .timeline import render_png

log = logging.getLogger(__name__)
STAGE = "clips"
QUEUE_FILES = {q: f"{q}_queue.csv" for q in S.QUEUES}



def _out_rel(cfg, p: Path) -> str:
    """``<output_root>/handoff_reviewer/...``: portable and independent of the run name (QA C4 R1)."""
    rel = Path(p).resolve().relative_to(paths.output_root(cfg).resolve()).as_posix()
    return f"{paths.OUTPUT_ROOT_PREFIX}/{rel}"

def input_paths(cfg: AuditConfig) -> dict[str, Path]:
    return {
        "queue_internal": paths.intermediate_dir(cfg, "sampling") / "queue_internal.parquet",
        "recordings_base": paths.intermediate_dir(cfg, "audio_qc") / "recordings_base.parquet",
        "segments": paths.intermediate_dir(cfg, "annotations") / "segments.parquet",
    }


def _write_if_changed(data: bytes, path: Path) -> bool:
    if path.exists() and path.stat().st_size == len(data) and io.file_sha256(path) == sha256_bytes(data):
        return False
    io._write_bytes_atomic(data, path)  # atomic temp + replace (shared helper)
    return True


def _previous_manifest(path: Path) -> dict[str, dict]:
    if not path.exists():
        return {}
    try:
        df = io.read_table(path, S.CLIPS_MANIFEST)
    except Exception:  # noqa: BLE001 - a broken old manifest only disables the skip shortcut
        return {}
    return {r["review_id"]: r for r in df.to_dict("records")}


def handoff_frame(rows: pd.DataFrame, queue: str, task_type_of: dict[str, str], clip_of: dict[str, str],
                  timeline_of: dict[str, str | None], label: str) -> pd.DataFrame:
    out = pd.DataFrame({
        "review_id": rows["review_id"].astype(str),
        "queue": queue,
        "task_type": [task_type_of[r] for r in rows["review_id"]],
        "order_index": rows["order_index"].astype("int64"),
        "recording_id": rows["recording_id"].astype(str),
        "clip_file": [clip_of[r] for r in rows["review_id"]],
        "timeline_file": [timeline_of[r] for r in rows["review_id"]],
        "clip_start_sec": rows["clip_start_cs"] / 100,
        "clip_end_sec": rows["clip_end_cs"] / 100,
        "target_start_sec": rows["target_start_cs"] / 100,
        "target_end_sec": rows["target_end_cs"] / 100,
        "target_start_in_clip_sec": (rows["target_start_cs"] - rows["clip_start_cs"]) / 100,
        "target_end_in_clip_sec": (rows["target_end_cs"] - rows["clip_start_cs"]) / 100,
        "display_label": label,
    })
    out = out.sort_values(["order_index", "review_id"], kind="mergesort").reset_index(drop=True)
    S.validate(out, S.HANDOFF_QUEUE, strict=True)
    return out[S.HANDOFF_QUEUE.names]


def run(cfg: AuditConfig, recording_ids: list[str] | None = None) -> dict[str, Path]:
    started = utc_now()
    inp = input_paths(cfg)
    for k, p in inp.items():
        if not p.exists():
            raise FileNotFoundError(f"clips stage needs {k} ({p})")
    internal = io.read_table(inp["queue_internal"], S.QUEUE_INTERNAL)
    if recording_ids is not None:
        extra = sorted(set(internal["recording_id"]) - set(recording_ids), key=natural_key)
        if extra:
            log.warning("clips: queue_internal contains recordings outside the requested subset %s; "
                        "clips are generated for the whole sampled queue", extra)
    base = io.read_table(inp["recordings_base"], S.RECORDINGS_BASE).set_index("recording_id")
    segments = io.read_table(inp["segments"], S.SEGMENTS)
    segments = segments[segments["structurally_valid"]]
    seg_by_rec = {rid: g for rid, g in segments.groupby("recording_id", sort=False)}

    handoff = paths.handoff_dir(cfg)
    clip_dirs = {q: paths.ensure(handoff / "clips" / S.CLIP_SUBDIR[q]) for q in S.QUEUES[:3]}
    out_dir = paths.ensure(paths.intermediate_dir(cfg, STAGE))
    manifest_path = out_dir / "clips_manifest.parquet"
    prev = _previous_manifest(manifest_path)

    rows, clip_of, timeline_of, task_of = [], {}, {}, {}
    written = skipped = tl_written = 0
    for r in internal.sort_values(["queue", "order_index"], kind="mergesort").to_dict("records"):
        rid, queue, review_id = r["recording_id"], r["queue"], r["review_id"]
        b = base.loc[rid]
        sr = int(b["sample_rate"])
        dur_cs = int(b["num_frames"]) * 100 // sr
        cs0, cs1 = max(0, int(r["clip_start_cs"])), min(dur_cs, int(r["clip_end_cs"]))
        if (cs0, cs1) != (int(r["clip_start_cs"]), int(r["clip_end_cs"])):
            raise ValueError(f"{review_id}: clip [{cs0}, {cs1}] outside the audio; sampling must clamp")
        start_frame, num_frames = cs_to_frames(cs0, sr), cs_to_frames(cs1 - cs0, sr)
        ts, te = r["target_start_sec"], r["target_end_sec"]
        rel = clip_relpath(queue, review_id, rid, ts, te)
        clip_path = handoff / rel
        src = paths.audio_path(cfg, rid)
        src_sha = b["sha256"] if isinstance(b["sha256"], str) else io.file_sha256(src)
        old = prev.get(review_id)
        if (old is not None and clip_path.exists() and old["clip_path"] == paths.rel_to_repo(cfg, clip_path)
                and int(old["start_frame"]) == start_frame and int(old["num_frames"]) == num_frames
                and old["source_audio_sha256"] == src_sha and io.file_sha256(clip_path) == old["clip_sha256"]):
            clip_sha = old["clip_sha256"]
            skipped += 1
        else:
            data, file_sr = read_frames(src, start_frame, num_frames)
            if file_sr != sr:
                raise ValueError(f"{rid}: sample rate {file_sr} != recordings_base {sr}")
            wav = wav_bytes(data, sr)
            written += _write_if_changed(wav, clip_path)
            clip_sha = sha256_bytes(wav)
        tl_rel = None
        if S.QUEUE_TASK[queue] == "DEEP":
            tl_rel = timeline_relpath(queue, review_id, rid, ts, te)
            png = render_png(rid, seg_by_rec.get(rid, segments.iloc[0:0]), cs0, cs1,
                             int(r["target_start_cs"]), int(r["target_end_cs"]))
            tl_written += _write_if_changed(png, handoff / tl_rel)
        clip_of[review_id], timeline_of[review_id], task_of[review_id] = rel, tl_rel, S.QUEUE_TASK[queue]
        rows.append(dict(
            review_id=review_id, queue=queue, recording_id=rid,
            source_audio_path=paths.rel_to_repo(cfg, src), source_audio_sha256=src_sha,
            # stored relative to the run's output root so the table is identical for every run name
            clip_path=_out_rel(cfg, clip_path), clip_sha256=clip_sha,
            timeline_path=None if tl_rel is None else _out_rel(cfg, handoff / tl_rel),
            clip_start_sec=cs0 / 100, clip_end_sec=cs1 / 100, target_start_sec=ts, target_end_sec=te,
            start_frame=start_frame, num_frames=num_frames, sample_rate=sr,
        ))

    # remove stale files from earlier runs (only inside our own clip folders)
    keep = {(handoff / p).resolve() for p in list(clip_of.values()) + [t for t in timeline_of.values() if t]}
    removed = 0
    for d in clip_dirs.values():
        for f in sorted(d.iterdir()):
            if f.is_file() and f.suffix.lower() in (".wav", ".png") and f.resolve() not in keep:
                os.remove(f)
                removed += 1

    manifest = pd.DataFrame(rows, columns=S.CLIPS_MANIFEST.names)
    outputs = {"clips_manifest": io.write_table(manifest, manifest_path, S.CLIPS_MANIFEST, strict=True)}

    label = str(cfg["review"]["display_label"])
    qdir = paths.ensure(handoff / "queues")
    lock: dict[str, str] = {}
    for queue in S.QUEUES[:3]:
        sub = internal[internal["queue"] == queue]
        df = handoff_frame(sub, queue, task_of, clip_of, timeline_of, label)
        p = io.write_csv(df, qdir / QUEUE_FILES[queue])
        outputs[f"{queue}_queue"] = p
        lock[p.name] = io.file_sha256(p)
    dr = double_review_order(internal, int(cfg["sampling"]["seed"]))
    df = handoff_frame(dr, "double_review", task_of, clip_of, timeline_of, label)
    p = io.write_csv(df, qdir / QUEUE_FILES["double_review"])
    outputs["double_review_queue"] = p
    lock[p.name] = io.file_sha256(p)
    outputs["queue_lock"] = io.write_json(lock, qdir / "queue_lock.json")

    log.info("clips: %d items (%d clips written, %d unchanged/skipped, %d timelines written, %d stale removed)",
             len(rows), written, len(rows) - written, tl_written, removed)
    write_run_manifest(cfg, STAGE, [p for p in inp.values()], list(outputs.values()),
                       {"started_at": started, "num_items": len(rows), "clips_written": written,
                        "clips_skipped_by_manifest": skipped, "stale_removed": removed,
                        "handoff_dir": paths.rel_to_repo(cfg, handoff)})
    return outputs
