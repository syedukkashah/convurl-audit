"""A1 inventory stage: corpus discovery, WAV header facts, sha256, wav.zip CRC32 cross-check.

Writes to ``intermediate_dir(cfg, "inventory")``:
  * recordings_base.parquet  (RECORDINGS_BASE; QC fields are placeholders, completed by audio_qc)
  * inventory_flags.parquet  (AUDIO_QC_FLAGS schema, source "inventory")
  * inventory_report.csv     (human-readable per-recording summary)
  * inventory_notes.json     (corpus-level notes, incl. provenance gaps)
  * sha256_cache.json        (speed-only cache; outputs are identical without it)
Original files are only ever opened for reading.
"""
from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

from convurl_audit.common import io, paths, provenance, schemas
from convurl_audit.common.config import AuditConfig
from convurl_audit.common.ids import assert_injective, domain_of, natural_key, sanitize_id
from convurl_audit.inventory.audio_files import HashCache, hash_file, read_header, zip_members
from convurl_audit.inventory.discovery import SOURCES, discover, resolve_split
from convurl_audit.inventory.flags import flags_frame, make_flag

log = logging.getLogger(__name__)
STAGE = "inventory"
SOURCE = "inventory"


def _hms(sec) -> str | None:
    if sec is None or pd.isna(sec):
        return None
    s = int(round(sec))
    return f"{s // 3600:d}:{s % 3600 // 60:02d}:{s % 60:02d}"


def corpus_notes(cfg: AuditConfig, disc) -> list[str]:
    """Provenance observations that have no flag type."""
    notes = []
    root = paths.data_root(cfg)
    zip_beside = root.parent / "CONVURL.zip"
    if not zip_beside.exists():
        notes.append(
            f"PROVENANCE_GAP: top-level release archive '{paths.rel_to_repo(cfg, zip_beside)}' is absent; "
            "the extracted files cannot be verified against the original download."
        )
    for name in ("README", "README.md", "README.txt", "LICENSE", "LICENSE.txt", "LICENCE"):
        if (root / name).exists():
            break
    else:
        notes.append("MISSING_METADATA: no README or licence file ships with the release.")
    notes.append("MISSING_METADATA: no transcripts ship with the release; transcript_path is always null.")
    if disc.missing_split_files:
        notes.append(f"MISSING_SPLIT_FILES: {disc.missing_split_files}")
    if not paths.wav_zip(cfg).is_file():
        notes.append("NO_WAV_ZIP: wav.zip absent; zip_crc32_match is null.")
    return notes


def build(cfg: AuditConfig, recording_ids: list[str] | None = None,
          cache: HashCache | None = None) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, list[str]]:
    """Pure-ish core: returns (recordings_base, flags, report, notes). No files written except the cache."""
    disc = discover(cfg)
    all_ids = disc.all_ids()
    assert_injective(all_ids)  # safe_id collisions would collide segment/event IDs and clip names (H1)
    if recording_ids is None:
        ids = all_ids
    else:
        ids = sorted(dict.fromkeys(recording_ids), key=natural_key)
    zmembers = zip_members(paths.wav_zip(cfg))
    member_tpl = cfg.get("wav_zip_member", "wav/{recording_id}.wav")
    flags: list[dict] = []

    # corpus-level: empty metadata dirs
    # corpus-level facts do not depend on the subset
    for mdir in paths.metadata_dirs(cfg):
        if mdir.is_dir() and not any(mdir.iterdir()):
            flags.append(make_flag(None, "EMPTY_METADATA_DIR", SOURCE,
                                   {"path": paths.rel_to_repo(cfg, mdir)}))

    rows, report = [], []
    for rid in ids:
        missing = disc.missing_sources(rid)
        known = len(missing) < len(SOURCES)
        if not known:
            log.warning("recording %s requested but not found in any source", rid)
        if missing and known:
            flags.append(make_flag(rid, "ID_SET_MISMATCH", SOURCE,
                                   {"missing_from": missing,
                                    "present_in": [s for s in SOURCES if s not in missing]}))
        lst_splits = disc.splits_of(rid, "lst")
        all_splits = sorted({sp for src in ("lst", "uem", "rttm") for sp in disc.splits_of(rid, src)},
                            key=list(cfg["splits"]).index)
        if len(all_splits) > 1:
            flags.append(make_flag(rid, "MULTI_SPLIT_RECORDING", SOURCE,
                                   {"splits": all_splits,
                                    "by_source": {s: disc.splits_of(rid, s) for s in ("lst", "uem", "rttm")}}))
        split = resolve_split(disc, rid, cfg["splits"])
        rttm_sp = disc.splits_of(rid, "rttm")
        uem_sp = disc.splits_of(rid, "uem")

        row = {c: None for c in schemas.RECORDINGS_BASE.names}
        row.update(
            recording_id=rid, safe_id=sanitize_id(rid),
            domain=domain_of(rid) if domain_of(rid) in schemas.DOMAINS else "unknown", split=split,
            rttm_path=paths.rel_to_repo(cfg, disc.split_files["rttm"][rttm_sp[0]]) if rttm_sp else None,
            uem_path=paths.rel_to_repo(cfg, disc.split_files["uem"][uem_sp[0]]) if uem_sp else None,
            transcript_path=None, audio_qc_status="NOT_RUN", audio_qc_flags=[],
        )
        rep_notes = []
        wav = disc.wav_files.get(rid)
        if wav is None:
            flags.append(make_flag(rid, "MISSING_AUDIO", SOURCE,
                                   {"expected": paths.rel_to_repo(cfg, paths.audio_path(cfg, rid))}))
        else:
            rel = paths.rel_to_repo(cfg, wav)
            row["audio_path"] = rel
            row["file_size"] = wav.stat().st_size
            try:
                hdr = read_header(wav)
            except Exception as e:  # unreadable header -> H1 candidate
                hdr = None
                flags.append(make_flag(rid, "HEADER_FRAME_MISMATCH", SOURCE,
                                       {"error": f"{type(e).__name__}: {e}"}))
                rep_notes.append("unreadable header")
            if hdr:
                for k in ("num_frames", "sample_rate", "channels", "sample_width_bytes", "codec",
                          "duration_sec", "header_frames_match"):
                    row[k] = hdr[k]
                if not hdr["header_frames_match"] or hdr["sf_samplerate"] != hdr["sample_rate"] \
                        or hdr["sf_channels"] != hdr["channels"]:
                    flags.append(make_flag(rid, "HEADER_FRAME_MISMATCH", SOURCE, {
                        "wave_frames": hdr["num_frames"], "soundfile_frames": hdr["sf_frames"],
                        "wave_rate": hdr["sample_rate"], "soundfile_rate": hdr["sf_samplerate"],
                        "wave_channels": hdr["channels"], "soundfile_channels": hdr["sf_channels"]}))
            sha, crc = cache.get(wav, rel) if cache else hash_file(wav)
            row["sha256"] = sha
            if zmembers is not None:
                member = member_tpl.format(recording_id=rid)
                zm = zmembers.get(member)
                if zm is None:
                    row["zip_crc32_match"] = False
                    flags.append(make_flag(rid, "ZIP_CRC_MISMATCH", SOURCE,
                                           {"member": member, "reason": "member missing from wav.zip"}))
                else:
                    ok = zm[0] == crc and zm[1] == row["file_size"]
                    row["zip_crc32_match"] = ok
                    if not ok:
                        flags.append(make_flag(rid, "ZIP_CRC_MISMATCH", SOURCE, {
                            "member": member, "zip_crc32": f"{zm[0]:08x}", "file_crc32": f"{crc:08x}",
                            "zip_size": zm[1], "file_size": row["file_size"]}))
        rows.append(row)
        report.append({
            "recording_id": rid, "split": split, "domain": row["domain"],
            **{f"in_{s}": s not in missing for s in SOURCES},
            "lst_splits": ";".join(lst_splits),
            "duration_sec": row["duration_sec"], "duration_hms": _hms(row["duration_sec"]),
            "sample_rate": row["sample_rate"], "channels": row["channels"],
            "sample_width_bytes": row["sample_width_bytes"], "file_size": row["file_size"],
            "sha256": row["sha256"], "zip_crc32_match": row["zip_crc32_match"],
            "header_frames_match": row["header_frames_match"],
            "notes": "; ".join(rep_notes),
        })

    rec = to_recordings_frame(rows)
    fl = flags_frame(flags)
    rep = pd.DataFrame(report)
    if len(rep):
        per = fl.dropna(subset=["recording_id"]).groupby("recording_id")["flag_type"].agg(
            lambda s: ";".join(sorted(set(s))))
        rep["inventory_flags"] = rep["recording_id"].map(per).fillna("")
    return rec, fl, rep, corpus_notes(cfg, disc)


_INT_COLS = ("num_frames", "sample_rate", "channels", "sample_width_bytes", "file_size")
_FLOAT_COLS = ("duration_sec", "peak_dbfs", "rms_dbfs", "clip_fraction", "dc_offset",
               "longest_digital_silence_sec")
_BOOL_COLS = ("zip_crc32_match", "header_frames_match")


def to_recordings_frame(rows: list[dict]) -> pd.DataFrame:
    if not rows:
        return schemas.empty_frame(schemas.RECORDINGS_BASE)
    df = pd.DataFrame(rows, columns=schemas.RECORDINGS_BASE.names)
    for c in _INT_COLS:
        df[c] = df[c].astype("Int64")
    for c in _FLOAT_COLS:
        df[c] = df[c].astype("float64")
    for c in _BOOL_COLS:
        df[c] = df[c].astype("boolean")
    for c in ("recording_id", "safe_id", "domain", "split", "audio_path", "codec", "sha256",
              "rttm_path", "uem_path", "transcript_path", "audio_qc_status"):
        df[c] = df[c].astype(object).where(df[c].notna(), None)
    df["audio_qc_flags"] = df["audio_qc_flags"].map(lambda v: list(v) if v is not None else [])
    return df.reset_index(drop=True)


def run(cfg: AuditConfig, recording_ids: list[str] | None = None) -> dict[str, Path]:
    started = provenance.utc_now()
    out_dir = paths.ensure(paths.intermediate_dir(cfg, STAGE))
    cache = HashCache(out_dir / "sha256_cache.json")
    rec, fl, rep, notes = build(cfg, recording_ids, cache)
    cache.save()
    outputs = {
        "recordings_base": out_dir / "recordings_base.parquet",
        "inventory_flags": out_dir / "inventory_flags.parquet",
        "inventory_report": out_dir / "inventory_report.csv",
        "inventory_notes": out_dir / "inventory_notes.json",
    }
    io.write_table(rec, outputs["recordings_base"], schemas.RECORDINGS_BASE)
    io.write_table(fl, outputs["inventory_flags"], schemas.AUDIO_QC_FLAGS)
    io.write_csv(rep, outputs["inventory_report"])
    io.write_json({"notes": notes, "recording_count": int(len(rec)),
                   "subset": None if recording_ids is None else list(recording_ids)},
                  outputs["inventory_notes"])
    disc_inputs = [paths.split_file(cfg, k, s) for k in ("lst", "uem", "rttm") for s in cfg["splits"]]
    inputs = [p for p in disc_inputs if p.is_file()]
    provenance.write_run_manifest(
        cfg, STAGE, inputs=inputs, outputs=list(outputs.values()),
        extra={"started_at": started, "recording_ids": rec["recording_id"].tolist(),
               "wav_sha256": dict(zip(rec["recording_id"].tolist(), rec["sha256"].tolist())),
               "hash_cache": {"hits": cache.hits, "misses": cache.misses},
               "notes": notes},
        hash_inputs=True,
    )
    log.info("inventory: %d recordings, %d flags (cache hits=%d misses=%d)",
             len(rec), len(fl), cache.hits, cache.misses)
    return outputs
