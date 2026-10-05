"""Deterministic generator for the synthetic CONVURL-shaped fixture corpus and sample tables.

    python tests/fixtures/make_fixtures.py

Writes (all committed, byte-deterministic on the same library versions):
  tests/fixtures/fixture data/CONVURL/convurl.{train,dev,test}.{lst,rttm,uem}
  tests/fixtures/fixture data/CONVURL/wav/wav/synth(N).wav
  tests/fixtures/fixture data/CONVURL/wav.zip
  tests/fixtures/sample_tables/<table>.parquet       (1-3 schema-valid rows per schemas.TABLES entry)

Hand-computed expectations live in tests/fixtures/expected/*.json (NOT generated here).
See tests/fixtures/README.md for the case catalogue.
"""
from __future__ import annotations

import io as _stdio
import json
import wave
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from convurl_audit.common import io, schemas as S

HERE = Path(__file__).resolve().parent
DATA = HERE / "fixture data" / "CONVURL"
SAMPLE_TABLES = HERE / "sample_tables"

SR = 8000
DUR_CS = 1000  # 10.00 s
SEED = 20261005
TONE_HZ = {"speaker_1": 300.0, "speaker_2": 500.0, "speaker_3": 700.0}
TONE_AMP = 6000.0
NOISE_AMP = 20
ZIP_DATE = (2020, 1, 1, 0, 0, 0)

# (start_str, dur_str, speaker, valid) -- strings are written verbatim into the RTTM.
SYNTH1 = [
    ("0.50", "1.50", "speaker_1", True),
    ("2.00", "1.00", "speaker_1", True),
    ("2.00", "1.00", "speaker_2", True),
    ("3.00", "1.50", "speaker_2", True),
    ("4.50", "0.50", "speaker_1", True),
    ("4.50", "0.50", "speaker_2", True),
    ("4.50", "0.50", "speaker_3", True),
    ("5.00", "2.00", "speaker_3", True),
    ("7.00", "0.10", "speaker_3", True),
    ("8.00", "1.50", "speaker_1", True),
]
SYNTH2 = [
    ("0.00", "1.00", "speaker_1", True),
    ("0.50", "1.00", "speaker_2", True),    # partial overlap
    ("2.00", "2.00", "speaker_1", True),
    ("2.50", "0.50", "speaker_2", True),    # contained in row 3
    ("3.50", "1.00", "speaker_1", True),    # same-speaker self-overlap with row 3
    ("5.00", "1.00", "speaker_2", True),
    ("5.00", "1.00", "speaker_2", False),   # exact duplicate of row 6
    ("6.50", "0.00", "speaker_3", False),   # zero duration
    ("-0.50", "1.00", "speaker_3", False),  # negative start
    ("9.50", "1.30", "speaker_3", False),   # ends 10.80 > 10.00 + 0.5 tol
    ("8.50", "0.90", "speaker_1", True),    # beyond UEM 8.90, inside audio
    ("7.000", "0.505", "speaker_2", False),  # >2 decimals
]

RECORDINGS = {
    "synth(1)": {"split": "train", "uem": ("0.00", "10.00"), "rows": SYNTH1},
    "synth(2)": {"split": "dev", "uem": ("0.00", "8.90"), "rows": SYNTH2},
    "synth(3)": {"split": "test", "uem": None, "rows": None},  # empty RTTM + empty UEM
}


# --------------------------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------------------------


def cs(text: str) -> int:
    neg = text.startswith("-")
    whole, _, frac = text.lstrip("-").partition(".")
    v = int(whole) * 100 + int((frac + "00")[:2])
    return -v if neg else v


def frames(c: int) -> int:
    return c * (SR // 100)


def write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


def crlf_no_trailing(lines: list[str]) -> bytes:
    return "\r\n".join(lines).encode("ascii")


def rttm_line(rec: str, start: str, dur: str, spk: str) -> str:
    return f"SPEAKER {rec} 1 {start} {dur} <NA> <NA> {spk} <NA> <NA>"


# --------------------------------------------------------------------------------------------
# audio
# --------------------------------------------------------------------------------------------


def synth_audio(rec: str, rng: np.random.Generator) -> np.ndarray:
    n = frames(DUR_CS)
    t = np.arange(n, dtype=np.float64) / SR
    noise = rng.integers(-NOISE_AMP, NOISE_AMP + 1, size=n).astype(np.float64)
    sig = noise.copy()

    spec = RECORDINGS[rec]
    if spec["rows"] is not None:
        intervals = [(cs(s), cs(s) + cs(d), spk) for s, d, spk, ok in spec["rows"] if ok]
    else:
        intervals = [(200, 400, "speaker_1")]  # synth(3): one tone 2-4 s, no annotation
    active = {spk: np.zeros(n, dtype=bool) for spk in TONE_HZ}
    for a, b, spk in intervals:
        active[spk][frames(max(a, 0)):frames(min(b, DUR_CS))] = True
    for spk, mask in active.items():
        sig += np.where(mask, TONE_AMP * np.sin(2 * np.pi * TONE_HZ[spk] * t), 0.0)

    pcm = np.clip(np.rint(sig), -32767, 32767).astype(np.int16)
    if rec == "synth(1)":  # full-scale clipping 9.60-9.90 s: 250 Hz square at +/-32767
        a, b = frames(960), frames(990)
        k = np.arange(b - a)
        pcm[a:b] = np.where((k // 16) % 2 == 0, 32767, -32767).astype(np.int16)
    if rec == "synth(2)":  # exact digital silence 6.40-7.60 s (1.2 s)
        pcm[frames(640):frames(760)] = 0
    return pcm


def wav_bytes(pcm: np.ndarray) -> bytes:
    buf = _stdio.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(pcm.astype("<i2").tobytes())
    return buf.getvalue()


# --------------------------------------------------------------------------------------------
# corpus
# --------------------------------------------------------------------------------------------


def make_corpus() -> list[Path]:
    rng = np.random.default_rng(SEED)
    written: list[Path] = []
    wavs: dict[str, bytes] = {}
    for rec in RECORDINGS:  # fixed order -> fixed RNG stream
        wavs[rec] = wav_bytes(synth_audio(rec, rng))
        p = DATA / "wav" / "wav" / f"{rec}.wav"
        write_bytes(p, wavs[rec])
        written.append(p)

    for split in S.SPLITS:
        recs = [r for r, s in RECORDINGS.items() if s["split"] == split]
        # .lst -- train uses mixed CRLF/LF (blank separator lines), others plain CRLF
        if split == "train":
            lst = b"\r\n".join(r.encode() for r in recs)
            lst = b"\n\r\n" + lst  # LF line, CRLF line, then the ID without trailing newline
        else:
            lst = crlf_no_trailing(recs)
        rttm, uem = [], []
        for r in recs:
            spec = RECORDINGS[r]
            if spec["rows"]:
                rttm += [rttm_line(r, s, d, spk) for s, d, spk, _ in spec["rows"]]
            if spec["uem"]:
                uem.append(f"{r} 1 {spec['uem'][0]} {spec['uem'][1]}")
        for kind, data in (("lst", lst), ("rttm", crlf_no_trailing(rttm)), ("uem", crlf_no_trailing(uem))):
            p = DATA / f"convurl.{split}.{kind}"
            write_bytes(p, data)
            written.append(p)

    buf = _stdio.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        for rec in RECORDINGS:
            zi = zipfile.ZipInfo(f"wav/{rec}.wav", date_time=ZIP_DATE)
            zi.compress_type = zipfile.ZIP_DEFLATED
            zi.create_system = 0
            zi.external_attr = 0o644 << 16
            z.writestr(zi, wavs[rec], compress_type=zipfile.ZIP_DEFLATED, compresslevel=6)
    p = DATA / "wav.zip"
    write_bytes(p, buf.getvalue())
    written.append(p)
    return written


# --------------------------------------------------------------------------------------------
# sample tables (schema-valid rows modelled on synth(1); for downstream agents to code against)
# --------------------------------------------------------------------------------------------


def _t(prefix: str, a: int, b: int) -> dict:
    return {f"{prefix}start_cs": a, f"{prefix}start_sec": a / 100, f"{prefix}end_cs": b,
            f"{prefix}end_sec": b / 100, f"{prefix}duration_cs": b - a, f"{prefix}duration_sec": (b - a) / 100}


def _details(**kw) -> str:
    return json.dumps(kw, sort_keys=True, separators=(",", ":"))


def sample_frames() -> dict[str, pd.DataFrame]:
    base = {
        "recording_id": "synth(1)", "safe_id": "synth-1", "domain": "unknown", "split": "train",
        "audio_path": "tests/fixtures/fixture data/CONVURL/wav/wav/synth(1).wav",
        "duration_sec": 10.0, "num_frames": 80000, "sample_rate": 8000, "channels": 1,
        "sample_width_bytes": 2, "codec": "pcm_s16le", "file_size": 160044, "sha256": "0" * 64,
        "zip_crc32_match": True, "header_frames_match": True,
        "rttm_path": "tests/fixtures/fixture data/CONVURL/convurl.train.rttm",
        "uem_path": "tests/fixtures/fixture data/CONVURL/convurl.train.uem", "transcript_path": None,
        "audio_qc_status": "WARN", "audio_qc_flags": ["CLIPPING", "TELEPHONE_BANDWIDTH_8K"],
        "peak_dbfs": 0.0, "rms_dbfs": -20.0, "clip_fraction": 0.03, "dc_offset": 0.0,
        "longest_digital_silence_sec": 0.0,
    }
    rec3 = dict(base, recording_id="synth(3)", safe_id="synth-3", split="test",
                audio_path="tests/fixtures/fixture data/CONVURL/wav/wav/synth(3).wav",
                rttm_path=None, uem_path=None, audio_qc_status="PASS",
                audio_qc_flags=["TELEPHONE_BANDWIDTH_8K"], clip_fraction=0.0)
    recordings_base = pd.DataFrame([base, rec3])
    recordings = recordings_base.assign(
        speech_duration_sec=[8.1, None], speaker_count=pd.array([3, None], dtype="Int64"),
        overlap_duration_sec=[1.5, None], overlap_ratio=[1.5 / 8.1, None],
        manual_quality_category=["CLEAN", None],
    )

    seg_common = {"recording_id": "synth(1)", "split": "train", "inside_uem": True,
                  "source_annotation": "tests/fixtures/fixture data/CONVURL/convurl.train.rttm",
                  "structurally_valid": True}
    segments = pd.DataFrame([
        {"segment_id": "synth-1__00001", "speaker_local_id": "speaker_1", **_t("", 50, 200), "rttm_line": 1,
         "exact_dup_group_id": None, "exact_dup_group_size": 1, **seg_common},
        {"segment_id": "synth-1__00002", "speaker_local_id": "speaker_1", **_t("", 200, 300), "rttm_line": 2,
         "exact_dup_group_id": "synth-1__g00001", "exact_dup_group_size": 2, **seg_common},
        {"segment_id": "synth-1__00003", "speaker_local_id": "speaker_2", **_t("", 200, 300), "rttm_line": 3,
         "exact_dup_group_id": "synth-1__g00001", "exact_dup_group_size": 2, **seg_common},
    ])

    flag_cols = dict(segment_id=None, speaker_id=None)
    annotation_flags = pd.DataFrame([
        {"flag_id": "synth-1__SHORT_SEGMENT__0001", "recording_id": "synth(1)", "start_sec": 7.0, "end_sec": 7.1,
         "speaker_id": "speaker_3", "flag_type": "SHORT_SEGMENT", "severity": "LOW", "source": "annotations",
         "details": _details(duration_sec=0.1, threshold_sec=0.25), "segment_id": "synth-1__00009"},
        {"flag_id": "synth-1__LONG_INTERNAL_GAP__0001", "recording_id": "synth(1)", "start_sec": 7.1,
         "end_sec": 8.0, "flag_type": "LONG_INTERNAL_GAP", "severity": "LOW", "source": "annotations",
         "details": _details(gap_sec=0.9), **flag_cols},
        {"flag_id": "synth-3__MISSING_RTTM__0001", "recording_id": "synth(3)", "start_sec": None, "end_sec": None,
         "flag_type": "MISSING_RTTM", "severity": "HIGH", "source": "annotations", "details": _details(),
         **flag_cols},
    ])
    audio_qc_flags = pd.DataFrame([
        {"flag_id": "synth-1__CLIPPING__0001", "recording_id": "synth(1)", "start_sec": 9.6, "end_sec": 9.9,
         "flag_type": "CLIPPING", "severity": "MEDIUM", "source": "audio_qc",
         "details": _details(clip_fraction=0.03), **flag_cols},
        {"flag_id": "synth-1__TELEPHONE_BANDWIDTH_8K__0001", "recording_id": "synth(1)", "start_sec": None,
         "end_sec": None, "flag_type": "TELEPHONE_BANDWIDTH_8K", "severity": "INFO", "source": "audio_qc",
         "details": _details(sample_rate=8000), **flag_cols},
    ])

    ann_summary = pd.DataFrame([{
        "recording_id": "synth(1)", "split": "train", "num_segments": 10, "num_valid_segments": 10,
        "speaker_count": 3, "uem_start_sec": 0.0, "uem_end_sec": 10.0, "annotated_start_sec": 0.5,
        "annotated_end_sec": 9.5, "tail_unannotated_sec": 0.5, "largest_internal_gap_sec": 0.9,
        "rttm_beyond_uem_sec": 0.0, "num_flags": 3,
    }])

    atoms = pd.DataFrame([
        {"recording_id": "synth(1)", "scope": "FULL", "atom_index": 0, **_t("", 50, 200),
         "active_speaker_count": 1, "speaker_ids": ["speaker_1"], "event_id": None},
        {"recording_id": "synth(1)", "scope": "FULL", "atom_index": 1, **_t("", 200, 300),
         "active_speaker_count": 2, "speaker_ids": ["speaker_1", "speaker_2"], "event_id": "synth-1__FULL__ov00001"},
        {"recording_id": "synth(1)", "scope": "FULL", "atom_index": 3, **_t("", 450, 500),
         "active_speaker_count": 3, "speaker_ids": ["speaker_1", "speaker_2", "speaker_3"],
         "event_id": "synth-1__FULL__ov00002"},
    ])
    events = pd.DataFrame([
        {"event_id": "synth-1__FULL__ov00001", "recording_id": "synth(1)", "scope": "FULL", **_t("", 200, 300),
         "active_speaker_count": 2, "min_active_speaker_count": 2, "num_atoms": 1,
         "speaker_ids": ["speaker_1", "speaker_2"], "duration_bin": "1.00-2.00"},
        {"event_id": "synth-1__FULL__ov00002", "recording_id": "synth(1)", "scope": "FULL", **_t("", 450, 500),
         "active_speaker_count": 3, "min_active_speaker_count": 3, "num_atoms": 1,
         "speaker_ids": ["speaker_1", "speaker_2", "speaker_3"], "duration_bin": "0.50-1.00"},
    ])
    pairwise = pd.DataFrame([
        {"recording_id": "synth(1)", "scope": "FULL", "speaker_a": "speaker_1", "speaker_b": "speaker_2",
         "overlap_cs": 150, "overlap_sec": 1.5, "num_events": 2},
        {"recording_id": "synth(1)", "scope": "FULL", "speaker_a": "speaker_1", "speaker_b": "speaker_3",
         "overlap_cs": 50, "overlap_sec": 0.5, "num_events": 1},
        {"recording_id": "synth(1)", "scope": "FULL", "speaker_a": "speaker_2", "speaker_b": "speaker_3",
         "overlap_cs": 50, "overlap_sec": 0.5, "num_events": 1},
    ])
    ov_summary_row = {
        "recording_id": "synth(1)", "scope": "FULL", "recording_duration_sec": 10.0, "speech_union_cs": 810,
        "speech_union_sec": 8.1, "overlap_cs": 150, "overlap_sec": 1.5, "overlap_ratio_speech": 150 / 810,
        "overlap_ratio_recording": 0.15, "num_overlap_events": 2, "mean_event_sec": 0.75,
        "median_event_sec": 0.75, "max_event_sec": 1.0, "overlap_2spk_sec": 1.0, "overlap_3spk_sec": 0.5,
        "overlap_4plus_sec": 0.0,
    }
    ev_bins = [0, 0, 1, 1, 0, 0]
    sec_bins = [0.0, 0.0, 0.5, 1.0, 0.0, 0.0]
    for i in range(len(S.DURATION_BIN_LABELS)):
        ov_summary_row[f"events_bin_{i}"] = ev_bins[i]
        ov_summary_row[f"sec_bin_{i}"] = sec_bins[i]
    ov_summary = pd.DataFrame([ov_summary_row])

    turns = pd.DataFrame([
        {"turn_id": "synth-1__speaker_1__t0001", "recording_id": "synth(1)", "speaker_local_id": "speaker_1",
         **_t("", 50, 300), "num_segments": 2, "merge_gap_sec": 0.0},
        {"turn_id": "synth-1__speaker_2__t0001", "recording_id": "synth(1)", "speaker_local_id": "speaker_2",
         **_t("", 200, 500), "num_segments": 3, "merge_gap_sec": 0.0},
        {"turn_id": "synth-1__speaker_3__t0001", "recording_id": "synth(1)", "speaker_local_id": "speaker_3",
         **_t("", 450, 710), "num_segments": 3, "merge_gap_sec": 0.0},
    ])

    def occ(spk, tot, clean, ov, o2, o3, nseg, turns_, mean, med, nev, nco, rank):
        return {"recording_id": "synth(1)", "speaker_local_id": spk, "total_speech_cs": tot,
                "total_speech_sec": tot / 100, "clean_speech_cs": clean, "clean_speech_sec": clean / 100,
                "overlap_speech_cs": ov, "overlap_speech_sec": ov / 100, "overlap_ratio": ov / tot,
                "overlap_2spk_sec": o2, "overlap_3plus_sec": o3, "num_segments": nseg, "turn_count": turns_,
                "mean_turn_sec": mean, "median_turn_sec": med, "num_overlap_events": nev,
                "num_unique_co_speakers": nco, "speech_share": tot / 1010, "dominance_rank": rank,
                "possible_global_speaker_id": None, "possible_repeat_speaker": None,
                "identity_confidence": None}
    speakers = pd.DataFrame([
        occ("speaker_1", 450, 300, 150, 1.0, 0.5, 4, 3, 1.5, 1.5, 2, 2, 1),
        occ("speaker_2", 300, 150, 150, 1.0, 0.5, 3, 1, 3.0, 3.0, 2, 2, 2),
        occ("speaker_3", 260, 210, 50, 0.0, 0.5, 3, 1, 2.6, 2.6, 1, 2, 3),
    ])

    def clip_t(a, b, ca, cb):
        return {**_t("target_", a, b), "clip_start_cs": ca, "clip_end_cs": cb,
                "clip_start_sec": ca / 100, "clip_end_sec": cb / 100}
    queue_internal = pd.DataFrame([
        {"review_id": "Q0001", "queue": "quick_scan", "order_index": 0, "recording_id": "synth(1)",
         "domain": "unknown", **clip_t(50, 550, 50, 550), "stratum": "third_1",
         "selection_reason": "speech_active_window", "inclusion_prob": 1.0, "is_control": False,
         "in_double_review": False, "source_ref": None},
        {"review_id": "D0001", "queue": "deep_audit", "order_index": 0, "recording_id": "synth(1)",
         "domain": "unknown", **clip_t(450, 500, 250, 700), "stratum": "overlap_3spk",
         "selection_reason": "overlap_event", "inclusion_prob": 1.0, "is_control": False,
         "in_double_review": True, "source_ref": "synth-1__FULL__ov00002"},
        {"review_id": "O0001", "queue": "overlap_validation", "order_index": 0, "recording_id": "synth(1)",
         "domain": "unknown", **clip_t(200, 300, 50, 450), "stratum": "2spk|1.00-2.00",
         "selection_reason": "overlap_event", "inclusion_prob": 1.0, "is_control": False,
         "in_double_review": False, "source_ref": "synth-1__FULL__ov00001"},
    ])

    def hq(rid, queue, task, a, b, ca, cb, tl=None):
        sub = S.CLIP_SUBDIR.get(queue, "deep")
        return {"review_id": rid, "queue": queue, "task_type": task, "order_index": 0,
                "recording_id": "synth(1)",
                "clip_file": f"clips/{sub}/synth-1__00-00-{a/100:06.3f}__00-00-{b/100:06.3f}__{rid}.wav",
                "timeline_file": tl, "clip_start_sec": ca / 100, "clip_end_sec": cb / 100,
                "target_start_sec": a / 100, "target_end_sec": b / 100,
                "target_start_in_clip_sec": (a - ca) / 100, "target_end_in_clip_sec": (b - ca) / 100,
                "display_label": "STANDARD_AUDIT_SAMPLE"}
    handoff = pd.DataFrame([
        hq("Q0001", "quick_scan", "QUICK", 50, 550, 50, 550),
        hq("D0001", "deep_audit", "DEEP", 450, 500, 250, 700, tl="clips/deep/D0001__timeline.json"),
        hq("D0001", "double_review", "DEEP", 450, 500, 250, 700, tl="clips/deep/D0001__timeline.json"),
    ])
    clips = pd.DataFrame([{
        "review_id": "D0001", "queue": "deep_audit", "recording_id": "synth(1)",
        "source_audio_path": "tests/fixtures/fixture data/CONVURL/wav/wav/synth(1).wav",
        "source_audio_sha256": "0" * 64,
        "clip_path": "handoff_reviewer/clips/deep/synth-1__00-00-04.500__00-00-05.000__D0001.wav",
        "clip_sha256": "1" * 64, "timeline_path": "handoff_reviewer/clips/deep/D0001__timeline.json",
        "clip_start_sec": 2.5, "clip_end_sec": 7.0, "target_start_sec": 4.5, "target_end_sec": 5.0,
        "start_frame": 20000, "num_frames": 36000, "sample_rate": 8000,
    }])
    findings = pd.DataFrame([
        {"review_id": "D0001", "reviewer_id": "perceptual_reviewer", "recording_id": "synth(1)",
         "target_start_sec": 4.5, "target_end_sec": 5.0, "audible_speaker_count": "3+",
         "overlap_present": "YES", "annotation_result": "CORRECT", "audio_quality": None,
         "language_condition": None, "confidence": "HIGH", "notes": None,
         "review_timestamp": "2026-10-05T12:00:00Z", "queue": "deep_audit", "background": None,
         "blind_record_id": "a" * 32, "final_record_id": "b" * 32, "num_revisions": 0},
        {"review_id": "Q0001", "reviewer_id": "perceptual_reviewer", "recording_id": "synth(1)",
         "target_start_sec": 0.5, "target_end_sec": 5.5, "audible_speaker_count": None,
         "overlap_present": None, "annotation_result": None, "audio_quality": "CLEAN",
         "language_condition": "URDU_DOMINANT", "confidence": "MEDIUM", "notes": "synthetic tones",
         "review_timestamp": "2026-10-05T12:01:00Z", "queue": "quick_scan", "background": "NONE",
         "blind_record_id": None, "final_record_id": "c" * 32, "num_revisions": 1},
    ])
    uem = pd.DataFrame([
        {"recording_id": "synth(1)", "split": "train", "uem_start_cs": 0, "uem_start_sec": 0.0,
         "uem_end_cs": 1000, "uem_end_sec": 10.0, "uem_path": "tests/fixtures/fixture data/CONVURL/convurl.train.uem",
         "uem_line": 1, "num_uem_rows": 1},
        {"recording_id": "synth(2)", "split": "dev", "uem_start_cs": 0, "uem_start_sec": 0.0,
         "uem_end_cs": 890, "uem_end_sec": 8.9, "uem_path": "tests/fixtures/fixture data/CONVURL/convurl.dev.uem",
         "uem_line": 1, "num_uem_rows": 1},
    ])

    return {
        "uem": uem,
        "recordings_base": recordings_base, "recordings": recordings, "segments": segments,
        "annotation_flags": annotation_flags, "audio_qc_flags": audio_qc_flags,
        "annotation_recording_summary": ann_summary, "activity_atoms": atoms, "overlap_events": events,
        "pairwise_overlap": pairwise, "overlap_recording_summary": ov_summary, "turns": turns,
        "speaker_occurrences": speakers, "queue_internal": queue_internal, "handoff_queue": handoff,
        "clips_manifest": clips, "manual_audit_findings": findings,
    }


def make_sample_tables() -> list[Path]:
    frames_ = sample_frames()
    missing = set(S.TABLES) - set(frames_)
    if missing:
        raise RuntimeError(f"no sample rows for tables {sorted(missing)}")
    out = []
    for name, df in frames_.items():
        out.append(io.write_table(df, SAMPLE_TABLES / f"{name}.parquet", S.TABLES[name]))
    return out


def main() -> int:
    written = make_corpus() + make_sample_tables()
    for p in written:
        print(f"{io.file_sha256(p)[:16]}  {p.relative_to(HERE).as_posix()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
