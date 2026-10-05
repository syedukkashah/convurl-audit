"""Chunked, read-only signal metrics for one WAV (soundfile.blocks).

All amplitudes are expressed in 16-bit units: samples are read as int32 and arithmetically shifted
right by 16, so full scale positive is 32767 for any PCM width, and exact digital zeros stay zero.
A frame is "digital silence" when every channel is exactly zero; runs are carried across chunk
boundaries.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import soundfile as sf

FULL_SCALE = 32768.0


def _db(x: float, power: bool = False) -> float:
    if x <= 0:
        return float("-inf")
    return (10.0 if power else 20.0) * math.log10(x)


def _runs(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Start/end (exclusive) indices of True runs."""
    padded = np.concatenate(([False], mask, [False]))
    d = np.diff(padded.astype(np.int8))
    return np.flatnonzero(d == 1), np.flatnonzero(d == -1)


def compute_metrics(path: Path, chunk_frames: int = 1 << 20, clip_abs: int = 32767) -> dict:
    with sf.SoundFile(str(path), "r") as f:
        sr = f.samplerate
        channels = f.channels
    n = 0               # frames
    n_samples = 0
    s1 = 0.0
    s2 = 0.0
    peak = 0
    clipped = 0
    first_clip = last_clip = None
    best_len, best_start = 0, None
    open_start = None   # global frame index of a zero run touching the previous chunk end

    for block in sf.blocks(str(path), blocksize=int(chunk_frames), dtype="int32", always_2d=True):
        x = (block >> 16).astype(np.int64)  # 16-bit units, exact
        m = x.shape[0]
        if m == 0:
            continue
        n_samples += x.size
        s1 += float(x.sum())
        s2 += float((x * x).sum())
        ax = np.abs(x)
        peak = max(peak, int(ax.max()))
        clip_frames = np.flatnonzero((ax >= clip_abs).any(axis=1))
        clipped += int((ax >= clip_abs).sum())
        if clip_frames.size:
            if first_clip is None:
                first_clip = n + int(clip_frames[0])
            last_clip = n + int(clip_frames[-1])

        zero = ~(x != 0).any(axis=1)
        starts, ends = _runs(zero)
        if open_start is not None and (starts.size == 0 or starts[0] != 0):
            # the carried run ended exactly at the chunk boundary
            if n - open_start > best_len:
                best_len, best_start = n - open_start, open_start
            open_start = None
        for s, e in zip(starts.tolist(), ends.tolist()):
            g_start = open_start if (s == 0 and open_start is not None) else n + s
            if e == m:
                open_start = g_start  # may continue into the next chunk
            else:
                length = n + e - g_start
                if length > best_len:
                    best_len, best_start = length, g_start
                if s == 0:
                    open_start = None
        n += m
    if open_start is not None and n - open_start > best_len:
        best_len, best_start = n - open_start, open_start

    mean = s1 / n_samples if n_samples else 0.0
    ms = s2 / n_samples if n_samples else 0.0
    return {
        "sample_rate": sr,
        "channels": channels,
        "frames_read": n,
        "peak_dbfs": _db(peak / FULL_SCALE) if n_samples else None,
        "rms_dbfs": _db(ms / FULL_SCALE ** 2, power=True) if n_samples else None,
        "clip_fraction": clipped / n_samples if n_samples else None,
        "clipped_samples": clipped,
        "first_clip_sec": None if first_clip is None else first_clip / sr,
        "last_clip_sec": None if last_clip is None else (last_clip + 1) / sr,
        "dc_offset": mean / FULL_SCALE if n_samples else None,
        "longest_digital_silence_sec": best_len / sr if sr else None,
        "silence_start_sec": None if best_start is None else best_start / sr,
        "silence_end_sec": None if best_start is None else (best_start + best_len) / sr,
    }
