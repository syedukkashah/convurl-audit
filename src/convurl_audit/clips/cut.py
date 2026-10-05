"""Frame-exact WAV slicing at the native sample rate (no resampling, PCM_16)."""
from __future__ import annotations

import hashlib
import io as _io
from pathlib import Path

import numpy as np
import soundfile as sf


def read_frames(src: Path, start_frame: int, num_frames: int) -> tuple[np.ndarray, int]:
    with sf.SoundFile(str(src)) as f:
        if start_frame < 0 or start_frame + num_frames > f.frames:
            raise ValueError(f"{src.name}: frames [{start_frame}, {start_frame + num_frames}) outside 0..{f.frames}")
        f.seek(start_frame)
        data = f.read(num_frames, dtype="int16", always_2d=False)
        sr = f.samplerate
    if len(data) != num_frames:
        raise IOError(f"{src.name}: short read ({len(data)} of {num_frames} frames)")
    return data, sr


def wav_bytes(data: np.ndarray, sample_rate: int) -> bytes:
    buf = _io.BytesIO()
    sf.write(buf, data, sample_rate, subtype="PCM_16", format="WAV")
    return buf.getvalue()


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()
