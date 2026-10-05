"""Tiny synthetic CONVURL-like corpora for A1 unit tests (written into tmp_path only)."""
from __future__ import annotations

import wave
import zipfile
from pathlib import Path

import numpy as np

from convurl_audit.common.config import DEFAULT_CONFIG, load_config

SR = 8000


def write_wav(path: Path, samples: np.ndarray, sr: int = SR) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    x = np.asarray(samples, dtype=np.int16)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1 if x.ndim == 1 else x.shape[1])
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(x.tobytes())
    return path


def tone(sec: float, amp: int = 3000, sr: int = SR, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = int(round(sec * sr))
    t = np.arange(n) / sr
    return (amp * np.sin(2 * np.pi * 300 * t) + rng.normal(0, 50, n)).astype(np.int16)


def make_corpus(tmp_path: Path, corrupt_zip_for: str | None = None, empty_meta: bool = True,
                extra_audio: dict | None = None):
    """Corpus under a path with spaces and parentheses.

    politics(1) train, scholar(2) dev, politics(3) test (in lst+wav+zip, absent from rttm/uem).
    Returns (cfg, data_root).
    """
    root = tmp_path / "my data (copy)" / "CONVURL" / "CONVURL"
    adir = root / "wav" / "wav"
    audio = {"politics(1)": tone(4.0, seed=1), "scholar(2)": tone(3.0, seed=2), "politics(3)": tone(2.0, seed=3)}
    audio.update(extra_audio or {})
    for rid, x in audio.items():
        write_wav(adir / f"{rid}.wav", x)
    # lists: mixed CRLF/LF, no trailing newline
    (root / "convurl.train.lst").write_bytes(b"politics(1)")
    (root / "convurl.dev.lst").write_bytes(b"scholar(2)\r\n")
    (root / "convurl.test.lst").write_bytes(b"politics(3)")
    (root / "convurl.train.uem").write_bytes(b"politics(1) 1 0.00 4")
    (root / "convurl.dev.uem").write_bytes(b"scholar(2) 1 0.00 3\n")
    (root / "convurl.test.uem").write_bytes(b"")
    (root / "convurl.train.rttm").write_bytes(
        b"SPEAKER politics(1) 1 0.10 1.00 <NA> <NA> speaker_1 <NA> <NA>\r\n"
        b"SPEAKER politics(1) 1 1.50 2.00 <NA> <NA> speaker_2 <NA> <NA>\r\n")
    (root / "convurl.dev.rttm").write_bytes(
        b"SPEAKER scholar(2) 1 0.00 2.50 <NA> <NA> speaker_1 <NA> <NA>\r\n")
    (root / "convurl.test.rttm").write_bytes(b"")
    with zipfile.ZipFile(root / "wav.zip", "w", zipfile.ZIP_STORED) as z:
        for rid in audio:
            data = (adir / f"{rid}.wav").read_bytes()
            if rid == corrupt_zip_for:
                data = data[:-2] + bytes([data[-2] ^ 0xFF, data[-1]])
            z.writestr(f"wav/{rid}.wav", data)
    meta = tmp_path / "my data (copy)" / "Speaker Profiles"
    meta.mkdir(parents=True, exist_ok=True)
    if not empty_meta:
        (meta / "x.txt").write_text("x")
    cfg = load_config(DEFAULT_CONFIG, overrides={
        "data_root": str(root), "output_root": str(tmp_path / "out"), "run_name": "main",
        "audio_qc": {"chunk_frames": 1000},
    }, repo_root=tmp_path, use_local=False)
    return cfg, root
