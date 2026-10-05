"""Read-only audio file facts: WAV header (stdlib wave + soundfile), streaming sha256/CRC32, wav.zip CRC lookup."""
from __future__ import annotations

import hashlib
import json
import wave
import zipfile
import zlib
from pathlib import Path

import soundfile as sf

_BUF = 1 << 20

_CODEC = {1: "pcm_u8", 2: "pcm_s16le", 3: "pcm_s24le", 4: "pcm_s32le"}


def read_header(path: Path) -> dict:
    """Header facts from both readers. Raises on unreadable files (caller flags)."""
    with wave.open(str(path), "rb") as w:
        wv = {"frames": w.getnframes(), "rate": w.getframerate(), "channels": w.getnchannels(),
              "sampwidth": w.getsampwidth()}
    info = sf.info(str(path))
    return {
        "num_frames": int(wv["frames"]),
        "sample_rate": int(wv["rate"]),
        "channels": int(wv["channels"]),
        "sample_width_bytes": int(wv["sampwidth"]),
        "codec": _CODEC.get(wv["sampwidth"], f"pcm_{8 * wv['sampwidth']}bit"),
        "duration_sec": wv["frames"] / wv["rate"] if wv["rate"] else None,
        "sf_frames": int(info.frames),
        "sf_samplerate": int(info.samplerate),
        "sf_channels": int(info.channels),
        "sf_subtype": str(info.subtype),
        "header_frames_match": int(wv["frames"]) == int(info.frames),
    }


def hash_file(path: Path) -> tuple[str, int]:
    """One streaming pass: (sha256 hex, crc32 unsigned int)."""
    h = hashlib.sha256()
    crc = 0
    with open(path, "rb") as f:
        while chunk := f.read(_BUF):
            h.update(chunk)
            crc = zlib.crc32(chunk, crc)
    return h.hexdigest(), crc & 0xFFFFFFFF


class HashCache:
    """JSON cache keyed by (repo-relative path, size, mtime_ns). Output is identical with or without it."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.data: dict[str, dict] = {}
        if self.path.is_file():
            try:
                self.data = json.loads(self.path.read_text(encoding="utf-8"))
            except (ValueError, OSError):
                self.data = {}
        self.hits = 0
        self.misses = 0

    @staticmethod
    def _key(rel: str, st) -> str:
        return f"{rel}|{st.st_size}|{st.st_mtime_ns}"

    def get(self, abs_path: Path, rel: str) -> tuple[str, int]:
        st = Path(abs_path).stat()
        key = self._key(rel, st)
        hit = self.data.get(key)
        if hit and "sha256" in hit and "crc32" in hit:
            self.hits += 1
            return hit["sha256"], int(hit["crc32"])
        self.misses += 1
        sha, crc = hash_file(abs_path)
        # drop stale entries for the same path
        for k in [k for k in self.data if k.split("|", 1)[0] == rel]:
            del self.data[k]
        self.data[key] = {"sha256": sha, "crc32": crc}
        return sha, crc

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.data, sort_keys=True, indent=1), encoding="utf-8")
        tmp.replace(self.path)


def zip_members(zip_path: Path) -> dict[str, tuple[int, int]] | None:
    """member name -> (CRC32, uncompressed size), read from the central directory only. None if no zip."""
    if not Path(zip_path).is_file():
        return None
    with zipfile.ZipFile(zip_path, "r") as z:
        return {i.filename: (i.CRC & 0xFFFFFFFF, i.file_size) for i in z.infolist() if not i.is_dir()}
