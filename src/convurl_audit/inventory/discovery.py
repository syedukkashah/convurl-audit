"""Discover recording IDs and split membership from lst / uem / rttm / wav sources.

Original files are opened read-only. Lists and UEMs lack trailing newlines and mix CRLF/LF, so every
file is parsed as whitespace tokens per line (``str.splitlines`` handles all line endings).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from convurl_audit.common import paths
from convurl_audit.common.config import AuditConfig
from convurl_audit.common.ids import natural_key

SOURCES = ("lst", "uem", "rttm", "wav")


def token_lines(path: Path) -> list[list[str]]:
    """Non-empty lines of a text file as whitespace tokens. Tolerates CRLF/LF/CR and a missing final newline."""
    text = Path(path).read_bytes().decode("utf-8-sig")
    return [ln.split() for ln in text.splitlines() if ln.strip()]


def parse_lst_ids(path: Path) -> list[str]:
    return [toks[0] for toks in token_lines(path)]


def parse_uem_ids(path: Path) -> list[str]:
    return [toks[0] for toks in token_lines(path)]


def parse_rttm_ids(path: Path) -> list[str]:
    """Recording IDs (field 2) of SPEAKER lines, de-duplicated in first-seen order."""
    seen: dict[str, None] = {}
    for toks in token_lines(path):
        if len(toks) >= 2 and toks[0] == "SPEAKER":
            seen.setdefault(toks[1], None)
    return list(seen)


_PARSERS = {"lst": parse_lst_ids, "uem": parse_uem_ids, "rttm": parse_rttm_ids}


@dataclass
class Discovery:
    # source -> split -> ordered IDs (wav uses the pseudo split "wav")
    membership: dict[str, dict[str, list[str]]] = field(default_factory=dict)
    # kind -> split -> path (only files that exist)
    split_files: dict[str, dict[str, Path]] = field(default_factory=dict)
    missing_split_files: list[str] = field(default_factory=list)
    wav_files: dict[str, Path] = field(default_factory=dict)

    def ids(self, source: str) -> set[str]:
        return {r for ids in self.membership.get(source, {}).values() for r in ids}

    def all_ids(self) -> list[str]:
        out: set[str] = set()
        for s in SOURCES:
            out |= self.ids(s)
        return sorted(out, key=natural_key)

    def splits_of(self, recording_id: str, source: str = "lst") -> list[str]:
        return [sp for sp, ids in self.membership.get(source, {}).items() if recording_id in ids]

    def missing_sources(self, recording_id: str) -> list[str]:
        return [s for s in SOURCES if recording_id not in self.ids(s)]


def discover(cfg: AuditConfig) -> Discovery:
    d = Discovery()
    for kind, parser in _PARSERS.items():
        d.membership[kind] = {}
        d.split_files[kind] = {}
        for split in cfg["splits"]:
            p = paths.split_file(cfg, kind, split)
            if p.is_file():
                d.split_files[kind][split] = p
                d.membership[kind][split] = parser(p)
            else:
                d.missing_split_files.append(paths.rel_to_repo(cfg, p))
    adir = paths.audio_dir(cfg)
    wavs = sorted(adir.glob("*.wav"), key=lambda p: natural_key(p.stem)) if adir.is_dir() else []
    d.wav_files = {p.stem: p for p in wavs}
    d.membership["wav"] = {"wav": list(d.wav_files)}
    return d


def resolve_split(d: Discovery, recording_id: str, split_order) -> str | None:
    """Split from the lst; falls back to uem then rttm membership. First in configured order wins."""
    for source in ("lst", "uem", "rttm"):
        sps = d.splits_of(recording_id, source)
        if sps:
            return sorted(sps, key=list(split_order).index)[0]
    return None
