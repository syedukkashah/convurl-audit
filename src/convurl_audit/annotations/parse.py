"""Pure text parsers for CONVURL ``.rttm`` / ``.uem`` / ``.lst`` files (text in, records out).

No filesystem access, no pandas. Conventions verified on the real release (CLAUDE.md §0):

* Files mix CRLF/LF and may lack a trailing newline -> lines are split on ``\\n`` and a trailing
  ``\\r`` is stripped; fields are whitespace tokens (recording IDs contain parentheses).
* Line numbers are 1-based *physical* lines of the file; blank lines are skipped but still counted.
* Times are parsed exactly to integer centiseconds (``timecodes.parse_cs``). A value with more than
  2 decimals is lenient-rounded and reported as ``TIMESTAMP_PRECISION``; an unparseable value is
  reported as ``MALFORMED_LINE``.

RTTM line: ``SPEAKER <file> <chan> <start> <dur> <ortho> <stype> <name> <conf> <slat>`` (10 fields).
UEM line:  ``<file> <chan> <start> <end>`` (4 fields).
"""
from __future__ import annotations

from dataclasses import dataclass, field

from ..common.timecodes import PrecisionError, parse_cs, parse_cs_lenient

RTTM_FIELDS = 10
UEM_FIELDS = 4
NA_TOKENS = frozenset({"<NA>", ""})


@dataclass
class Issue:
    """A problem found while parsing one line; turned into a flag by ``checks``."""

    flag_type: str  # MALFORMED_LINE | TIMESTAMP_PRECISION
    details: dict


@dataclass
class RttmRecord:
    split: str
    source: str  # repo-relative path of the RTTM file
    line: int  # 1-based physical line
    raw: str
    recording_id: str | None
    speaker: str | None  # None when <NA>/empty/absent
    start_cs: int | None  # None when unparseable
    dur_cs: int | None
    issues: list[Issue] = field(default_factory=list)

    @property
    def end_cs(self) -> int | None:
        if self.start_cs is None or self.dur_cs is None:
            return None
        return self.start_cs + self.dur_cs

    @property
    def kept(self) -> bool:
        """Becomes a segments row iff recording id and both times are readable."""
        return self.recording_id is not None and self.start_cs is not None and self.dur_cs is not None

    def has(self, flag_type: str) -> bool:
        return any(i.flag_type == flag_type for i in self.issues)


@dataclass
class UemRecord:
    split: str
    source: str
    line: int
    raw: str
    recording_id: str | None
    start_cs: int | None
    end_cs: int | None
    issues: list[Issue] = field(default_factory=list)

    @property
    def usable(self) -> bool:
        return (self.recording_id is not None and self.start_cs is not None and self.end_cs is not None
                and not any(i.flag_type == "MALFORMED_LINE" for i in self.issues))


def iter_lines(text: str):
    """Yield (1-based physical line number, stripped content) for non-blank lines."""
    if text.startswith("﻿"):
        text = text[1:]
    for n, line in enumerate(text.split("\n"), start=1):
        line = line.rstrip("\r")
        if line.strip():
            yield n, line


def _num(token: str | None, name: str, issues: list[Issue]) -> int | None:
    if token is None:
        return None
    try:
        return parse_cs(token)
    except PrecisionError:
        cs, _ = parse_cs_lenient(token)
        prec = next((i for i in issues if i.flag_type == "TIMESTAMP_PRECISION"), None)
        if prec is None:  # one TIMESTAMP_PRECISION issue per line, listing every affected field
            prec = Issue("TIMESTAMP_PRECISION", {"fields": {}})
            issues.append(prec)
        prec.details["fields"][name] = {"raw": token, "rounded_cs": cs}
        return cs
    except ValueError:
        return None


def _readable_id(tokens: list[str], idx: int) -> str | None:
    if len(tokens) > idx and tokens[idx] not in NA_TOKENS:
        return tokens[idx]
    return None


def parse_rttm_line(line: str, line_no: int, split: str, source: str) -> RttmRecord:
    tokens = line.split()
    issues: list[Issue] = []
    reasons: list[str] = []
    if len(tokens) != RTTM_FIELDS:
        reasons.append(f"field_count={len(tokens)}")
    if tokens and tokens[0] != "SPEAKER":
        reasons.append(f"type={tokens[0]}")
    rec_id = _readable_id(tokens, 1)
    start_tok = tokens[3] if len(tokens) > 3 else None
    dur_tok = tokens[4] if len(tokens) > 4 else None
    start = _num(start_tok, "start", issues)
    dur = _num(dur_tok, "duration", issues)
    for name, tok, val in (("start", start_tok, start), ("duration", dur_tok, dur)):
        if val is None:
            reasons.append(f"unparseable_{name}={tok!r}" if tok is not None else f"missing_{name}")
    if rec_id is None:
        reasons.append("missing_recording_id")
    speaker = tokens[7] if len(tokens) > 7 and tokens[7] not in NA_TOKENS else None
    if reasons:
        issues.insert(0, Issue("MALFORMED_LINE", {"reasons": reasons, "raw": line}))
    return RttmRecord(split, source, line_no, line, rec_id, speaker, start, dur, issues)


def parse_rttm_text(text: str, split: str, source: str) -> list[RttmRecord]:
    """One record per non-blank line (malformed ones included, see ``RttmRecord.kept``)."""
    return [parse_rttm_line(line, n, split, source) for n, line in iter_lines(text)]


def parse_uem_line(line: str, line_no: int, split: str, source: str) -> UemRecord:
    tokens = line.split()
    issues: list[Issue] = []
    reasons: list[str] = []
    if len(tokens) != UEM_FIELDS:
        reasons.append(f"field_count={len(tokens)}")
    rec_id = _readable_id(tokens, 0)
    start_tok = tokens[2] if len(tokens) > 2 else None
    end_tok = tokens[3] if len(tokens) > 3 else None
    start = _num(start_tok, "uem_start", issues)
    end = _num(end_tok, "uem_end", issues)
    for name, tok, val in (("uem_start", start_tok, start), ("uem_end", end_tok, end)):
        if val is None:
            reasons.append(f"unparseable_{name}={tok!r}" if tok is not None else f"missing_{name}")
    if rec_id is None:
        reasons.append("missing_recording_id")
    if start is not None and end is not None and end <= start:
        reasons.append("uem_end<=uem_start")
    if reasons:
        issues.insert(0, Issue("MALFORMED_LINE", {"reasons": reasons, "raw": line}))
    return UemRecord(split, source, line_no, line, rec_id, start, end, issues)


def parse_uem_text(text: str, split: str, source: str) -> list[UemRecord]:
    return [parse_uem_line(line, n, split, source) for n, line in iter_lines(text)]


def parse_lst_text(text: str) -> list[str]:
    """Recording IDs, one per whitespace token, in file order."""
    out: list[str] = []
    for _, line in iter_lines(text):
        out.extend(line.split())
    return out
