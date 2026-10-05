from __future__ import annotations

import re

CS_PER_SEC = 100

_NUM_RE = re.compile(r"^(-?)(\d*)(?:\.(\d*))?$")


class PrecisionError(ValueError):
    """Timestamp has more than 2 decimal places; caller must flag TIMESTAMP_PRECISION."""


def _split(text: str) -> tuple[int, int, str]:
    m = _NUM_RE.match(text.strip())
    if not m or (m.group(2) == "" and not m.group(3)):
        raise ValueError(f"not a decimal number: {text!r}")
    sign = -1 if m.group(1) else 1
    return sign, int(m.group(2) or 0), m.group(3) or ""


def parse_cs(text: str) -> int:
    """Exact string -> integer centiseconds. No float step. Raises PrecisionError for >2 decimals."""
    sign, whole, frac = _split(text)
    if len(frac) > 2:
        raise PrecisionError(text)
    return sign * (whole * CS_PER_SEC + int(frac.ljust(2, "0")))


def parse_cs_lenient(text: str) -> tuple[int, bool]:
    """Like parse_cs but rounds >2 decimals half-up; returns (cs, exact)."""
    sign, whole, frac = _split(text)
    if len(frac) <= 2:
        return sign * (whole * CS_PER_SEC + int(frac.ljust(2, "0"))), True
    head, rest = int(frac[:2]), frac[2:]
    cs = whole * CS_PER_SEC + head + (1 if rest[0] >= "5" else 0)
    return sign * cs, False


def cs_to_sec(cs: int) -> float:
    return cs / CS_PER_SEC


def sec_to_cs(sec: float) -> int:
    """Only for config values / derived times, never for parsing annotations."""
    return int(round(sec * CS_PER_SEC))


def cs_to_frames(cs: int, sample_rate: int) -> int:
    if sample_rate % CS_PER_SEC:
        raise ValueError(f"sample_rate {sample_rate} not a multiple of {CS_PER_SEC}")
    return cs * (sample_rate // CS_PER_SEC)


def fmt_hms_ms(sec: float, sep: str = "-") -> str:
    """1234.5 -> 00-20-34.500 (filename-safe by default)."""
    ms_total = int(round(sec * 1000))
    h, rem = divmod(ms_total, 3_600_000)
    m, rem = divmod(rem, 60_000)
    s, ms = divmod(rem, 1000)
    return f"{h:02d}{sep}{m:02d}{sep}{s:02d}.{ms:03d}"
