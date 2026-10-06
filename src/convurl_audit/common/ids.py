from __future__ import annotations

import hashlib
import re

_ID_RE = re.compile(r"^([A-Za-z_]+)\((\d+)\)$")
_SAFE_RE = re.compile(r"[^A-Za-z0-9_-]+")


def sanitize_id(recording_id: str) -> str:
    """politics(17) -> politics-17. Filesystem/URL safe, injective for CONVURL-style IDs."""
    m = _ID_RE.match(recording_id)
    if m:
        return f"{m.group(1)}-{m.group(2)}"
    return _SAFE_RE.sub("_", recording_id).strip("_")


def assert_injective(recording_ids) -> None:
    by_safe: dict[str, set[str]] = {}
    for r in recording_ids:
        by_safe.setdefault(sanitize_id(r), set()).add(r)
    clashes = {s: sorted(rs) for s, rs in sorted(by_safe.items()) if len(rs) > 1}
    if clashes:
        raise ValueError(f"sanitize_id collision among recording IDs: {clashes}")


def domain_of(recording_id: str) -> str:
    m = _ID_RE.match(recording_id)
    return m.group(1) if m else "unknown"


def natural_key(s: str) -> tuple:
    """speaker_10 sorts after speaker_9; politics(10) after politics(2)."""
    return tuple(int(t) if t.isdigit() else t for t in re.split(r"(\d+)", s))


def stable_id(*parts: object, length: int = 10) -> str:
    joined = "\x1f".join(str(p) for p in parts)
    return hashlib.sha1(joined.encode("utf-8")).hexdigest()[:length]


def stable_seed(*parts: object) -> int:
    joined = "\x1f".join(str(p) for p in parts)
    return int.from_bytes(hashlib.sha256(joined.encode("utf-8")).digest()[:8], "big")
