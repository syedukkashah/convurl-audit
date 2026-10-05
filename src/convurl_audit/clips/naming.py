"""Clip / timeline file names. Never contain stratum or selection reason (CLAUDE.md §14/§15)."""
from __future__ import annotations

from ..common.ids import sanitize_id
from ..common.schemas import CLIP_SUBDIR
from ..common.timecodes import fmt_hms_ms


def clip_stem(review_id: str, recording_id: str, target_start_sec: float, target_end_sec: float) -> str:
    """D0007__politics-17__00-14-31.200__00-14-34.100 (target times, not clip times)."""
    return (f"{review_id}__{sanitize_id(recording_id)}__"
            f"{fmt_hms_ms(target_start_sec)}__{fmt_hms_ms(target_end_sec)}")


def clip_relpath(queue: str, review_id: str, recording_id: str, ts: float, te: float) -> str:
    """Path relative to the handoff root, POSIX separators."""
    return f"clips/{CLIP_SUBDIR[queue]}/{clip_stem(review_id, recording_id, ts, te)}.wav"


def timeline_relpath(queue: str, review_id: str, recording_id: str, ts: float, te: float) -> str:
    return f"clips/{CLIP_SUBDIR[queue]}/{clip_stem(review_id, recording_id, ts, te)}__timeline.png"
