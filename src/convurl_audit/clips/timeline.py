"""Small deterministic annotation-timeline PNG for DEEP items (shown only after the blind answer)."""
from __future__ import annotations

import io as _io

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from ..common.ids import natural_key  # noqa: E402
from ..common.timecodes import fmt_hms_ms  # noqa: E402

BAR = "#3b6ea8"
TARGET = "#e8590c"


def render_png(recording_id: str, segments: pd.DataFrame, clip_start_cs: int, clip_end_cs: int,
               target_start_cs: int, target_end_cs: int) -> bytes:
    """One row per speaker active in the clip window; RTTM segments as bars (clip seconds);
    target shaded. ``segments`` = structurally valid segments of this recording."""
    m = (segments["end_cs"] > clip_start_cs) & (segments["start_cs"] < clip_end_cs)
    seg = segments[m]
    speakers = sorted({str(s) for s in seg["speaker_local_id"].dropna()}, key=natural_key)
    dur = (clip_end_cs - clip_start_cs) / 100
    n = max(1, len(speakers))
    fig, ax = plt.subplots(figsize=(7.0, 0.9 + 0.38 * n), dpi=100)
    ax.axvspan((target_start_cs - clip_start_cs) / 100, (target_end_cs - clip_start_cs) / 100,
               color=TARGET, alpha=0.18, lw=0)
    for row, spk in enumerate(speakers):
        y = n - 1 - row
        for s, e in sorted(zip(seg.loc[seg["speaker_local_id"] == spk, "start_cs"],
                               seg.loc[seg["speaker_local_id"] == spk, "end_cs"])):
            a = (max(int(s), clip_start_cs) - clip_start_cs) / 100
            b = (min(int(e), clip_end_cs) - clip_start_cs) / 100
            ax.broken_barh([(a, b - a)], (y - 0.32, 0.64), facecolors=BAR)
    if not speakers:
        ax.text(dur / 2, 0, "no annotated speech in this clip", ha="center", va="center", fontsize=9)
    ax.set_yticks(range(n))
    ax.set_yticklabels(list(reversed(speakers)) if speakers else [""], fontsize=8)
    ax.set_ylim(-0.6, n - 0.4)
    ax.set_xlim(0, dur)
    ax.set_xlabel("seconds from clip start   (shaded = TARGET)", fontsize=8)
    ax.tick_params(axis="x", labelsize=8)
    ax.grid(axis="x", alpha=0.3)
    ax.set_title(f"{recording_id}   clip {fmt_hms_ms(clip_start_cs / 100, ':')} - "
                 f"{fmt_hms_ms(clip_end_cs / 100, ':')}", fontsize=9)
    fig.tight_layout()
    buf = _io.BytesIO()
    fig.savefig(buf, format="png", metadata={"Software": None})
    plt.close(fig)
    return buf.getvalue()
