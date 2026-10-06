"""Report figures (matplotlib, Agg, deterministic PNG: fixed size/dpi, no timestamp metadata).

Styling follows the dataviz reference palette: categorical slot 1 (blue) = politics, slot 2
(orange) = scholar, slot 3 (aqua) only for a third series; hairline solid grid, recessive axes,
text in ink tokens (never series colours), legend whenever >= 2 series.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
import matplotlib.ticker

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from ..common import schemas as S  # noqa: E402
from ..common.ids import natural_key  # noqa: E402

SURFACE = "#fcfcfb"
INK, INK2, MUTED = "#0b0b0b", "#52514e", "#898781"
GRID, AXIS = "#e1e0d9", "#c3c2b7"
DOMAIN_COLOR = {"politics": "#2a78d6", "scholar": "#eb6834"}
THIRD = "#1baf7a"
DOMAINS = ("politics", "scholar")
DPI = 150

RC = {
    "font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 11, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "axes.labelsize": 9, "axes.labelcolor": INK2, "axes.edgecolor": AXIS,
    "axes.linewidth": 0.8, "axes.facecolor": SURFACE, "figure.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelcolor": INK2, "ytick.labelcolor": INK2,
    "axes.grid": True, "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": 0.6, "grid.linestyle": "-",
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False, "text.color": INK,
    "svg.hashsalt": "convurl", "path.simplify": False,
}


def _save(fig, path: Path, note: str | None = None) -> Path:
    if note:
        fig.get_layout_engine().set(rect=(0, 0.05, 1, 0.95))
        fig.text(0.01, 0.01, note, fontsize=7, color=MUTED, ha="left", va="bottom")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.png")
    fig.savefig(tmp, dpi=DPI, metadata={"Software": None})
    plt.close(fig)
    tmp.replace(path)
    return path


def _fig(w=7.0, h=4.0, nrows=1, ncols=1, **kw):
    fig, ax = plt.subplots(nrows, ncols, figsize=(w, h), constrained_layout=True, **kw)
    return fig, ax


def _domain(df: pd.DataFrame) -> pd.Series:
    return df["recording_id"].str.extract(r"^([A-Za-z_]+)\(")[0].fillna("unknown")


def recording_duration(rb: pd.DataFrame, path: Path) -> Path:
    mins = rb["duration_sec"].astype(float) / 60
    edges = np.arange(np.floor(mins.min() / 5) * 5, np.ceil(mins.max() / 5) * 5 + 5, 5)
    fig, axes = _fig(7, 4.2, 2, 1, sharex=True)
    for ax, d in zip(axes, DOMAINS):
        v = mins[rb["domain"] == d]
        ax.hist(v, bins=edges, color=DOMAIN_COLOR[d], edgecolor=SURFACE, linewidth=2)
        ax.set_title(f"{d}  (n={len(v)}, {v.sum() / 60:.2f} h)", fontsize=9, color=INK2, fontweight="normal")
        ax.set_ylabel("recordings")
        ax.grid(axis="x", visible=False)
        ax.yaxis.get_major_locator().set_params(integer=True)
    axes[-1].set_xlabel("recording duration (minutes, 5-min bins)")
    fig.suptitle("Recording duration distribution", x=0.01, ha="left", fontweight="bold", fontsize=11)
    return _save(fig, path)


def speaker_duration(occ: pd.DataFrame, path: Path) -> Path:
    mins = occ["total_speech_sec"].astype(float) / 60
    dom = _domain(occ)
    edges = np.logspace(np.log10(max(mins.min(), 0.05) * 0.9), np.log10(mins.max() * 1.1), 25)
    fig, axes = _fig(7, 4.2, 2, 1, sharex=True)
    for ax, d in zip(axes, DOMAINS):
        v = mins[dom == d]
        ax.hist(v, bins=edges, color=DOMAIN_COLOR[d], edgecolor=SURFACE, linewidth=1.5)
        ax.axvline(v.median(), color=INK2, linewidth=1)
        ax.set_title(f"{d}  ({len(v)} speaker occurrences; vertical line = median {v.median():.1f} min)",
                     fontsize=9, color=INK2, fontweight="normal")
        ax.set_ylabel("speakers")
        ax.set_xscale("log")
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda x, _: f"{x:g}"))
        ax.grid(axis="x", visible=False)
    axes[-1].set_xlabel("total speech per speaker occurrence (minutes, log scale)")
    fig.suptitle("Speaker speech-duration distribution", x=0.01, ha="left", fontweight="bold", fontsize=11)
    return _save(fig, path, "Speaker labels are local to each recording; one person may appear as several occurrences.")


def speakers_per_recording(occ: pd.DataFrame, path: Path) -> Path:
    cnt = occ.groupby("recording_id").size().rename("n").reset_index()
    cnt["domain"] = _domain(cnt)
    ks = np.arange(cnt["n"].min(), cnt["n"].max() + 1)
    fig, ax = _fig(7, 3.6)
    w = 0.38
    for i, d in enumerate(DOMAINS):
        vc = cnt[cnt["domain"] == d]["n"].value_counts().reindex(ks, fill_value=0)
        ax.bar(ks + (i - 0.5) * (w + 0.02), vc.values, width=w, color=DOMAIN_COLOR[d], label=d)
    ax.set_xticks(ks)
    ax.set_xlabel("number of local speaker labels in the recording")
    ax.set_ylabel("recordings")
    ax.yaxis.get_major_locator().set_params(integer=True)
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper right")
    ax.set_title("Speakers per recording")
    return _save(fig, path)


def overlap_ratio(osum: pd.DataFrame, path: Path) -> Path:
    f = osum[osum["scope"] == "FULL"].copy()
    f["domain"] = _domain(f)
    f["pct"] = 100 * f["overlap_ratio_speech"].astype(float)
    f = f.sort_values(["pct", "recording_id"]).reset_index(drop=True)
    fig, ax = _fig(7, 7.6)
    y = np.arange(len(f))
    for d in DOMAINS:
        g = f[f["domain"] == d]
        ax.hlines(g.index, 0, g["pct"], color=GRID, linewidth=1.2, zorder=1)
        ax.scatter(g["pct"], g.index, s=36, color=DOMAIN_COLOR[d], edgecolor=SURFACE, linewidth=1.5, zorder=3,
                   label=d)
    corpus = 100 * f["overlap_sec"].sum() / f["speech_union_sec"].sum()
    ax.axvline(corpus, color=INK2, linewidth=1)
    ax.text(corpus, len(f) - 0.2, f" corpus {corpus:.2f}%", color=INK2, fontsize=8, va="bottom")
    ax.set_yticks(y, f["recording_id"], fontsize=7.5)
    ax.set_ylim(-0.8, len(f) + 0.6)
    ax.set_xlim(0, f["pct"].max() * 1.12)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("overlapped speech (% of speech time, RTTM FULL scope)")
    ax.legend(loc="lower right")
    ax.set_title("Overlap ratio per recording")
    return _save(fig, path)


def overlap_duration(events: pd.DataFrame, path: Path) -> Path:
    ev = events[events["scope"] == "FULL"]
    labels = list(S.DURATION_BIN_LABELS)
    x = np.arange(len(labels))
    fig, ax = _fig(7, 3.8)
    w = 0.38
    series = (("2 speakers", ev["active_speaker_count"] == 2, DOMAIN_COLOR["politics"]),
              ("3+ speakers", ev["active_speaker_count"] >= 3, DOMAIN_COLOR["scholar"]))
    for i, (name, mask, col) in enumerate(series):
        vc = ev[mask]["duration_bin"].value_counts().reindex(labels, fill_value=0)
        bars = ax.bar(x + (i - 0.5) * (w + 0.02), vc.values, width=w, color=col, label=f"{name} (n={int(mask.sum())})")
        for b, v in zip(bars, vc.values):
            ax.text(b.get_x() + b.get_width() / 2, v, f"{v}", ha="center", va="bottom", fontsize=7, color=INK2)
    ax.set_xticks(x, [f"{lab} s" for lab in labels])
    ax.set_xlabel("overlap event duration (half-open bins)")
    ax.set_ylabel("overlap events")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper left", title="max simultaneous speakers", title_fontsize=8)
    ax.set_title("Overlap event duration distribution")
    return _save(fig, path, "Every overlap is an identical interval duplicated per speaker; no event shorter than 0.25 s.")


def overlap_speaker_count(osum: pd.DataFrame, path: Path) -> Path:
    f = osum[osum["scope"] == "FULL"].copy()
    f["domain"] = _domain(f)
    cats = ["1 speaker", "2 speakers", "3 speakers", "4+ speakers"]
    fig, ax = _fig(7, 3.8)
    x = np.arange(len(cats))
    w = 0.38
    for i, d in enumerate(DOMAINS):
        g = f[f["domain"] == d]
        one = (g["speech_union_sec"] - g["overlap_sec"]).sum()
        vals = np.array([one, g["overlap_2spk_sec"].sum(), g["overlap_3spk_sec"].sum(), g["overlap_4plus_sec"].sum()]) / 3600
        bars = ax.bar(x + (i - 0.5) * (w + 0.02), vals, width=w, color=DOMAIN_COLOR[d], label=d)
        tot = vals.sum()
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.2f} h\n{100 * v / tot:.1f}%", ha="center",
                    va="bottom", fontsize=7, color=INK2)
    ax.set_xticks(x, cats)
    ax.set_ylabel("hours of speech time")
    ax.set_ylim(0, ax.get_ylim()[1] * 1.15)
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper right")
    ax.set_title("Speech time by number of simultaneously active speakers")
    return _save(fig, path, "Shares are of each domain's speech union (RTTM FULL scope).")


def turn_merge_sensitivity(ts: pd.DataFrame, path: Path) -> Path:
    t = ts.copy()
    t = t[t["recording_id"] != "ALL"]
    t["domain"] = _domain(t)
    corp = ts[ts["recording_id"] == "ALL"].sort_values("merge_gap_sec")
    fig, (a1, a2) = _fig(8, 3.6, 1, 2)
    for d in DOMAINS:
        g = t[t["domain"] == d].groupby("merge_gap_sec")["num_turns"].sum()
        a1.plot(g.index, g.values, color=DOMAIN_COLOR[d], linewidth=2, marker="o", markersize=5,
                markeredgecolor=SURFACE, markeredgewidth=1.5, label=d)
        a1.text(g.index[-1], g.values[-1], f"  {g.values[-1]:,}", color=INK2, fontsize=8, va="center")
    raw = int(corp["num_segments"].iloc[0]) if len(corp) else 0
    a1.set_title(f"Turns after merging (raw segments: {raw:,})", fontsize=9, fontweight="normal", color=INK2)
    a1.set_xlabel("merge gap g (s): same-speaker segments merged when gap ≤ g")
    a1.set_ylabel("turns")
    a1.legend(loc="upper right")
    a1.set_ylim(0, None)
    a2.plot(corp["merge_gap_sec"], corp["median_turn_sec"], color=THIRD, linewidth=2, marker="o", markersize=5,
            markeredgecolor=SURFACE, markeredgewidth=1.5)
    for xg, yv in zip(corp["merge_gap_sec"], corp["median_turn_sec"]):
        a2.annotate(f"{yv:.2f} s", (xg, yv), xytext=(0, 7), textcoords="offset points", ha="center",
                     color=INK2, fontsize=8)
    a2.set_title("Median turn duration, whole corpus", fontsize=9, fontweight="normal", color=INK2)
    a2.set_xlabel("merge gap g (s): merged when gap ≤ g")
    a2.set_ylabel("median turn (s)")
    a2.set_ylim(0, corp["median_turn_sec"].max() * 1.25 if len(corp) else 1)
    a2.set_xlim(-0.04, corp["merge_gap_sec"].max() + 0.06 if len(corp) else 1)
    fig.suptitle("Turn statistics depend on the merge gap", x=0.01, ha="left", fontweight="bold", fontsize=11)
    return _save(fig, path, "Gap ≤ 0.0 s still merges the pieces a speaker's turn is cut into at every overlap boundary.")


def speaker_overlap_exposure(occ: pd.DataFrame, path: Path) -> Path:
    o = occ.copy()
    o["domain"] = _domain(o)
    fig, ax = _fig(7, 4.4)
    for d in DOMAINS:
        g = o[o["domain"] == d]
        ax.scatter(g["total_speech_sec"] / 60, 100 * g["overlap_ratio"], s=26, color=DOMAIN_COLOR[d],
                   edgecolor=SURFACE, linewidth=1, alpha=0.9, label=f"{d} ({len(g)})")
    ax.set_xscale("log")
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda x, _: f"{x:g}"))
    for thr, lab in ((5, "5%: mostly clean below"), (20, "20%: heavy above")):
        ax.axhline(thr, color=AXIS, linewidth=1)
        ax.text(ax.get_xlim()[0], thr, f" {lab}", color=MUTED, fontsize=7.5, va="bottom")
    ax.set_xlabel("total speech of the speaker occurrence (minutes, log scale)")
    ax.set_ylabel("share of the speaker's speech that is overlapped (%)")
    ax.legend(loc="upper right")
    ax.set_title("Per-speaker overlap exposure")
    return _save(fig, path)


def make_all(t, fig_dir: Path) -> dict[str, Path]:
    """t: measured.Tables."""
    with plt.rc_context(RC):
        out = {
            "recording_duration_distribution": recording_duration(t.recordings_base, fig_dir / "recording_duration_distribution.png"),
            "speaker_duration_distribution": speaker_duration(t.speaker_occurrences, fig_dir / "speaker_duration_distribution.png"),
            "speakers_per_recording": speakers_per_recording(t.speaker_occurrences, fig_dir / "speakers_per_recording.png"),
            "overlap_ratio_distribution": overlap_ratio(t.overlap_summary, fig_dir / "overlap_ratio_distribution.png"),
            "overlap_duration_distribution": overlap_duration(t.overlap_events, fig_dir / "overlap_duration_distribution.png"),
            "overlap_speaker_count_distribution": overlap_speaker_count(t.overlap_summary, fig_dir / "overlap_speaker_count_distribution.png"),
            "turn_merge_sensitivity": turn_merge_sensitivity(t.turn_sensitivity, fig_dir / "turn_merge_sensitivity.png"),
            "speaker_overlap_exposure": speaker_overlap_exposure(t.speaker_occurrences, fig_dir / "speaker_overlap_exposure.png"),
        }
    return out


__all__ = ["make_all", "natural_key"]
