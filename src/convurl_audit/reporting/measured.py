"""Measured findings (CLAUDE.md §22 A): whole-corpus numbers computed directly from stage tables."""
from __future__ import annotations

import json
import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..common import schemas as S
from ..common.ids import natural_key

MEAS_COLUMNS = ["finding_id", "category", "metric", "value", "unit", "scope", "source", "evidence_type", "note"]


@dataclass
class Tables:
    recordings_base: pd.DataFrame
    segments: pd.DataFrame
    annotation_flags: pd.DataFrame
    audio_qc_flags: pd.DataFrame
    annotation_summary: pd.DataFrame
    uem: pd.DataFrame
    overlap_events: pd.DataFrame
    overlap_summary: pd.DataFrame
    pairwise: pd.DataFrame
    speaker_occurrences: pd.DataFrame
    turns: pd.DataFrame
    turn_sensitivity: pd.DataFrame
    speaker_corpus_stats: pd.DataFrame


class _M:
    def __init__(self):
        self.rows: list[dict] = []

    def add(self, category, metric, value, unit, scope, source, note=""):
        if isinstance(value, (np.integer,)):
            value = int(value)
        elif isinstance(value, (np.floating, float)):
            value = float(value)
        self.rows.append({"category": category, "metric": metric, "value": value, "unit": unit, "scope": scope,
                          "source": source, "evidence_type": "MEASURED", "note": note})

    def frame(self) -> pd.DataFrame:
        df = pd.DataFrame(self.rows, columns=MEAS_COLUMNS[1:])
        df.insert(0, "finding_id", [f"MEAS-{i + 1:03d}" for i in range(len(df))])
        return df


OVERLAP_CELLS = tuple(f"{g}|{b}" for g in ("2spk", "3spk") for b in S.DURATION_BIN_LABELS)


def overlap_cell_event_counts(events: pd.DataFrame) -> dict[str, int]:
    """FULL-scope RTTM overlap events per speaker-count x duration-bin cell (2spk = max 2, 3spk = max >= 3)."""
    ev = events[events["scope"] == "FULL"] if "scope" in events.columns else events
    grp = ev["active_speaker_count"].map(lambda k: "2spk" if k == 2 else "3spk").astype(str)
    cnt = (grp + "|" + ev["duration_bin"].astype(str)).value_counts()
    return {c: int(cnt.get(c, 0)) for c in OVERLAP_CELLS}


def _r(x, nd=2):
    return None if x is None or (isinstance(x, float) and math.isnan(x)) else round(float(x), nd)


def measured_findings(t: Tables) -> pd.DataFrame:
    m = _M()
    rb = t.recordings_base
    src = "recordings (audio_qc/recordings_base)"
    # -------------------------------------------------------------- inventory / audio
    m.add("inventory", "num_recordings", len(rb), "recordings", "corpus", src)
    for d in ("politics", "scholar"):
        m.add("inventory", f"num_recordings_{d}", int((rb["domain"] == d).sum()), "recordings", d, src)
    for sp in S.SPLITS:
        m.add("inventory", f"num_recordings_{sp}", int((rb["split"] == sp).sum()), "recordings", sp, src)
    m.add("inventory", "num_recordings_without_split", int(rb["split"].isna().sum()), "recordings", "corpus", src)
    dur = rb["duration_sec"].astype(float)
    m.add("inventory", "total_audio_hours", _r(dur.sum() / 3600), "h", "corpus", src)
    m.add("inventory", "total_audio_sec", _r(dur.sum()), "s", "corpus", src)
    for d in ("politics", "scholar"):
        m.add("inventory", f"total_audio_hours_{d}", _r(dur[rb["domain"] == d].sum() / 3600), "h", d, src)
    m.add("inventory", "recording_duration_min_minutes", _r(dur.min() / 60), "min", "corpus", src)
    m.add("inventory", "recording_duration_median_minutes", _r(dur.median() / 60), "min", "corpus", src)
    m.add("inventory", "recording_duration_max_minutes", _r(dur.max() / 60), "min", "corpus", src,
          note=f"longest: {rb.loc[dur.idxmax(), 'recording_id']}" if len(rb) else "")
    m.add("audio", "sample_rates_hz", ",".join(str(int(x)) for x in sorted(rb["sample_rate"].dropna().unique())),
          "Hz", "corpus", src, note="8 kHz = telephone bandwidth (speech above 4 kHz is absent)")
    m.add("audio", "num_mono_recordings", int((rb["channels"] == 1).sum()), "recordings", "corpus", src)
    m.add("audio", "codecs", ",".join(sorted(rb["codec"].dropna().unique())), "", "corpus", src)
    m.add("audio", "num_zip_crc32_match", int(rb["zip_crc32_match"].fillna(False).astype(bool).sum()),
          "recordings", "corpus", src, note="WAV matches wav.zip member by size and CRC32")
    m.add("audio", "num_header_frames_match", int(rb["header_frames_match"].fillna(False).astype(bool).sum()),
          "recordings", "corpus", src)
    m.add("provenance", "num_transcripts", int(rb["transcript_path"].notna().sum()), "files", "corpus", src,
          note="no transcripts, README, licence or speaker metadata ship with the release")
    for st in S.QC_STATUS:
        m.add("audio", f"audio_qc_status_{st}", int((rb["audio_qc_status"] == st).sum()), "recordings", "corpus", src)
    aqf = t.audio_qc_flags
    for ft, n in sorted(aqf.groupby("flag_type").size().items()):
        m.add("audio", f"audio_qc_flag_{ft}", int(n), "flags", "corpus", "audio_qc_flags")

    # -------------------------------------------------------------- annotations
    seg = t.segments
    ssrc = "segments"
    valid = seg[seg["structurally_valid"]]
    m.add("annotations", "num_segments", len(seg), "segments", "corpus", ssrc)
    m.add("annotations", "num_structurally_invalid_segments", int((~seg["structurally_valid"]).sum()),
          "segments", "corpus", ssrc)
    sd = seg["duration_sec"].astype(float)
    m.add("annotations", "segment_duration_min_sec", _r(sd.min()), "s", "corpus", ssrc)
    m.add("annotations", "segment_duration_median_sec", _r(sd.median()), "s", "corpus", ssrc)
    m.add("annotations", "segment_duration_max_sec", _r(sd.max()), "s", "corpus", ssrc)
    m.add("annotations", "num_segments_lt_0.25s", int((seg["duration_cs"] < 25).sum()), "segments", "corpus", ssrc)
    m.add("annotations", "num_segments_le_0_or_negative", int((seg["duration_cs"] <= 0).sum()), "segments",
          "corpus", ssrc)
    grp = valid[valid["exact_dup_group_id"].notna()].drop_duplicates("exact_dup_group_id")
    m.add("annotations", "identical_interval_groups_2spk", int((grp["exact_dup_group_size"] == 2).sum()),
          "groups", "corpus", ssrc, note="cross-speaker overlap encoded as identical (start,dur) rows per speaker")
    m.add("annotations", "identical_interval_groups_3spk", int((grp["exact_dup_group_size"] == 3).sum()),
          "groups", "corpus", ssrc)
    m.add("annotations", "identical_interval_groups_4plus", int((grp["exact_dup_group_size"] >= 4).sum()),
          "groups", "corpus", ssrc)
    af = t.annotation_flags
    conv = af[af["flag_type"] == "IDENTICAL_INTERVAL_OVERLAP_CONVENTION"]
    partial = 0
    for d in conv["details"]:
        try:
            partial += int(json.loads(d).get("non_identical_overlapping_pairs", 0))
        except Exception:  # noqa: BLE001
            pass
    m.add("annotations", "partial_cross_speaker_overlaps", partial, "segment pairs", "corpus", "annotation_flags",
          note="0 = every cross-speaker overlap is an identical duplicated interval; staggered onsets not represented")
    for ft in S.FLAG_TYPES:
        g = af[af["flag_type"] == ft]
        if len(g):
            m.add("annotation_flags", f"flag_{ft}", len(g), "flags", "corpus", "annotation_flags",
                  note=", ".join(f"{k}:{v}" for k, v in sorted(g.groupby("severity").size().items())))
    asum = t.annotation_summary.merge(rb[["recording_id", "domain", "duration_sec"]], on="recording_id", how="left")
    beyond = asum["rttm_beyond_uem_sec"].fillna(0)
    m.add("annotations", "recordings_rttm_beyond_uem", int((beyond > 0).sum()), "recordings", "corpus",
          "annotation_recording_summary")
    for d in ("politics", "scholar"):
        g = asum[(asum["domain"] == d) & (beyond > 0)]["rttm_beyond_uem_sec"]
        if len(g):
            m.add("annotations", f"rttm_beyond_uem_range_sec_{d}", f"{_r(g.min())}-{_r(g.max())}", "s", d,
                  "annotation_recording_summary")
    gap = (asum["duration_sec"] - asum["uem_end_sec"])
    for d in ("politics", "scholar"):
        g = gap[asum["domain"] == d]
        m.add("annotations", f"uem_end_before_wav_end_range_sec_{d}", f"{_r(g.min())}-{_r(g.max())}", "s", d,
              "annotation_recording_summary + recordings")
    m.add("annotations", "uem_start_nonzero", int((t.uem["uem_start_cs"] != 0).sum()), "recordings", "corpus", "uem")
    tail = asum.sort_values("tail_unannotated_sec", ascending=False)
    for _, r in tail[tail["tail_unannotated_sec"] > 30].iterrows():
        m.add("annotations", f"unannotated_tail_sec[{r['recording_id']}]", _r(r["tail_unannotated_sec"]), "s",
              r["recording_id"], "annotation_recording_summary")
    for _, r in asum.sort_values("largest_internal_gap_sec", ascending=False).head(2).iterrows():
        m.add("annotations", f"largest_internal_gap_sec[{r['recording_id']}]", _r(r["largest_internal_gap_sec"]),
              "s", r["recording_id"], "annotation_recording_summary")

    # -------------------------------------------------------------- speakers
    occ = t.speaker_occurrences
    osrc = "speaker_occurrences"
    spk = occ.groupby("recording_id").size()
    m.add("speakers", "num_speaker_occurrences", len(occ), "speaker-recording pairs", "corpus", osrc,
          note="speaker labels are local per recording; cross-recording identity unknown")
    m.add("speakers", "speakers_per_recording_min", int(spk.min()), "speakers", "corpus", osrc)
    m.add("speakers", "speakers_per_recording_median", float(spk.median()), "speakers", "corpus", osrc)
    m.add("speakers", "speakers_per_recording_max", int(spk.max()), "speakers", "corpus", osrc,
          note=f"max in {spk.idxmax()}")
    m.add("speakers", "sum_per_speaker_speech_sec", _r(occ["total_speech_sec"].sum()), "s", "corpus", osrc,
          note="exceeds speech union because overlapped time counts once per speaker")
    ratio = occ["overlap_speech_cs"] / occ["total_speech_cs"]
    for name, mask in (("mostly_clean_lt5pct", ratio < 0.05), ("moderate_5_20pct", (ratio >= 0.05) & (ratio <= 0.20)),
                       ("heavy_gt20pct", ratio > 0.20), ("no_overlap", occ["overlap_speech_cs"] == 0)):
        m.add("speakers", f"speakers_exposure_{name}", int(mask.sum()), "speakers", "corpus", osrc)
    for thr in (60, 300, 600):
        m.add("speakers", f"speakers_clean_speech_ge_{thr}s", int((occ["clean_speech_sec"] >= thr).sum()),
              "speakers", "corpus", osrc)
    m.add("speakers", "speaker_total_speech_min_sec", _r(occ["total_speech_sec"].min()), "s", "corpus", osrc)
    m.add("speakers", "speaker_total_speech_median_sec", _r(occ["total_speech_sec"].median()), "s", "corpus", osrc)
    m.add("speakers", "speaker_total_speech_max_sec", _r(occ["total_speech_sec"].max()), "s", "corpus", osrc)
    dom = occ[occ["dominance_rank"] == 1]
    m.add("speakers", "dominant_speaker_share_median", _r(dom["speech_share"].median(), 4), "share", "corpus", osrc)
    m.add("speakers", "dominant_speaker_share_max", _r(dom["speech_share"].max(), 4), "share", "corpus", osrc)
    s1 = occ[occ["speaker_local_id"] == "speaker_1"]
    m.add("speakers", "recordings_speaker_1_not_dominant", int((s1["dominance_rank"] != 1).sum()), "recordings",
          "corpus", osrc, note="speaker_1 is not reliably the dominant speaker")
    ratios = occ.groupby("recording_id")["total_speech_sec"].agg(lambda x: x.max() / x.min())
    m.add("speakers", "max_to_min_speaker_speech_ratio_median", _r(ratios.median()), "ratio", "corpus", osrc,
          note="within-recording speaker imbalance")

    # -------------------------------------------------------------- turns
    ts = t.turn_sensitivity
    corp = ts[ts["recording_id"] == "ALL"].sort_values("merge_gap_sec")
    for _, r in corp.iterrows():
        g = f"{float(r['merge_gap_sec']):g}s"
        rule = f"same-speaker segments merged when gap <= {float(r['merge_gap_sec']):g} s"
        m.add("turns", f"num_turns_merge_gap_{g}", int(r["num_turns"]), "turns", "corpus", "turn_sensitivity",
              note=f"from {int(r['num_segments'])} raw RTTM segments; {rule}")
        m.add("turns", f"median_turn_sec_merge_gap_{g}", _r(r["median_turn_sec"]), "s", "corpus", "turn_sensitivity",
              note=rule)
        m.add("turns", f"short_turns_lt1s_merge_gap_{g}", int(r["short_turns"]), "turns", "corpus", "turn_sensitivity",
              note=rule)
    if len(corp) >= 2:
        n0, n1 = int(corp.iloc[0]["num_turns"]), int(corp.iloc[-1]["num_turns"])
        m.add("turns", "turn_count_drop_gap0_to_max_gap_pct", _r(100 * (n0 - n1) / n0, 1), "%", "corpus",
              "turn_sensitivity", note="turn statistics depend strongly on the merge gap g (merged when gap <= g; key finding)")

    # -------------------------------------------------------------- overlap
    osum = t.overlap_summary
    for scope in S.SCOPE:
        g = osum[osum["scope"] == scope]
        if not len(g):
            continue
        union = g["speech_union_cs"].sum() / 100
        ov = g["overlap_cs"].sum() / 100
        m.add("overlap", f"speech_union_sec_{scope}", _r(union), "s", scope, "overlap_recording_summary")
        m.add("overlap", f"overlap_sec_{scope}", _r(ov), "s", scope, "overlap_recording_summary")
        m.add("overlap", f"overlap_pct_of_speech_{scope}", _r(100 * ov / union), "%", scope, "overlap_recording_summary")
        m.add("overlap", f"overlap_pct_of_recording_{scope}",
              _r(100 * ov / g["recording_duration_sec"].sum()), "%", scope, "overlap_recording_summary")
        for k in ("2spk", "3spk", "4plus"):
            m.add("overlap", f"overlap_{k}_sec_{scope}", _r(g[f"overlap_{k}_sec"].sum()), "s", scope,
                  "overlap_recording_summary")
        m.add("overlap", f"num_overlap_events_{scope}", int(g["num_overlap_events"].sum()), "events", scope,
              "overlap_recording_summary")
    full = osum[osum["scope"] == "FULL"]
    ev = t.overlap_events[t.overlap_events["scope"] == "FULL"]
    m.add("overlap", "max_simultaneous_speakers", int(ev["active_speaker_count"].max()) if len(ev) else 0,
          "speakers", "FULL", "overlap_events")
    m.add("overlap", "overlap_event_mean_sec", _r(ev["duration_sec"].mean()), "s", "FULL", "overlap_events")
    m.add("overlap", "overlap_event_median_sec", _r(ev["duration_sec"].median()), "s", "FULL", "overlap_events")
    m.add("overlap", "overlap_event_max_sec", _r(ev["duration_sec"].max()), "s", "FULL", "overlap_events")
    for lab in S.DURATION_BIN_LABELS:
        m.add("overlap", f"overlap_events_bin_{lab}", int((ev["duration_bin"] == lab).sum()), "events", "FULL",
              "overlap_events")
    for k in (2, 3):
        m.add("overlap", f"overlap_events_{k}spk_max", int((ev["active_speaker_count"] == k).sum()), "events",
              "FULL", "overlap_events", note="events whose maximum active speaker count is k")
    rr = full.sort_values(["overlap_ratio_speech", "recording_id"])
    if len(rr):
        lo, hi = rr.iloc[0], rr.iloc[-1]
        m.add("overlap", "per_recording_overlap_pct_min", _r(100 * lo["overlap_ratio_speech"]), "%",
              lo["recording_id"], "overlap_recording_summary")
        m.add("overlap", "per_recording_overlap_pct_max", _r(100 * hi["overlap_ratio_speech"]), "%",
              hi["recording_id"], "overlap_recording_summary")
        m.add("overlap", "per_recording_overlap_pct_median", _r(100 * full["overlap_ratio_speech"].median()), "%",
              "FULL", "overlap_recording_summary")
    pw = t.pairwise[t.pairwise["scope"] == "FULL"]
    pw = pw[pw["overlap_cs"] > 0]
    possible = int(sum(n * (n - 1) // 2 for n in spk))
    m.add("overlap", "speaker_pairs_with_overlap", len(pw), "pairs", "FULL", "pairwise_overlap",
          note=f"of {possible} possible within-recording speaker pairs")
    if len(pw):
        top = pw.sort_values(["overlap_cs", "recording_id"], ascending=[False, True]).iloc[0]
        m.add("overlap", "top_pair_overlap_sec", _r(top["overlap_sec"]), "s", top["recording_id"], "pairwise_overlap",
              note=f"{top['speaker_a']} <-> {top['speaker_b']}")
        share = pw.groupby("recording_id")["overlap_cs"].agg(lambda x: x.max() / x.sum())
        m.add("overlap", "top_pair_share_of_recording_pair_overlap_median", _r(share.median(), 4), "share", "FULL",
              "pairwise_overlap", note="how concentrated overlap is in one speaker pair per recording")
    # appended last so earlier finding_ids stay stable; empty cells matter for the overlap-validation strata
    for cell, n in overlap_cell_event_counts(t.overlap_events).items():
        m.add("overlap", f"overlap_events_cell_{cell}", n, "events", "FULL", "overlap_events",
              note="speaker count = event maximum; empty cell: no RTTM events, so no review items can come from it"
              if n == 0 else "speaker count = event maximum")
    return m.frame()


def get(df: pd.DataFrame, metric: str):
    """Value of a measured metric (helper for reports/tests)."""
    v = df.loc[df["metric"] == metric, "value"]
    return None if v.empty else v.iloc[0]


def sorted_ids(ids) -> list[str]:
    return sorted(ids, key=natural_key)
