"""Markdown reports: audit_summary.md and research_readiness.md.

Every number is pulled from measured_findings / observed_findings and cited by finding_id so the
report is traceable. Evidence tags: [MEASURED], [OBSERVED], [INFERRED] (CLAUDE.md §22).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import pandas as pd

from ..common import schemas as S
from . import measured as M


@dataclass
class Context:
    meas: pd.DataFrame
    obs: pd.DataFrame
    agr: pd.DataFrame
    findings: pd.DataFrame
    status: str
    queue_sizes: dict | None
    tables: M.Tables
    recordings: pd.DataFrame


class _V:
    """Lookup helper: v('metric') -> formatted value; f('metric') -> finding id."""

    def __init__(self, meas: pd.DataFrame):
        self.m = meas.set_index("metric")

    def raw(self, metric):
        return self.m.loc[metric, "value"] if metric in self.m.index else None

    def __call__(self, metric, fmt="{:,}"):
        v = self.raw(metric)
        if v is None:
            return "n/a"
        if isinstance(v, str):
            return v
        if isinstance(v, float) and v.is_integer() and "{:,}" == fmt:
            v = int(v)
        return fmt.format(v)

    def f(self, *metrics):
        ids = [self.m.loc[x, "finding_id"] for x in metrics if x in self.m.index]
        return ", ".join(ids)

    def scope(self, metric):
        return self.m.loc[metric, "scope"] if metric in self.m.index else "n/a"


def _pct(x):
    return "n/a" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{100 * x:.1f}%"


def _obs_row(obs: pd.DataFrame, category: str, metric: str, group: str | None = None):
    g = obs[(obs["category"] == category) & (obs["metric"] == metric)]
    if group is not None:
        g = g[g["group"] == group]
    return None if g.empty else g.iloc[0]


def _md(x) -> str:
    """Escape table-breaking pipes (overlap strata look like '2spk|1.00-2.00')."""
    return str(x).replace("|", "\\|")


def _ci(r) -> str:
    if r is None or r["n"] == 0 or pd.isna(r["value"]):
        return "no decided answers yet"
    lo = "" if pd.isna(r["ci_low"]) else f" (95% CI {_pct(r['ci_low'])}-{_pct(r['ci_high'])})"
    return f"{_pct(r['value'])}{lo}, n={int(r['n'])} [{r['finding_id']}]"


def _banner(ctx: Context) -> list[str]:
    if ctx.status == "SIMULATED":
        return ["", "> **SIMULATED REVIEW DATA - DEMO ONLY.** Section B and every OBSERVED number below come from "
                "synthetic review answers written to test the pipeline. They say nothing about CONVURL.", ""]
    return []


def _queue_line(ctx: Context) -> str:
    if not ctx.queue_sizes:
        return ("Review queues have not been generated in this run yet (they are promoted to the handoff "
                "after the Audit Engineer's H2 sanity listen).")
    parts = ", ".join(f"{q} {n}" for q, n in sorted(ctx.queue_sizes.items()))
    return f"Queue sizes (items): {parts}."


def human_section(ctx: Context) -> list[str]:
    L = []
    obs = ctx.obs
    if ctx.status == "NO_REVIEWS":
        L += ["**Pending - human review not yet done.** No review records have been imported, so no "
              "observed finding exists yet.", "", _queue_line(ctx),
              "Once `review_data/*.jsonl` files are in place, rerun `review_import,reporting`."]
        return L
    pr = ctx.findings[ctx.findings["reviewer_id"] == "perceptual_reviewer"]
    L += [f"Imported review rows: {len(ctx.findings)} ({len(pr)} Perceptual Reviewer, "
          f"{len(ctx.findings) - len(pr)} Audit Engineer double-review). {_queue_line(ctx)}", ""]
    L += ["**B1. Annotation correctness (deep audit)** [OBSERVED]", ""]
    L.append(f"- Headline error rate (random speech-time controls only): "
             f"{_ci(_obs_row(obs, 'annotation_error_headline', 'error_rate_any'))}")
    L.append(f"- Same, excluding minor boundary errors: "
             f"{_ci(_obs_row(obs, 'annotation_error_headline', 'error_rate_major'))}")
    L.append(f"- All deep-audit controls: {_ci(_obs_row(obs, 'annotation_error_controls', 'error_rate_any'))}")
    L.append(f"- Inclusion-probability-weighted estimate (secondary, indicative): "
             f"{_ci(_obs_row(obs, 'annotation_error_weighted', 'error_rate_any_ipw'))}")
    st = obs[(obs["category"] == "annotation_error_by_stratum") & (obs["metric"] == "error_rate_any")]
    if len(st):
        L += ["", "| stratum | error rate | 95% CI | n | id |", "|---|---|---|---|---|"]
        for _, r in st.iterrows():
            L.append(f"| {_md(r['group'])} | {_pct(r['value'])} | {_pct(r['ci_low'])}-{_pct(r['ci_high'])} | "
                     f"{int(r['n'])} | {r['finding_id']} |")
        L += ["", "Per-stratum rates for targeted strata are NOT corpus error rates (targeted strata are "
              "deliberately over-sampled)."]
    L += ["", "**B2. Overlap perceptual validation** [OBSERVED]", ""]
    ov = obs[obs["category"].isin(["overlap_validation", "overlap_validation_controls"])
             & obs["metric"].isin(["overlap_confirmed_rate", "overlap_heard_rate"])]
    if len(ov):
        L += ["| cell | metric | rate | 95% CI | n | id |", "|---|---|---|---|---|---|"]
        empty = []
        for _, r in ov.iterrows():
            if int(r["n"]) == 0:  # never show a rate on 0 items
                L.append(f"| {_md(r['group'])} | {r['metric']} | no items | - | 0 | {r['finding_id']} |")
                empty.append(f"- {_md(r['group'])} [{r['finding_id']}]: {r['note']}")
                continue
            L.append(f"| {_md(r['group'])} | {r['metric']} | {_pct(r['value'])} | {_pct(r['ci_low'])}-"
                     f"{_pct(r['ci_high'])} | {int(r['n'])} | {r['finding_id']} |")
        L += ["", "Each item is counted in the cell its event falls in (items borrowed for a thin cell stay in "
              "their own bin)."] + (["Cells without items:"] + empty if empty else [])
    else:
        L.append("No overlap-validation answers yet.")
    L += ["", "**B3. Recording conditions and language (quick scan, clip level)** [OBSERVED]", ""]
    for fld in ("audio_quality", "language_condition", "background"):
        g = obs[(obs["category"] == f"quick_scan_{fld}") & (obs["group"] == "ALL") & (obs["value"] > 0)]
        if len(g):
            L.append(f"- {fld}: " + ", ".join(f"{r['metric'][6:]} {_pct(r['value'])}" for _, r in g.iterrows())
                     + f" (n={int(g.iloc[0]['n'])} clips)")
    L += ["", "**B4. Inter-reviewer agreement (blind double review)** [OBSERVED]", ""]
    L += ["| metric | variant | n | % agreement | kappa (95% CI) | status |", "|---|---|---|---|---|---|"]
    for _, r in ctx.agr.iterrows():
        k = "n/a" if pd.isna(r["kappa"]) else f"{r['kappa']:.2f} ({r['kappa_ci_low']:.2f}-{r['kappa_ci_high']:.2f})"
        L.append(f"| {r['metric']} | {r['variant']} | {int(r['n_pairs'])} | {_pct(r['percent_agreement'])} | {k} | "
                 f"{r['status']} |")
    return L


def audit_summary(ctx: Context) -> str:
    v = _V(ctx.meas)
    L = ["# CONVURL audit summary", ""]
    L += [f"Human-evidence status: **{ctx.status}**. Evidence types are kept separate (CLAUDE.md §22): "
          "A = measured on 100% of the data, B = observed by reviewers in a sample, C = inferred."]
    L += _banner(ctx)
    L += ["", "## A. Measured findings (whole corpus)", ""]
    L += ["### A1. Inventory, audio and provenance", "",
          f"- {v('num_recordings')} recordings ({v('num_recordings_politics')} politics, {v('num_recordings_scholar')} "
          f"scholar), {v('total_audio_hours')} h of audio; splits train {v('num_recordings_train')} / dev "
          f"{v('num_recordings_dev')} / test {v('num_recordings_test')} [{v.f('num_recordings', 'total_audio_hours', 'num_recordings_train')}].",
          f"- Durations {v('recording_duration_min_minutes')}-{v('recording_duration_max_minutes')} min "
          f"(median {v('recording_duration_median_minutes')}) [{v.f('recording_duration_max_minutes')}].",
          f"- Audio: {v('sample_rates_hz')} Hz, {v('num_mono_recordings')} mono, codec {v('codecs')}; "
          f"{v('num_zip_crc32_match')} of {v('num_recordings')} WAVs match `wav.zip` by CRC32; "
          f"audio QC PASS {v('audio_qc_status_PASS')}, WARN {v('audio_qc_status_WARN')}, FAIL {v('audio_qc_status_FAIL')} "
          f"[{v.f('sample_rates_hz', 'num_zip_crc32_match', 'audio_qc_status_PASS')}].",
          f"- Provenance gaps: {v('num_transcripts')} transcripts; no README, licence or speaker metadata; the "
          f"`Speaker Profiles/` folder is empty and the original top-level `CONVURL.zip` is missing "
          f"[{v.f('num_transcripts')}].", ""]
    L += ["### A2. Annotation structure", "",
          f"- {v('num_segments')} RTTM segments, {v('num_structurally_invalid_segments')} structurally invalid; "
          f"durations {v('segment_duration_min_sec')}-{v('segment_duration_max_sec')} s (median "
          f"{v('segment_duration_median_sec')} s); {v('num_segments_lt_0.25s')} shorter than 0.25 s "
          f"[{v.f('num_segments', 'segment_duration_median_sec', 'num_segments_lt_0.25s')}].",
          f"- Overlap convention: every cross-speaker overlap is an identical interval duplicated per speaker - "
          f"{v('identical_interval_groups_2spk')} pairs + {v('identical_interval_groups_3spk')} triplets, "
          f"{v('partial_cross_speaker_overlaps')} partial overlaps. A speaker's turn is cut at every overlap "
          f"boundary and staggered onsets/offsets are not represented "
          f"[{v.f('identical_interval_groups_2spk', 'identical_interval_groups_3spk', 'partial_cross_speaker_overlaps')}].",
          f"- RTTM extends past the UEM end in {v('recordings_rttm_beyond_uem')} recordings (politics "
          f"{v('rttm_beyond_uem_range_sec_politics')} s, scholar {v('rttm_beyond_uem_range_sec_scholar')} s); the UEM "
          f"ends {v('uem_end_before_wav_end_range_sec_scholar')} s before the WAV end in scholar recordings "
          f"[{v.f('recordings_rttm_beyond_uem', 'rttm_beyond_uem_range_sec_politics', 'rttm_beyond_uem_range_sec_scholar', 'uem_end_before_wav_end_range_sec_scholar')}].",
          ]
    tails = ctx.meas[ctx.meas["metric"].str.startswith("unannotated_tail_sec[")]
    gaps = ctx.meas[ctx.meas["metric"].str.startswith("largest_internal_gap_sec[")]
    if len(tails):
        L.append("- Unannotated audio: " + ", ".join(f"{r['scope']} tail {r['value']} s" for _, r in tails.iterrows())
                 + "; largest internal gaps " + ", ".join(f"{r['scope']} {r['value']} s" for _, r in gaps.iterrows())
                 + f" [{', '.join(tails['finding_id'].tolist() + gaps['finding_id'].tolist())}].")
    fl = ctx.meas[ctx.meas["category"] == "annotation_flags"]
    L.append("- Structural flags (different-speaker overlap is not a flag): "
             + ", ".join(f"{r['metric'][5:]} {r['value']}" for _, r in fl.iterrows())
             + f" [{', '.join(fl['finding_id'])}].")
    L += ["", "### A3. Speakers", "",
          f"- {v('num_speaker_occurrences')} speaker occurrences (labels are local to each recording); "
          f"{v('speakers_per_recording_min')}-{v('speakers_per_recording_max')} per recording (median "
          f"{v('speakers_per_recording_median')}) [{v.f('num_speaker_occurrences', 'speakers_per_recording_max')}].",
          f"- Overlap exposure: {v('speakers_exposure_mostly_clean_lt5pct')} mostly clean (<5% overlapped), "
          f"{v('speakers_exposure_moderate_5_20pct')} moderate, {v('speakers_exposure_heavy_gt20pct')} heavy (>20%); "
          f"{v('speakers_exposure_no_overlap')} never overlap [{v.f('speakers_exposure_mostly_clean_lt5pct', 'speakers_exposure_heavy_gt20pct')}].",
          f"- Imbalance: dominant speaker holds a median {v('dominant_speaker_share_median')} of a recording's speech "
          f"(max {v('dominant_speaker_share_max')}); median max/min speaker-speech ratio "
          f"{v('max_to_min_speaker_speech_ratio_median')}; `speaker_1` is not the dominant speaker in "
          f"{v('recordings_speaker_1_not_dominant')} recordings "
          f"[{v.f('dominant_speaker_share_median', 'max_to_min_speaker_speech_ratio_median', 'recordings_speaker_1_not_dominant')}].",
          "", "### A4. Turns (merge-gap dependence is a key finding)", "",
          "Same-speaker segments are merged into a turn when the gap between them is ≤ g (inclusive: "
          "many gaps are exactly 0.10 s, 0.25 s or 0.50 s, so `<` would give different counts).", "",
          "| merged when gap ≤ g | turns | median turn (s) | turns < 1 s |", "|---|---|---|---|"]
    for _, r in ctx.tables.turn_sensitivity[ctx.tables.turn_sensitivity["recording_id"] == "ALL"].sort_values(
            "merge_gap_sec").iterrows():
        L.append(f"| g = {r['merge_gap_sec']:g} s | {int(r['num_turns']):,} | {r['median_turn_sec']:.2f} | {int(r['short_turns'])} |")
    L += ["", f"Raw segments: {v('num_segments')}. Turn count falls by {v('turn_count_drop_gap0_to_max_gap_pct')}% "
          f"between the smallest and largest gap [{v.f('turn_count_drop_gap0_to_max_gap_pct')}].", ""]
    L += ["### A5. Overlap (exact, from RTTM)", "",
          f"- Speech union {v('speech_union_sec_FULL')} s; overlap {v('overlap_sec_FULL')} s = "
          f"{v('overlap_pct_of_speech_FULL')}% of speech ({v('overlap_pct_of_recording_FULL')}% of audio) "
          f"[{v.f('speech_union_sec_FULL', 'overlap_sec_FULL', 'overlap_pct_of_speech_FULL')}]. UEM scope: "
          f"{v('overlap_pct_of_speech_UEM')}% [{v.f('overlap_pct_of_speech_UEM')}].",
          f"- 2-speaker {v('overlap_2spk_sec_FULL')} s, 3-speaker {v('overlap_3spk_sec_FULL')} s, 4+ "
          f"{v('overlap_4plus_sec_FULL')} s; never more than {v('max_simultaneous_speakers')} simultaneous speakers "
          f"[{v.f('overlap_3spk_sec_FULL', 'max_simultaneous_speakers')}].",
          f"- {v('num_overlap_events_FULL')} overlap events, median {v('overlap_event_median_sec')} s, max "
          f"{v('overlap_event_max_sec')} s; by duration: "
          + ", ".join(f"{lab} s: {v('overlap_events_bin_' + lab)}" for lab in S.DURATION_BIN_LABELS)
          + f" [{v.f('num_overlap_events_FULL', 'overlap_events_bin_>=5.00')}].",
          f"- Per recording {v('per_recording_overlap_pct_min')}% ({v.scope('per_recording_overlap_pct_min')}) to "
          f"{v('per_recording_overlap_pct_max')}% ({v.scope('per_recording_overlap_pct_max')}) "
          f"[{v.f('per_recording_overlap_pct_min', 'per_recording_overlap_pct_max')}].",
          f"- {v('speaker_pairs_with_overlap')} speaker pairs overlap at all; in the median recording the top pair "
          f"holds {v('top_pair_share_of_recording_pair_overlap_median')} of pairwise overlap "
          f"[{v.f('speaker_pairs_with_overlap', 'top_pair_share_of_recording_pair_overlap_median')}].",
          "", "Figures: `outputs/figures/*.png`. Full numbers: `measured_findings.csv`; tables: `outputs/tables/`.",
          "", "## B. Human-observed findings (sampled audio)", ""]
    L += _banner(ctx)
    L += human_section(ctx)
    L += ["", "## C. Inferred limitations", "",
          "Interpretations, not whole-corpus measurements. Each names the evidence it rests on.", ""]
    L += [f"{i}. {line}" for i, line in enumerate(inferred(ctx, v), start=1)]
    return "\n".join(L) + "\n"


def inferred(ctx: Context, v: _V) -> list[str]:
    pending = ctx.status == "NO_REVIEWS"
    long_ev = v.raw("overlap_events_bin_>=5.00") or 0
    n_ev = v.raw("num_overlap_events_FULL") or 1
    out = [
        f"**INFERRED** - CONVURL cannot supervise or evaluate staggered overlap onsets/offsets: every overlap is "
        f"an identical duplicated interval. Evidence: {v.f('partial_cross_speaker_overlaps', 'identical_interval_groups_2spk')}"
        + ("" if pending else "; overlap validation answers in section B2") + ".",
        f"**INFERRED** - Multi-party overlap is under-represented: 3-speaker overlap is {v('overlap_3spk_sec_FULL')} s and "
        f"there is no 4+ overlap. Evidence: {v.f('overlap_3spk_sec_FULL', 'overlap_4plus_sec_FULL', 'max_simultaneous_speakers')}.",
        f"**INFERRED** - Long overlap is a minority: {long_ev} of {n_ev} events ({100 * long_ev / n_ev:.1f}%) last >= 5 s. "
        f"Whether this reflects the conversations or the annotation style needs listening "
        f"({'pending' if pending else 'see B2'}). Evidence: {v.f('overlap_events_bin_>=5.00', 'num_overlap_events_FULL')}.",
        f"**INFERRED** - Overlap density varies roughly {v('per_recording_overlap_pct_min')}%-{v('per_recording_overlap_pct_max')}% "
        f"between recordings, so small dev/test splits (3/4 recordings) give high-variance overlap metrics. "
        f"Evidence: {v.f('per_recording_overlap_pct_min', 'per_recording_overlap_pct_max', 'num_recordings_dev', 'num_recordings_test')}.",
        f"**INFERRED** - Turn-level statistics are definition-dependent (turn count changes by "
        f"{v('turn_count_drop_gap0_to_max_gap_pct')}% across merge gaps); any reported turn statistic must state its rule (merged when gap ≤ g). "
        f"Evidence: {v.f('turn_count_drop_gap0_to_max_gap_pct')}.",
        f"**INFERRED** - Speaker-disjoint evaluation cannot be verified: speaker labels are local per recording and no "
        f"speaker metadata exists, so the same person may appear in train and test (leakage risk unmeasured). "
        f"Evidence: {v.f('num_speaker_occurrences', 'num_transcripts')}.",
        f"**INFERRED** - 8 kHz telephone bandwidth limits transfer to wideband (16 kHz) models and recordings. "
        f"Evidence: {v.f('sample_rates_hz')}.",
        f"**INFERRED** - Without transcripts CONVURL supports diarization only, not ASR or speaker-attributed ASR. "
        f"Evidence: {v.f('num_transcripts')}.",
        f"**INFERRED** - Scores depend on the scoring region: RTTM runs past the UEM in "
        f"{v('recordings_rttm_beyond_uem')} recordings and some audio is unannotated; FULL vs UEM scope must be fixed "
        f"before comparing systems. Evidence: {v.f('recordings_rttm_beyond_uem', 'overlap_pct_of_speech_UEM')}.",
        f"**INFERRED** - Domain coverage is narrow: only two source domains (recording IDs `politics(N)` and `scholar(N)`). "
        f"Evidence: {v.f('num_recordings_politics', 'num_recordings_scholar')}.",
        "**INFERRED** - Provenance and licensing are unclear (no README/licence, original archive missing); "
        f"redistribution or extension terms are unknown. Evidence: {v.f('num_transcripts')}; CLAUDE.md §0.",
    ]
    if pending:
        out.append("**INFERRED (pending)** - Annotation reliability cannot be characterised yet: human review has "
                   "not been done.")
    else:
        h = _obs_row(ctx.obs, "annotation_error_headline", "error_rate_any")
        out.append(f"**INFERRED** - Sampled annotation reliability: headline error rate {_ci(h)}; extrapolation to "
                   f"the corpus assumes the random controls are representative.")
    return out


# --------------------------------------------------------------------------------------------
# research readiness
# --------------------------------------------------------------------------------------------


def research_readiness(ctx: Context) -> str:
    v = _V(ctx.meas)
    pending = ctx.status == "NO_REVIEWS"
    P = "[OBSERVED - pending: human review not yet done]"
    h = _obs_row(ctx.obs, "annotation_error_headline", "error_rate_any")
    rel = P if pending else f"headline sampled error rate {_ci(h)} [OBSERVED]"
    cs = _obs_row(ctx.obs, "quick_scan_language_condition", "share_URDU_ENGLISH_MIXED", "ALL")
    codeswitch = P if pending else f"Urdu-English mixed in {_ci(cs)} of quick-scan clips [OBSERVED]"
    ov_conf = ctx.obs[(ctx.obs["category"] == "overlap_validation") & (ctx.obs["metric"] == "overlap_confirmed_rate")]
    ovtxt = P if pending or ov_conf.empty else (
        "overlap confirmed by ear: " + "; ".join(
            f"{r['group']} " + (f"{_pct(r['value'])} (n={int(r['n'])})" if int(r["n"]) else "no items (n=0)")
            for _, r in ov_conf.iterrows()) + " [OBSERVED]")
    occ = ctx.tables.speaker_occurrences
    entangled = occ.sort_values("overlap_ratio", ascending=False).head(3)
    ent = ", ".join(f"{r.recording_id}/{r.speaker_local_id} {100 * r.overlap_ratio:.0f}%" for r in entangled.itertuples())
    L = ["# CONVURL research readiness", "",
         f"Human-evidence status: **{ctx.status}**. Tags: [MEASURED id] whole-corpus number, [OBSERVED] sampled "
         "human judgement, [INFERRED] interpretation."]
    L += _banner(ctx)
    L += ["", "## 1. Diarization readiness", "",
          f"- **Enough speakers and recordings?** {v('num_recordings')} recordings, {v('total_audio_hours')} h, "
          f"{v('num_speaker_occurrences')} local speaker occurrences ({v('speakers_per_recording_min')}-"
          f"{v('speakers_per_recording_max')} per recording). Adequate for fine-tuning/evaluation, small for training "
          f"from scratch [MEASURED {v.f('num_recordings', 'total_audio_hours', 'num_speaker_occurrences')}] [INFERRED].",
          f"- **How balanced is speaker exposure?** Dominant speaker median share {v('dominant_speaker_share_median')}, "
          f"median max/min ratio {v('max_to_min_speaker_speech_ratio_median')}; per-speaker speech "
          f"{v('speaker_total_speech_min_sec')}-{v('speaker_total_speech_max_sec')} s (median "
          f"{v('speaker_total_speech_median_sec')} s) [MEASURED {v.f('dominant_speaker_share_median', 'max_to_min_speaker_speech_ratio_median', 'speaker_total_speech_median_sec')}].",
          f"- **How common are short turns?** {v('short_turns_lt1s_merge_gap_0s')} of {v('num_turns_merge_gap_0s')} "
          f"turns < 1 s when merged at gap ≤ 0 s, {v('short_turns_lt1s_merge_gap_0.5s')} of {v('num_turns_merge_gap_0.5s')} "
          f"at gap ≤ 0.5 s; "
          f"{v('num_segments_lt_0.25s')} segments < 0.25 s [MEASURED {v.f('short_turns_lt1s_merge_gap_0s', 'short_turns_lt1s_merge_gap_0.5s', 'num_segments_lt_0.25s')}].",
          f"- **How much overlap?** {v('overlap_pct_of_speech_FULL')}% of speech ({v('overlap_sec_FULL')} s), "
          f"per recording {v('per_recording_overlap_pct_min')}-{v('per_recording_overlap_pct_max')}% "
          f"[MEASURED {v.f('overlap_pct_of_speech_FULL', 'per_recording_overlap_pct_min', 'per_recording_overlap_pct_max')}].",
          f"- **How much 3+ speaker overlap?** {v('overlap_3spk_sec_FULL')} s 3-speaker, {v('overlap_4plus_sec_FULL')} s "
          f"4+; max {v('max_simultaneous_speakers')} simultaneous [MEASURED {v.f('overlap_3spk_sec_FULL', 'max_simultaneous_speakers')}].",
          f"- **How reliable are annotations in sampled regions?** {rel}. Overlap: {ovtxt}. Structural caveat: overlap "
          f"is encoded as identical duplicated intervals, so onset/offset staggering is absent "
          f"[MEASURED {v.f('partial_cross_speaker_overlaps')}].",
          "", "## 2. Transcription readiness", "",
          f"- **Do usable transcripts exist?** No - {v('num_transcripts')} transcript files "
          f"[MEASURED {v.f('num_transcripts')}].",
          "- **Speaker-attributed? Time-aligned? Overlap represented?** Not applicable: no transcripts exist. Only "
          "speaker-time RTTM is available; it is time-aligned to 0.01 s and represents overlap only as identical "
          f"intervals [MEASURED {v.f('partial_cross_speaker_overlaps')}].",
          f"- **Is code-switching common enough to need explicit handling?** {codeswitch}.",
          f"- Audio is {v('sample_rates_hz')} Hz telephone bandwidth, which constrains ASR model choice "
          f"[MEASURED {v.f('sample_rates_hz')}] [INFERRED].",
          "", "## 3. Unlearning / privacy readiness", "",
          f"- **Can speaker occurrences be traced precisely?** Yes within a recording: every segment, merged turn and "
          f"overlap event has exact centisecond boundaries and a local speaker label (`outputs/tables/segments.parquet`, "
          f"`turns.parquet`, `speaker_occurrences.parquet`) [MEASURED {v.f('num_segments', 'num_speaker_occurrences')}].",
          f"- **Enough exposure for speaker-level forgetting?** {v('speakers_clean_speech_ge_300s')} occurrences have "
          f">= 5 min clean speech, {v('speakers_clean_speech_ge_600s')} have >= 10 min "
          f"[MEASURED {v.f('speakers_clean_speech_ge_300s', 'speakers_clean_speech_ge_600s')}].",
          f"- **Clean vs overlapped exposure?** {v('speakers_exposure_mostly_clean_lt5pct')} mostly clean, "
          f"{v('speakers_exposure_moderate_5_20pct')} moderate, {v('speakers_exposure_heavy_gt20pct')} heavy - enough to "
          f"form clean / moderate / heavy forget-set candidates [MEASURED {v.f('speakers_exposure_mostly_clean_lt5pct', 'speakers_exposure_moderate_5_20pct', 'speakers_exposure_heavy_gt20pct')}].",
          f"- **Which speakers are heavily entangled?** Highest overlap ratios (`speaker_occurrences.parquet`, MEASURED): {ent}; {v('speaker_pairs_with_overlap')} "
          f"overlapping speaker pairs (`pairwise_overlap.parquet`) [MEASURED {v.f('speaker_pairs_with_overlap')}].",
          "- **Candidate repeated speakers across recordings?** Unknown - labels are local and the optional recurrence "
          "module (speaker embeddings, H7) has not been run; identity fields stay null [INFERRED].",
          "- **Would forget/retain sets risk speaker leakage?** Yes, unmeasured: the same person may appear under "
          "different local labels in different recordings or splits; this must be resolved before any forgetting "
          "experiment [INFERRED].",
          "", "## 4. Dataset-extension readiness", "",
          f"- **Under-represented conditions?** Two domains only ({v('num_recordings_politics')} politics, "
          f"{v('num_recordings_scholar')} scholar), all 8 kHz [MEASURED {v.f('num_recordings_politics', 'sample_rates_hz')}]. "
          f"Recording conditions: {P if pending else 'see audit_summary B3 [OBSERVED]'}.",
          f"- **Is long overlap rare?** {v('overlap_events_bin_>=5.00')} of {v('num_overlap_events_FULL')} events >= 5 s "
          f"[MEASURED {v.f('overlap_events_bin_>=5.00')}].",
          f"- **Is 3+ speaker overlap rare?** Yes [INFERRED]: {v('overlap_3spk_sec_FULL')} s of {v('overlap_sec_FULL')} s overlap, "
          f"no 4+ [MEASURED {v.f('overlap_3spk_sec_FULL', 'overlap_4plus_sec_FULL')}].",
          "- **Are recording domains narrow?** Yes - see above [MEASURED] [INFERRED].",
          f"- **Is speaker participation imbalanced?** Dominant speaker median share {v('dominant_speaker_share_median')} "
          f"(max {v('dominant_speaker_share_max')}); {v('speakers_exposure_no_overlap')} speakers never overlap "
          f"[MEASURED {v.f('dominant_speaker_share_max', 'speakers_exposure_no_overlap')}].",
          f"- **Are language conditions diverse enough?** {codeswitch}.",
          "", "## 5. Gaps that block or qualify use", "",
          "- Provenance: original top-level `CONVURL.zip` missing; no README, licence, transcripts or speaker metadata; "
          "`Speaker Profiles/` empty.",
          "- Identical-interval overlap convention (no staggered overlap), RTTM beyond UEM in "
          f"{v('recordings_rttm_beyond_uem')} recordings, unannotated tails (largest scholar(4)).",
          "- 8 kHz telephone bandwidth.",
          "- Local speaker IDs only: cross-recording identity and split leakage are unmeasured.",
          ]
    return "\n".join(L) + "\n"
