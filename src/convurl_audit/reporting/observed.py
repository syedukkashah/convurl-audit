"""Human-observed evidence (CLAUDE.md §22 B): agreement and sampled error-rate estimates.

Decisions (the brief was silent):
* ``UNCERTAIN`` answers are never counted as agreement-ready labels in the "excl_uncertain" variants
  and never enter an error-rate denominator; they are reported as their own count/rate.
* Annotation error = any FINAL label other than CORRECT / UNCERTAIN. A "major" variant also treats
  MINOR_BOUNDARY_ERROR as correct.
* Headline annotation error rate = stratum ``random_speech_control`` only (uniform over corpus speech
  time, the one population-representative sample). All deep controls combined and the
  inclusion-probability-weighted (Hajek) estimate are secondary figures.
* Overlap confirmation = overlap_present == YES among YES/NO answers, per duration-bin x speaker-count
  stratum ("2spk|1.00-2.00"); control strata report the rate of YES (overlap heard where the RTTM has none).
  An item's stratum is the cell its event actually falls in: items the sampler borrowed for an empty or thin
  cell (selection_reason "borrowed_for:<bin>") are reported under their own bin, never the bin they filled.
  Every cell of the grid is listed (populated strata first); a cell without items gets n=0 and value NaN with a "no items" note
  (and, when the corpus has no RTTM event there, says so) - never a rate on 0 items.
* Any rate with n == 0 is NaN with note "no items" (not "0/0").
"""
from __future__ import annotations

import math

import pandas as pd

from ..common import schemas as S
from . import stats as ST
from .measured import OVERLAP_CELLS, overlap_cell_event_counts  # noqa: F401  (re-exported for stage)

ERROR_LABELS = tuple(x for x in S.ANNOTATION_RESULT if x not in ("CORRECT", "UNCERTAIN"))
MIN_PAIRS = 5
OBS_COLUMNS = ["finding_id", "category", "metric", "group", "value", "n", "ci_low", "ci_high", "unit",
               "evidence_type", "source", "note"]


# --------------------------------------------------------------------------------------------
# agreement
# --------------------------------------------------------------------------------------------


def agreement_pairs(findings: pd.DataFrame) -> pd.DataFrame:
    """One row per review_id answered by both reviewers (PR from its own queue, AE from double_review)."""
    if findings.empty:
        return pd.DataFrame(columns=["review_id", "task_type"])
    pr = findings[(findings["reviewer_id"] == "perceptual_reviewer") & (findings["queue"] != "double_review")]
    ae = findings[(findings["reviewer_id"] == "audit_engineer") & (findings["queue"] == "double_review")]
    cols = ["review_id", "task_type", "agree_overlap_present", "agree_audible_speaker_count",
            "annotation_result", "is_control", "stratum"]
    m = pr[cols].merge(ae[cols[:1] + cols[2:5]], on="review_id", suffixes=("_pr", "_ae"))
    return m.sort_values("review_id").reset_index(drop=True)


def _collapse(v):
    if v is None or pd.isna(v):
        return None
    return "CORRECT" if v == "CORRECT" else ("UNCERTAIN" if v == "UNCERTAIN" else "ERROR")


AGREEMENT_SPECS = (
    # (metric, column, variant, transform, drop_uncertain)
    ("overlap_present", "agree_overlap_present", "full", None, False),
    ("overlap_present", "agree_overlap_present", "excl_uncertain", None, True),
    ("audible_speaker_count", "agree_audible_speaker_count", "full", None, False),
    ("audible_speaker_count", "agree_audible_speaker_count", "excl_uncertain", None, True),
    ("annotation_result", "annotation_result", "full", None, False),
    ("annotation_result", "annotation_result", "excl_uncertain", None, True),
    ("annotation_result", "annotation_result", "collapsed_correct_vs_error", _collapse, True),
    ("annotation_result", "annotation_result", "collapsed_with_uncertain", _collapse, False),
)


def agreement(findings: pd.DataFrame, seed: int, n_boot: int = 2000,
              min_pairs: int = MIN_PAIRS) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    pairs = agreement_pairs(findings)
    rows, confusions = [], {}
    for metric, col, variant, tf, drop_unc in AGREEMENT_SPECS:
        a_all, b_all = [], []
        if len(pairs):
            sub = pairs[pairs[f"{col}_pr"].notna() & pairs[f"{col}_ae"].notna()]
            a_all = [tf(x) if tf else x for x in sub[f"{col}_pr"].tolist()]
            b_all = [tf(x) if tf else x for x in sub[f"{col}_ae"].tolist()]
        n_unc = sum(1 for x, y in zip(a_all, b_all) if x == "UNCERTAIN" or y == "UNCERTAIN")
        if drop_unc:
            keep = [(x, y) for x, y in zip(a_all, b_all) if x != "UNCERTAIN" and y != "UNCERTAIN"]
            a, b = [k[0] for k in keep], [k[1] for k in keep]
        else:
            a, b = a_all, b_all
        n = len(a)
        row = {"metric": metric, "variant": variant, "n_pairs": n, "n_pairs_with_uncertain": n_unc,
               "percent_agreement": math.nan, "pa_ci_low": math.nan, "pa_ci_high": math.nan,
               "kappa": math.nan, "kappa_ci_low": math.nan, "kappa_ci_high": math.nan,
               "status": "ok", "note": ""}
        if n < min_pairs:
            row["status"] = "insufficient data"
            row["note"] = f"n={n} < {min_pairs} paired answers"
        else:
            row["percent_agreement"] = ST.percent_agreement(a, b)
            row["kappa"] = ST.cohen_kappa(a, b)
            row["pa_ci_low"], row["pa_ci_high"] = ST.bootstrap_ci(a, b, ST.percent_agreement, seed, n_boot)
            row["kappa_ci_low"], row["kappa_ci_high"] = ST.bootstrap_ci(a, b, ST.cohen_kappa, seed, n_boot)
            if math.isnan(row["kappa"]):
                row["note"] = "kappa undefined: both reviewers used a single identical category"
        rows.append(row)
        if variant in ("full", "collapsed_with_uncertain"):
            vocab = {"overlap_present": S.OVERLAP_PRESENT, "audible_speaker_count": S.AUDIBLE_SPEAKER_COUNT,
                     "annotation_result": S.ANNOTATION_RESULT}[metric]
            if variant == "collapsed_with_uncertain":
                vocab = ("CORRECT", "ERROR", "UNCERTAIN")
            cm = pd.DataFrame(0, index=list(vocab), columns=list(vocab), dtype="int64")
            for x, y in zip(a, b):
                cm.loc[x, y] += 1
            cm.index.name = "perceptual_reviewer \\ audit_engineer"
            key = metric if variant == "full" else f"{metric}_collapsed"
            confusions[key] = cm.reset_index()
    return pd.DataFrame(rows), confusions


# --------------------------------------------------------------------------------------------
# observed findings
# --------------------------------------------------------------------------------------------


class _Obs:
    def __init__(self):
        self.rows: list[dict] = []

    def add(self, category, metric, group, value, n, lo=math.nan, hi=math.nan, unit="proportion",
            source="manual_audit_findings", note=""):
        self.rows.append({"category": category, "metric": metric, "group": group, "value": value, "n": int(n),
                          "ci_low": lo, "ci_high": hi, "unit": unit, "evidence_type": "OBSERVED",
                          "source": source, "note": note})

    def rate(self, category, metric, group, k, n, note=""):
        if n == 0:
            self.add(category, metric, group, math.nan, 0, note=note if note.startswith("no items") else "no items")
            return
        p, lo, hi = ST.wilson(k, n)
        self.add(category, metric, group, p, n, lo, hi, note=note or f"{k}/{n}; Wilson 95% CI")

    def frame(self, prefix="OBS") -> pd.DataFrame:
        df = pd.DataFrame(self.rows, columns=[c for c in OBS_COLUMNS if c != "finding_id"])
        df.insert(0, "finding_id", [f"{prefix}-{i + 1:03d}" for i in range(len(df))])
        return df


def _empty_cell_note(cell: str, corpus_events: dict[str, int] | None) -> str:
    if corpus_events is None:
        return "no items in this cell"
    n = corpus_events.get(cell, 0)
    if n == 0:
        return ("no items: the corpus has 0 RTTM overlap events in this cell; the sampler filled its quota from "
                "neighbouring bins (selection_reason borrowed_for:), and those items are reported under their own bin")
    return f"no items reviewed in this cell ({n} RTTM overlap events in the corpus)"


def observed_findings(findings: pd.DataFrame, seed: int, n_boot: int = 2000,
                      queue_sizes: dict[str, int] | None = None,
                      overlap_cell_events: dict[str, int] | None = None) -> pd.DataFrame:
    o = _Obs()
    pr = findings[findings["reviewer_id"] == "perceptual_reviewer"] if len(findings) else findings
    o.add("status", "perceptual_reviewer_items_reviewed", "ALL", int(len(pr)), len(pr), unit="items",
          note="" if len(pr) else "pending - human review not yet done")
    for q, size in sorted((queue_sizes or {}).items()):
        done = int((pr["queue"] == q).sum()) if len(pr) else 0
        o.add("status", "queue_completion", q, done / size if size else math.nan, size,
              note=f"{done}/{size} items answered")
    if len(pr) == 0:
        return o.frame()

    # deep audit ---------------------------------------------------------------------------
    deep = pr[(pr["task_type"] == "DEEP") & pr["annotation_result"].notna()]
    def err_block(df, group, cat="annotation_error"):
        unc = int((df["annotation_result"] == "UNCERTAIN").sum())
        dec = df[df["annotation_result"] != "UNCERTAIN"]
        k_any = int(dec["annotation_result"].isin(ERROR_LABELS).sum())
        k_major = int(dec["annotation_result"].isin([e for e in ERROR_LABELS if e != "MINOR_BOUNDARY_ERROR"]).sum())
        o.rate(cat, "error_rate_any", group, k_any, len(dec))
        o.rate(cat, "error_rate_major", group, k_major, len(dec),
               note=f"{k_major}/{len(dec)}; MINOR_BOUNDARY_ERROR counted as correct; Wilson 95% CI")
        o.rate(cat, "uncertain_rate", group, unc, len(df))

    if len(deep):
        ctrl = deep[deep["stratum"] == "random_speech_control"]
        err_block(ctrl, "HEADLINE random_speech_control", "annotation_error_headline")
        err_block(deep[deep["is_control"]], "all deep controls", "annotation_error_controls")
        for stratum, g in sorted(deep.groupby("stratum"), key=lambda kv: kv[0]):
            err_block(g, stratum, "annotation_error_by_stratum")
        dec = deep[deep["annotation_result"] != "UNCERTAIN"]
        est, lo, hi = ST.bootstrap_mean_ci(dec["annotation_result"].isin(ERROR_LABELS).astype(float),
                                           1.0 / dec["inclusion_prob"].astype(float), seed, n_boot)
        o.add("annotation_error_weighted", "error_rate_any_ipw", "all deep items", est, len(dec), lo, hi,
              note="secondary: Hajek estimate with weights 1/inclusion_prob; stratum inclusion probabilities "
                   "are on different sampling frames, so treat as indicative; seeded bootstrap 95% CI")
        for lab in S.ANNOTATION_RESULT:
            k = int((deep["annotation_result"] == lab).sum())
            o.rate("annotation_label_distribution", f"share_{lab}", "all deep items", k, len(deep))

    # overlap validation ------------------------------------------------------------------
    ov = pr[pr["task_type"] == "OVERLAP"]
    by_stratum = dict(sorted(ov.groupby("stratum"), key=lambda kv: kv[0]))
    # populated strata first (as before), then every grid cell without items, in grid order
    order = list(by_stratum) + [c for c in OVERLAP_CELLS if len(ov) and c not in by_stratum]
    for stratum in order:
        g = by_stratum.get(stratum)
        if g is None:  # grid cell without items: report n=0, never a rate
            note = _empty_cell_note(stratum, overlap_cell_events)
            for metric in ("overlap_confirmed_rate", "speaker_count_matches_rttm", "uncertain_rate"):
                o.rate("overlap_validation", metric, stratum, 0, 0, note=note)
            continue
        dec = g[g["overlap_present"] != "UNCERTAIN"]
        k = int((dec["overlap_present"] == "YES").sum())
        if g["is_control"].any():
            o.rate("overlap_validation_controls", "overlap_heard_rate", stratum, k, len(dec),
                   note=f"{k}/{len(dec)} YES where RTTM has no overlap; Wilson 95% CI")
        else:
            o.rate("overlap_validation", "overlap_confirmed_rate", stratum, k, len(dec))
            want = "3+" if stratum.startswith("3spk") else "2"
            dc = g[g["audible_speaker_count"] != "UNCERTAIN"]
            o.rate("overlap_validation", "speaker_count_matches_rttm", stratum,
                   int((dc["audible_speaker_count"] == want).sum()), len(dc))
        o.rate("overlap_validation", "uncertain_rate", stratum, int((g["overlap_present"] == "UNCERTAIN").sum()), len(g))

    # quick scan ---------------------------------------------------------------------------
    qs = pr[pr["task_type"] == "QUICK"]
    for fld, vocab in (("audio_quality", S.AUDIO_QUALITY), ("language_condition", S.LANGUAGE_CONDITION),
                       ("background", S.BACKGROUND)):
        for dom in ["ALL"] + sorted(qs["domain"].dropna().unique()):
            g = qs if dom == "ALL" else qs[qs["domain"] == dom]
            if not len(g):
                continue
            for lab in vocab:
                o.rate(f"quick_scan_{fld}", f"share_{lab}", dom, int((g[fld] == lab).sum()), len(g),
                       note="clip-level share (3 clips per recording; clips within a recording are not independent)")
    return o.frame()


def modal_quality(findings: pd.DataFrame) -> dict[str, str]:
    """recording_id -> modal quick-scan audio_quality (PR). UNCERTAIN ignored unless it is the only answer;
    ties go to the more severe category (DIFFICULT > MODERATE > CLEAN)."""
    if findings.empty:
        return {}
    qs = findings[(findings["reviewer_id"] == "perceptual_reviewer") & (findings["task_type"] == "QUICK")
                  & findings["audio_quality"].notna()]
    severity = {"DIFFICULT": 0, "MODERATE": 1, "CLEAN": 2, "UNCERTAIN": 3}
    out = {}
    for rid, g in qs.groupby("recording_id"):
        vals = g["audio_quality"].tolist()
        certain = [v for v in vals if v != "UNCERTAIN"] or vals
        counts = pd.Series(certain).value_counts()
        best = sorted(counts.index, key=lambda v: (-counts[v], severity[v]))[0]
        out[str(rid)] = str(best)
    return out
