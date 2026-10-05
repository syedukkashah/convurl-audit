"""Sampling report (per-stratum pool / selected / shortfall / borrows) and the H2 sanity-listen list."""
from __future__ import annotations

import pandas as pd

from ..clips.naming import clip_relpath
from .corpus import Corpus
from .queues import DA, OV, QS, Report
from . import pools as P

REPORT_COLUMNS = ["queue", "stratum", "pool_size", "requested", "selected", "borrowed_in", "lent_out",
                  "shortfall", "collisions_resampled", "note"]


def report_frame(rep: Report) -> pd.DataFrame:
    return pd.DataFrame(rep.rows, columns=REPORT_COLUMNS)


def _md_table(df: pd.DataFrame) -> list[str]:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for row in df.itertuples(index=False):
        lines.append("| " + " | ".join(str(v).replace("|", "\\|") for v in row) + " |")
    return lines


def report_markdown(rep: Report, internal: pd.DataFrame, seed: int, recording_ids: list[str]) -> list[str]:
    df = report_frame(rep)
    lines = [
        "# Sampling report (A5)",
        "",
        "INTERNAL: contains strata and selection reasons. Never copy into handoff_reviewer/.",
        "",
        f"- seed: {seed}",
        f"- recordings: {len(recording_ids)}",
        "- items per queue: " + ", ".join(f"{q} {int((internal['queue'] == q).sum())}" for q in (QS, DA, OV))
        + f", double_review {int(internal['in_double_review'].sum())}",
        "- reviewer audio (target + context) minutes per queue: " + ", ".join(
            f"{q} {((internal[internal['queue'] == q]['clip_end_cs'] - internal[internal['queue'] == q]['clip_start_cs']).sum() / 6000):.1f}"
            for q in (QS, DA, OV)),
        "",
        "## Per-stratum selection",
        "",
        *_md_table(df),
        "",
        "## Shortfalls, borrows and fallbacks",
        "",
        *([f"- {n}" for n in rep.notes] or ["- none"]),
        "",
        "## Design notes",
        "",
        "- One RNG per stratum: `default_rng(stable_seed(seed, queue, stratum))`; long regions are cut with a window "
        "seeded by the candidate itself (order independent). Quick-scan windows use one RNG per (third, recording).",
        "- Within a stratum, cells (domain x overlap-ratio tertile unless noted) are visited round-robin in a seeded "
        "order; `inclusion_prob` = selected / pool size of the item's cell (pool counted before de-duplication).",
        "- Random speech controls are uniform over corpus speech time (self-weighting)."
        " Forced items (flagged unannotated tails) have inclusion_prob 1.",
        "- Overlap-validation cells = duration bin x {2spk, 3+spk}, balanced by domain. Empty/thin cells borrow from "
        "the nearest bin with candidates (longer neighbour first); borrowed items keep their source-bin stratum and "
        "carry `borrowed_for:<bin>` in selection_reason.",
        "- De-duplication: no two deep/overlap targets (and no two targets within a queue) overlap in the same "
        "recording; a colliding candidate is skipped and the next one from the same cell is drawn.",
        f"- Fixed constants: clean control >= {P.CLEAN_MIN_CS / 100:g} s single-speaker atom; non-speech control gap "
        f">= {P.NONSPEECH_MIN_CS / 100:g} s; gap_or_tail internal gap >= {P.GAP_MIN_CS / 100:g} s, head/tail >= "
        f"{P.TAIL_MIN_CS / 100:g} s; LONG_INTERNAL_GAP edge target = edge +/- {P.EDGE_HALF_CS / 100:g} s; "
        f"speaker change needs >= {P.SPK_CHANGE_MIN_SIDE_CS / 100:g} s of each speaker around the change.",
        "- Length blinding: controls (random speech / non-speech, clean, speaker-change) and speaker-change items "
        "reserve a larger region during selection; afterwards each gets a target length drawn (seeded, per item) "
        "from the queue's other non-control target lengths, clipped to its region. Speaker changes sit at a seeded "
        "20-80 % offset inside the target. Random-speech inclusion_prob = total drawn target length / speech time.",
        "- Review IDs are assigned after a seeded shuffle, so ID and order never correlate with stratum.",
    ]
    return lines


# --------------------------------------------------------------------------------------------
# H2 sanity listen
# --------------------------------------------------------------------------------------------

H2_CATEGORIES = (
    ("overlap_2spk", OV, lambda r: r["stratum"].startswith("2spk|"),
     "Two voices audible at the same time during the TARGET (RTTM: 2-speaker overlap starting at target start)."),
    ("overlap_3spk", OV, lambda r: r["stratum"].startswith("3spk|"),
     "Three voices overlapping during the TARGET (RTTM: 3-speaker overlap starting at target start)."),
    ("boundary_deep", DA, lambda r: r["stratum"] == "speaker_change_no_overlap",
     "Speaker change inside the TARGET (see activity column), no overlap."),
    ("boundary_overlap_ctrl", OV, lambda r: r["stratum"] == "control_speaker_change",
     "Speaker change inside the TARGET (see activity column), no overlap."),
    ("tail_scholar4", DA, lambda r: r["stratum"] == "gap_or_tail" and r["recording_id"] == "scholar(4)"
     and r["selection_reason"].startswith("unannotated_tail"),
     "Inside the unannotated tail (after the last RTTM segment): RTTM has no speech; note what is audible."),
    ("gap_or_tail", DA, lambda r: r["stratum"] == "gap_or_tail" and not r["selection_reason"].startswith(
        "unannotated_tail_flagged"),
     "Unannotated region: RTTM has no speech in the TARGET; note what is audible."),
    ("quick_a", QS, lambda r: True, "15 s window; at least ~80% of it annotated as speech."),
    ("quick_b", QS, lambda r: True, "15 s window; at least ~80% of it annotated as speech."),
    ("control_random_speech", DA, lambda r: r["stratum"] == "random_speech_control",
     "Random speech region; audible activity should match the RTTM activity column."),
    ("control_clean", OV, lambda r: r["stratum"] == "control_clean",
     "One speaker only throughout the TARGET, no overlap."),
)


def _activity(rec, a: int, b: int, max_parts: int = 14) -> str:
    """RTTM activity inside [a, b) as clip-relative seconds, e.g. '0.00-1.20 speaker_1; 1.20-2.00 (none)'."""
    parts, cur = [], a
    atoms = rec.atoms
    if atoms is not None and len(atoms):
        m = (atoms["end_cs"] > a) & (atoms["start_cs"] < b)
        for r in atoms[m].itertuples(index=False):
            s, e = max(a, int(r.start_cs)), min(b, int(r.end_cs))
            if s > cur:
                parts.append(f"{(cur - a) / 100:.2f}-{(s - a) / 100:.2f} (no speech)")
            parts.append(f"{(s - a) / 100:.2f}-{(e - a) / 100:.2f} {'+'.join(r.speaker_ids)}")
            cur = e
    if cur < b:
        parts.append(f"{(cur - a) / 100:.2f}-{(b - a) / 100:.2f} (no speech)")
    if len(parts) > max_parts:
        parts = parts[:max_parts] + ["..."]
    return "; ".join(parts)


def h2_sample(internal: pd.DataFrame, corpus: Corpus) -> pd.DataFrame:
    used: set[str] = set()
    used_quick_recs: set[str] = set()
    rows = []
    # never use hidden double-review items: the Audit Engineer listens to H2 items with strata shown
    srt = internal[~internal["in_double_review"]].sort_values("review_id", kind="mergesort")
    for cat, queue, pred, check in H2_CATEGORIES:
        cand = [r for r in srt[srt["queue"] == queue].to_dict("records") if pred(r) and r["review_id"] not in used]
        if cat == "quick_b":
            cand = [r for r in cand if r["recording_id"] not in used_quick_recs] or cand
        if not cand:
            continue
        r = cand[0]
        used.add(r["review_id"])
        if queue == QS:
            used_quick_recs.add(r["recording_id"])
        rec = corpus.recs[r["recording_id"]]
        rows.append(dict(
            check_no=len(rows) + 1, category=cat, review_id=r["review_id"], queue=queue,
            recording_id=r["recording_id"], stratum=r["stratum"],
            clip_file=clip_relpath(queue, r["review_id"], r["recording_id"], r["target_start_sec"], r["target_end_sec"]),
            clip_start_sec=r["clip_start_sec"], clip_end_sec=r["clip_end_sec"],
            target_start_sec=r["target_start_sec"], target_end_sec=r["target_end_sec"],
            target_start_in_clip_sec=(r["target_start_cs"] - r["clip_start_cs"]) / 100,
            target_end_in_clip_sec=(r["target_end_cs"] - r["clip_start_cs"]) / 100,
            what_to_check=check,
            rttm_activity_in_clip_sec=_activity(rec, int(r["clip_start_cs"]), int(r["clip_end_cs"])),
        ))
    return pd.DataFrame(rows)
