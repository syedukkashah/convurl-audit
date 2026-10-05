"""Candidate pools per stratum, built from upstream tables with exact centisecond times.

Every builder returns a list of :class:`Cand`; the caller decides the cell function, so the same pool
can be balanced by domain (overlap queue) or by domain x overlap-ratio tertile (deep queue).
"""
from __future__ import annotations

from typing import Callable

import numpy as np

from ..common.timecodes import sec_to_cs
from .corpus import Corpus, Rec
from .intervals import gaps
from .select import Cand

CellFn = Callable[[Rec], str]

# Fixed design constants (documented in the sampling report; not in configs/audit.yaml)
CLEAN_MIN_CS = 300            # clean single-speaker control: atom >= 3 s
NONSPEECH_MIN_CS = 100        # random non-speech control: gap >= 1 s
GAP_MIN_CS = 500              # gap_or_tail: internal gap >= 5 s
TAIL_MIN_CS = 200             # gap_or_tail: unannotated head/tail >= 2 s
EDGE_HALF_CS = 200            # structural LONG_INTERNAL_GAP edge: edge +/- 2 s
STRUCTURAL_FLAG_TYPES = ("LONG_INTERNAL_GAP", "OUT_OF_BOUNDS", "RTTM_BEYOND_UEM", "SHORT_SEGMENT")


def by_domain(rec: Rec) -> str:
    return rec.domain


def by_domain_tertile(rec: Rec) -> str:
    return rec.cell


def overlap_events(corpus: Corpus, *, min_spk: int, max_spk: int | None, bin_label: str | None,
                   max_len: int, cell: CellFn) -> list[Cand]:
    ev = corpus.events
    m = ev["active_speaker_count"] >= min_spk
    if max_spk is not None:
        m &= ev["active_speaker_count"] <= max_spk
    if bin_label is not None:
        m &= ev["duration_bin"] == bin_label
    out = []
    for r in ev[m].itertuples(index=False):
        rec = corpus.recs[str(r.recording_id)]
        out.append(Cand(rec.recording_id, int(r.start_cs), int(r.end_cs), cell(rec), str(r.event_id),
                        f"overlap_event_{int(r.active_speaker_count)}spk", max_len, anchor="start"))
    return out


def _segment_start_index(corpus: Corpus) -> dict[tuple[str, str, int], str]:
    seg = corpus.segments
    out: dict[tuple[str, str, int], str] = {}
    for rid, spk, s, sid in zip(seg["recording_id"], seg["speaker_local_id"], seg["start_cs"], seg["segment_id"]):
        out.setdefault((str(rid), str(spk), int(s)), str(sid))
    return out


SPK_CHANGE_MIN_SIDE_CS = 50   # speaker change: >= 0.5 s of each speaker around the change point


def speaker_changes(corpus: Corpus, *, max_gap_cs: int, max_len: int, cell: CellFn) -> list[Cand]:
    """Single-speaker atom A followed by single-speaker atom B (different speaker), gap <= max_gap.

    The candidate region is [max(A.start, c - max_len), min(B.end, c + max_len)] around the change point
    c (no overlap anywhere inside it); each side must offer >= SPK_CHANGE_MIN_SIDE_CS. The whole region is
    reserved during selection; the final target (drawn length, change at a seeded 20-80 % offset) is cut
    inside it afterwards (``queues.resize_targets``)."""
    seg_at = _segment_start_index(corpus)
    out = []
    for rid in corpus.ids:
        rec = corpus.recs[rid]
        a = rec.atoms
        if a is None or len(a) < 2:
            continue
        cnt = a["active_speaker_count"].to_numpy()
        st, en = a["start_cs"].to_numpy(), a["end_cs"].to_numpy()
        spk = a["speaker_ids"].tolist()
        for i in range(len(a) - 1):
            if cnt[i] != 1 or cnt[i + 1] != 1 or list(spk[i]) == list(spk[i + 1]):
                continue
            gap = int(st[i + 1] - en[i])
            if gap < 0 or gap > max_gap_cs:
                continue
            c = (int(en[i]) + int(st[i + 1])) // 2
            s, e = max(int(st[i]), c - max_len, 0), min(int(en[i + 1]), c + max_len, rec.duration_cs)
            if c - s < SPK_CHANGE_MIN_SIDE_CS or e - c < SPK_CHANGE_MIN_SIDE_CS:
                continue
            ref = seg_at.get((rid, str(spk[i + 1][0]), int(st[i + 1])))
            out.append(Cand(rid, s, e, cell(rec), ref, "speaker_change_no_overlap", e - s, point=c))
    return out


def clean_regions(corpus: Corpus, *, min_cs: int, max_len: int, cell: CellFn) -> list[Cand]:
    seg_at = _segment_start_index(corpus)
    out = []
    for rid in corpus.ids:
        rec = corpus.recs[rid]
        a = rec.atoms
        if a is None or not len(a):
            continue
        m = (a["active_speaker_count"] == 1) & (a["duration_cs"] >= min_cs)
        for r in a[m].itertuples(index=False):
            ref = seg_at.get((rid, str(r.speaker_ids[0]), int(r.start_cs)))
            out.append(Cand(rid, int(r.start_cs), int(r.end_cs), cell(rec), ref, "clean_single_speaker", max_len))
    return out


def turns(corpus: Corpus, *, short_lt_cs: int | None = None, long_gt_cs: int | None = None,
          max_len: int, cell: CellFn) -> list[Cand]:
    t = corpus.turns
    if short_lt_cs is not None:
        t, reason = t[t["duration_cs"] < short_lt_cs], "short_turn"
    else:
        t, reason = t[t["duration_cs"] > long_gt_cs], "long_turn_window"
    return [Cand(str(r.recording_id), int(r.start_cs), int(r.end_cs), cell(corpus.recs[str(r.recording_id)]),
                 str(r.turn_id), reason, max_len) for r in t.itertuples(index=False)]


def structural_flags(corpus: Corpus, *, max_len: int) -> list[Cand]:
    """Flags with a time interval; cell = flag_type x domain. INFO flags are never used."""
    f = corpus.flags
    f = f[f["flag_type"].isin(STRUCTURAL_FLAG_TYPES) & (f["severity"] != "INFO")
          & f["start_sec"].notna() & f["end_sec"].notna()]
    out = []
    for r in f.itertuples(index=False):
        rec = corpus.recs[str(r.recording_id)]
        s, e = sec_to_cs(float(r.start_sec)), sec_to_cs(float(r.end_sec))
        cell = f"{r.flag_type}|{rec.domain}"
        if r.flag_type == "LONG_INTERNAL_GAP":
            for edge, name in ((s, "gap_start_edge"), (e, "gap_end_edge")):
                out.append(Cand(rec.recording_id, edge - EDGE_HALF_CS, edge + EDGE_HALF_CS, cell,
                                str(r.flag_id), f"flag_{r.flag_type}_{name}", max_len))
        elif r.flag_type == "OUT_OF_BOUNDS":
            # the interesting part is where the segment runs past the audio end
            out.append(Cand(rec.recording_id, s, e, cell, str(r.flag_id), f"flag_{r.flag_type}", max_len, "end"))
        else:  # RTTM_BEYOND_UEM starts at the UEM end; SHORT_SEGMENT is the segment itself
            out.append(Cand(rec.recording_id, s, e, cell, str(r.flag_id), f"flag_{r.flag_type}", max_len, "start"))
    return out


def unannotated_tails_flagged(corpus: Corpus, *, max_len: int) -> list[Cand]:
    f = corpus.flags
    f = f[(f["flag_type"] == "UNANNOTATED_TAIL") & f["start_sec"].notna() & f["end_sec"].notna()]
    out = []
    for r in f.itertuples(index=False):
        rec = corpus.recs[str(r.recording_id)]
        out.append(Cand(rec.recording_id, sec_to_cs(float(r.start_sec)), sec_to_cs(float(r.end_sec)),
                        f"tail|{rec.domain}", str(r.flag_id), "unannotated_tail_flagged", max_len))
    return out


def gaps_and_tails(corpus: Corpus, *, max_len: int, exclude_flagged_tails: set[str]) -> list[Cand]:
    """Unannotated head (>= 2 s), tail (>= 2 s, unless already a flagged tail) and internal gaps (>= 5 s)."""
    out = []
    for rid in corpus.ids:
        rec = corpus.recs[rid]
        span = rec.annotated
        if span is None:
            continue
        a0, a1 = span
        if a0 >= TAIL_MIN_CS:
            out.append(Cand(rid, 0, a0, f"head|{rec.domain}", None, "unannotated_head", max_len))
        if rec.duration_cs - a1 >= TAIL_MIN_CS and rid not in exclude_flagged_tails:
            out.append(Cand(rid, a1, rec.duration_cs, f"tail|{rec.domain}", None, "unannotated_tail", max_len))
        for s, e in gaps(rec.union, a0, a1):
            if e - s >= GAP_MIN_CS:
                out.append(Cand(rid, s, e, f"gap|{rec.domain}", None, "internal_gap", max_len))
    return out


def nonspeech_gaps(corpus: Corpus, *, min_cs: int, max_len: int) -> tuple[list[Cand], list[Cand]]:
    """(gaps >= min_cs, shorter gaps) inside each recording's annotated span; single cell."""
    long_, short = [], []
    for rid in corpus.ids:
        rec = corpus.recs[rid]
        if rec.annotated is None:
            continue
        for s, e in gaps(rec.union, *rec.annotated):
            c = Cand(rid, s, e, "corpus", None, "random_nonspeech_gap", max_len)
            (long_ if e - s >= min_cs else short).append(c)
    return long_, short


def speech_point_index(corpus: Corpus) -> tuple[list[str], np.ndarray, list[list[tuple[int, int]]]]:
    """For uniform sampling of an instant in corpus speech time: (rids, cumulative speech cs, unions)."""
    rids = [r for r in corpus.ids if corpus.recs[r].union]
    lens = np.array([corpus.recs[r].speech_cs for r in rids], dtype=np.int64)
    return rids, np.concatenate([[0], np.cumsum(lens)]).astype(np.int64), [corpus.recs[r].union for r in rids]


def locate(union: list[tuple[int, int]], offset: int) -> int:
    """Instant (cs) at ``offset`` cs of speech time into ``union``."""
    for s, e in union:
        if offset < e - s:
            return s + offset
        offset -= e - s
    raise ValueError("offset beyond speech union")


def segment_covering(corpus: Corpus, rid: str, t: int) -> str | None:
    seg = corpus.segments
    m = (seg["recording_id"] == rid) & (seg["start_cs"] <= t) & (seg["end_cs"] > t)
    hit = seg[m]
    if not len(hit):
        return None
    return str(hit.sort_values(["start_cs", "segment_id"], kind="mergesort")["segment_id"].iloc[0])

