"""Build the three review queues + the hidden double-review subset (CLAUDE.md §13).

Selection order (matters only for cross-queue de-duplication of deep/overlap targets):
  deep random controls -> deep gap_or_tail (forced tails first) -> overlap cells -> overlap controls
  -> remaining deep strata.
Random controls go first so that collisions never force them to be resampled, which keeps the
error-rate estimate built on them unbiased.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from ..common.ids import natural_key, stable_seed
from ..common.schemas import DURATION_BIN_LABELS, QUEUE_INTERNAL
from ..common.timecodes import sec_to_cs
from . import pools as P
from .corpus import Corpus
from .intervals import Occupancy
from .select import Cand, CellPool, Picked, cut_target, make_pool

log = logging.getLogger(__name__)

QS, DA, OV = "quick_scan", "deep_audit", "overlap_validation"
ID_PREFIX = {QS: "Q", DA: "D", OV: "O"}
RESIZE_STRATA = {"control_speaker_change", "control_clean", "random_speech_control",
                 "random_nonspeech_control", "speaker_change_no_overlap"}


@dataclass
class Report:
    rows: list[dict] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def add(self, queue: str, stratum: str, pool: int, requested: int, selected: int,
            collisions: int = 0, borrowed_in: int = 0, lent_out: int = 0, note: str = "") -> None:
        shortfall = max(0, requested - selected - borrowed_in)
        self.rows.append(dict(queue=queue, stratum=stratum, pool_size=int(pool), requested=int(requested),
                              selected=int(selected), borrowed_in=int(borrowed_in), lent_out=int(lent_out),
                              shortfall=int(shortfall), collisions_resampled=int(collisions), note=note))
        if shortfall:
            self.note(f"SHORTFALL {queue}/{stratum}: requested {requested}, got {selected + borrowed_in} "
                      f"(pool {pool})")

    def note(self, msg: str) -> None:
        log.info("sampling: %s", msg)
        self.notes.append(msg)


@dataclass
class Ctx:
    corpus: Corpus
    seed: int
    scfg: Any
    turns_cfg: Any
    occ: Occupancy = field(default_factory=Occupancy)
    rep: Report = field(default_factory=Report)
    speech_total_cs: int = 0

    @property
    def durations(self) -> dict[str, int]:
        return {r: rec.duration_cs for r, rec in self.corpus.recs.items()}

    def draw(self, pool: CellPool, n: int, is_control: bool, **kw) -> list[Picked]:
        return pool.draw(n, seed=self.seed, durations=self.durations, occ=self.occ, is_control=is_control, **kw)


# --------------------------------------------------------------------------------------------
# quick scan
# --------------------------------------------------------------------------------------------


def quick_scan(ctx: Ctx) -> list[Picked]:
    qc = ctx.scfg["quick_scan"]
    n_clips, clip_cs = int(qc["clips_per_recording"]), sec_to_cs(float(qc["clip_sec"]))
    min_frac = float(qc["min_speech_fraction"])
    intro = sec_to_cs(float(ctx.scfg["intro_skip_sec"]))
    out: list[Picked] = []
    pools = {k: 0 for k in range(n_clips)}
    fallbacks = {k: 0 for k in range(n_clips)}
    for rid in ctx.corpus.ids:
        rec = ctx.corpus.recs[rid]
        span = rec.annotated
        end = min(span[1], rec.duration_cs) if span else rec.duration_cs
        lo, hi = intro, end
        if hi - lo < n_clips * clip_cs:
            lo2, hi2 = (span[0], end) if span else (0, rec.duration_cs)
            if hi2 - lo2 < n_clips * clip_cs:
                lo2, hi2 = 0, rec.duration_cs
            ctx.rep.note(f"quick_scan {rid}: [intro_skip, annotated_end] = [{lo / 100:.2f}, {hi / 100:.2f}] s "
                         f"is shorter than {n_clips} x {clip_cs / 100:g} s; using [{lo2 / 100:.2f}, {hi2 / 100:.2f}] s")
            lo, hi = lo2, hi2
        length = hi - lo
        for k in range(n_clips):
            t0, t1 = lo + k * length // n_clips, lo + (k + 1) * length // n_clips
            w = min(clip_cs, t1 - t0)
            if w <= 0:
                ctx.rep.note(f"quick_scan {rid}: third {k + 1} is empty; skipped")
                continue
            first = -(-t0 // 100) * 100
            starts = np.arange(first, t1 - w + 1, 100, dtype=np.int64)
            if not len(starts):
                starts = np.array([t0], dtype=np.int64)
            frac = rec.coverage.covered(starts, starts + w) / w
            ok = np.flatnonzero(frac >= min_frac)
            stratum = f"third_{k + 1}"
            pools[k] += len(ok)
            if len(ok):
                rng = np.random.default_rng(stable_seed(ctx.seed, QS, stratum, rid))
                i = int(ok[int(rng.integers(0, len(ok)))])
                prob, reason = 1.0 / len(ok), "speech_active_window"
            else:
                i = int(np.argmax(frac))
                prob, reason = 1.0, "best_covered_window_fallback"
                fallbacks[k] += 1
                ctx.rep.note(f"quick_scan {rid} {stratum}: no 1 s-grid window with >= {min_frac:.0%} speech; "
                             f"best-covered window used ({frac[i]:.0%} speech)")
            s = int(starts[i])
            c = Cand(rid, s, s + w, rec.domain, None, reason, w)
            out.append(Picked(c, stratum, s, s + w, False, prob, reason))
    n_rec = len(ctx.corpus.ids)
    for k in range(n_clips):
        ctx.rep.add(QS, f"third_{k + 1}", pools[k], n_rec, sum(1 for p in out if p.stratum == f"third_{k + 1}"),
                    note=f"pool = qualifying windows summed over recordings; {fallbacks[k]} fallback(s)")
    return out


# --------------------------------------------------------------------------------------------
# overlap validation
# --------------------------------------------------------------------------------------------


def overlap_validation(ctx: Ctx) -> list[Picked]:
    ov = ctx.scfg["overlap_validation"]
    max_len = sec_to_cs(float(ov["max_target_sec"]))
    picks: list[Picked] = []
    groups = (("2spk", 2, 2, int(ov["per_cell_2spk"])), ("3spk", 3, None, int(ov["per_cell_3spk"])))
    bins = list(DURATION_BIN_LABELS)
    for grp, mn, mx, quota in groups:
        pools = {b: make_pool(ctx.seed, OV, f"{grp}|{b}",
                              P.overlap_events(ctx.corpus, min_spk=mn, max_spk=mx, bin_label=b,
                                               max_len=max_len, cell=P.by_domain)) for b in bins}
        from_pool: dict[str, list[Picked]] = {b: [] for b in bins}
        credited = {b: 0 for b in bins}
        borrowed_in = {b: 0 for b in bins}
        lent = {b: 0 for b in bins}
        for b in bins:
            got = ctx.draw(pools[b], quota, False)
            from_pool[b] += got
            credited[b] += len(got)
        for i, b in enumerate(bins):
            need = quota - credited[b]
            for d in range(1, len(bins)):
                for j in (i + d, i - d):  # prefer the longer neighbour on ties
                    if need <= 0 or not 0 <= j < len(bins):
                        continue
                    src = bins[j]
                    if not pools[src].remaining():
                        continue
                    got = ctx.draw(pools[src], need, False, reason_suffix=f"|borrowed_for:{b}")
                    if got:
                        ctx.rep.note(f"BORROW overlap_validation {grp}: {len(got)} from bin {src} for empty/thin "
                                     f"bin {b}")
                    from_pool[src] += got
                    credited[b] += len(got)
                    borrowed_in[b] += len(got)
                    lent[src] += len(got)
                    need -= len(got)
        for b in bins:
            pools[b].assign_probs(from_pool[b])
            picks += from_pool[b]
            own = len(from_pool[b]) - lent[b]
            ctx.rep.add(OV, f"{grp}|{b}", pools[b].total, quota, own, pools[b].collisions,
                        borrowed_in[b], lent[b], note="cells balanced by domain")
    # controls
    mg = sec_to_cs(float(ctx.scfg["speaker_change_max_gap_sec"]))
    for stratum, cands, n in (
        ("control_speaker_change",
         P.speaker_changes(ctx.corpus, max_gap_cs=mg, max_len=max_len, cell=P.by_domain_tertile),
         int(ov["controls_speaker_change"])),
        ("control_clean",
         P.clean_regions(ctx.corpus, min_cs=P.CLEAN_MIN_CS, max_len=max_len, cell=P.by_domain_tertile),
         int(ov["controls_clean"])),
    ):
        pool = make_pool(ctx.seed, OV, stratum, cands)
        got = ctx.draw(pool, n, True)
        pool.assign_probs(got)
        for g in got:
            g.resize = "change" if stratum == "control_speaker_change" else "window"
        picks += got
        ctx.rep.add(OV, stratum, pool.total, n, len(got), pool.collisions, note="cells = domain x overlap tertile")
    return picks


# --------------------------------------------------------------------------------------------
# deep audit
# --------------------------------------------------------------------------------------------


def _random_speech(ctx: Ctx, n: int, max_len: int) -> list[Picked]:
    stratum = "random_speech_control"
    rng = np.random.default_rng(stable_seed(ctx.seed, DA, stratum))
    rids, cum, unions = P.speech_point_index(ctx.corpus)
    total = int(cum[-1]) if len(cum) else 0
    out: list[Picked] = []
    collisions = attempts = 0
    while total > 0 and len(out) < n and attempts < 200 * max(n, 1):
        attempts += 1
        off = int(rng.integers(0, total))
        k = int(np.searchsorted(cum, off, side="right") - 1)
        rid = rids[k]
        rec = ctx.corpus.recs[rid]
        t = P.locate(unions[k], off - int(cum[k]))
        a0, a1 = rec.annotated
        a1 = min(a1, rec.duration_cs)
        if a1 - a0 <= max_len:
            s, e = a0, a1
        else:
            s = min(max(t - max_len // 2, a0), a1 - max_len)
            e = s + max_len
        if ctx.occ.collides(rid, s, e):
            collisions += 1
            continue
        ctx.occ.add(rid, s, e)
        t = min(max(t, s), e - 1)  # speech annotated past the audio end: keep the instant inside the window
        c = Cand(rid, s, e, "corpus", P.segment_covering(ctx.corpus, rid, t), "uniform_speech_instant", max_len,
                 point=t)
        out.append(Picked(c, stratum, s, e, True, min(1.0, n * max_len / total) if total else 1.0, c.reason,
                          resize="speech_point"))
    ctx.speech_total_cs = total
    ctx.rep.add(DA, stratum, total // max_len if max_len else 0, n, len(out), collisions,
                note="uniform over corpus speech time; pool = speech time / target length; "
                     "inclusion_prob = total drawn target length / speech time")
    return out


def _random_nonspeech(ctx: Ctx, n: int, max_len: int) -> list[Picked]:
    stratum = "random_nonspeech_control"
    long_, short = P.nonspeech_gaps(ctx.corpus, min_cs=P.NONSPEECH_MIN_CS, max_len=max_len)
    pool = make_pool(ctx.seed, DA, stratum, long_)
    got = ctx.draw(pool, n, True)
    pool.assign_probs(got)
    fallback = 0
    if len(got) < n:
        for c in sorted(short, key=lambda c: (-(c.region_end - c.region_start), c.sort_key())):
            if len(got) >= n:
                break
            tgt = cut_target(c, ctx.seed, DA, stratum, ctx.corpus.recs[c.recording_id].duration_cs)
            if tgt is None or ctx.occ.collides(c.recording_id, *tgt):
                continue
            ctx.occ.add(c.recording_id, *tgt)
            got.append(Picked(c, stratum, tgt[0], tgt[1], True, 1.0, "longest_short_gap_fallback"))
        for g in got:
            g.resize = "window"
            fallback += 1
        if fallback:
            ctx.rep.note(f"deep_audit/{stratum}: only {pool.total} gaps >= {P.NONSPEECH_MIN_CS / 100:g} s; "
                         f"{fallback} item(s) taken from the longest shorter gaps")
    ctx.rep.add(DA, stratum, pool.total, n, len(got), pool.collisions,
                note=f"uniform over non-speech gaps >= {P.NONSPEECH_MIN_CS / 100:g} s inside the annotated span; "
                     f"{fallback} longest-gap fallback(s)")
    return got


def _gap_or_tail(ctx: Ctx, n: int, max_len: int) -> list[Picked]:
    stratum = "gap_or_tail"
    forced_c = P.unannotated_tails_flagged(ctx.corpus, max_len=max_len)
    got: list[Picked] = []
    for c in sorted(forced_c, key=Cand.sort_key):
        tgt = cut_target(c, ctx.seed, DA, stratum, ctx.corpus.recs[c.recording_id].duration_cs)
        if tgt is None or ctx.occ.collides(c.recording_id, *tgt):
            ctx.rep.note(f"deep_audit/{stratum}: forced tail {c.recording_id} could not be placed")
            continue
        ctx.occ.add(c.recording_id, *tgt)
        got.append(Picked(c, stratum, tgt[0], tgt[1], False, 1.0, c.reason))
    forced_rids = {c.recording_id for c in forced_c}
    pool = make_pool(ctx.seed, DA, stratum,
                     P.gaps_and_tails(ctx.corpus, max_len=max_len, exclude_flagged_tails=forced_rids))
    rest = ctx.draw(pool, max(0, n - len(got)), False)
    pool.assign_probs(rest)
    ctx.rep.add(DA, stratum, pool.total + len(forced_c), n, len(got) + len(rest), pool.collisions,
                note=f"{len(got)} forced UNANNOTATED_TAIL item(s) "
                     f"({', '.join(sorted(forced_rids, key=natural_key)) or 'none'}); rest from heads/tails >= "
                     f"{P.TAIL_MIN_CS / 100:g} s and internal gaps >= {P.GAP_MIN_CS / 100:g} s, cells kind x domain")
    return got + rest


def _pooled(ctx: Ctx, stratum: str, cands: list[Cand], n: int, note: str, control: bool = False) -> list[Picked]:
    pool = make_pool(ctx.seed, DA, stratum, cands)
    got = ctx.draw(pool, n, control)
    pool.assign_probs(got)
    if stratum == "speaker_change_no_overlap":
        for g in got:
            g.resize = "change"
    ctx.rep.add(DA, stratum, pool.total, n, len(got), pool.collisions, note=note)
    return got


def deep_controls(ctx: Ctx) -> list[Picked]:
    d = ctx.scfg["deep_audit"]
    L = sec_to_cs(float(d["max_target_sec"]))
    return (_random_speech(ctx, int(d["random_speech_control"]), L)
            + _random_nonspeech(ctx, int(d["random_nonspeech_control"]), L)
            + _gap_or_tail(ctx, int(d["gap_or_tail"]), L))


def deep_rest(ctx: Ctx) -> list[Picked]:
    d = ctx.scfg["deep_audit"]
    L = sec_to_cs(float(d["max_target_sec"]))
    c = ctx.corpus
    cell_note = "cells = domain x overlap tertile"
    mg = sec_to_cs(float(ctx.scfg["speaker_change_max_gap_sec"]))
    short_cs = sec_to_cs(float(ctx.turns_cfg.get("short_turn_sec", 1.0)))
    long_cs = sec_to_cs(float(ctx.turns_cfg.get("long_turn_sec", 30.0)))
    out: list[Picked] = []
    out += _pooled(ctx, "overlap_3spk", P.overlap_events(c, min_spk=3, max_spk=None, bin_label=None, max_len=L,
                                                         cell=P.by_domain_tertile), int(d["overlap_3spk"]), cell_note)
    out += _pooled(ctx, "overlap_2spk", P.overlap_events(c, min_spk=2, max_spk=2, bin_label=None, max_len=L,
                                                         cell=P.by_domain_tertile), int(d["overlap_2spk"]), cell_note)
    out += _pooled(ctx, "speaker_change_no_overlap",
                   P.speaker_changes(c, max_gap_cs=mg, max_len=L, cell=P.by_domain_tertile),
                   int(d["speaker_change_no_overlap"]), cell_note)
    out += _pooled(ctx, "short_turn", P.turns(c, short_lt_cs=short_cs, max_len=L, cell=P.by_domain_tertile),
                   int(d["short_turn"]), f"merged turns < {short_cs / 100:g} s; " + cell_note)
    out += _pooled(ctx, "long_turn", P.turns(c, long_gt_cs=long_cs, max_len=L, cell=P.by_domain_tertile),
                   int(d["long_turn"]), f"merged turns > {long_cs / 100:g} s, seeded window; " + cell_note)
    out += _pooled(ctx, "structural_flag", P.structural_flags(c, max_len=L), int(d["structural_flag"]),
                   "cells = flag_type x domain; flag types " + ", ".join(P.STRUCTURAL_FLAG_TYPES))
    return out


# --------------------------------------------------------------------------------------------
# assembly
# --------------------------------------------------------------------------------------------


def resize_targets(ctx: Ctx, picks: list[Picked], queue: str, max_len: int) -> None:
    """Give controls and speaker-change items target lengths drawn (seeded, per item) from the empirical
    target lengths of the queue's other non-control items, so length never reveals the stratum.

    Each such item reserved a larger region during selection (cross-queue de-duplication was done on that
    region), so cutting the final target inside it can never create a collision.
      window       : uniform position inside the reserved region
      speech_point : the sampled speech instant stays inside the target (uniform position)
      change       : the speaker-change point sits at a seeded 20-80 % offset inside the target
    """
    ref = sorted(p.target_end - p.target_start for p in picks if p.resize is None and not p.is_control)
    if not ref:
        ctx.rep.note(f"{queue}: no non-control reference lengths; control/speaker-change targets keep their "
                     f"reserved length (capped at {max_len / 100:g} s)")
    for p in picks:
        if p.resize is None:
            continue
        r0, r1 = p.target_start, p.target_end
        rng = np.random.default_rng(stable_seed(ctx.seed, queue, "target_length", p.cand.recording_id,
                                                p.cand.region_start, p.cand.region_end, p.cand.source_ref))
        length = int(ref[int(rng.integers(0, len(ref)))]) if ref else max_len
        length = max(1, min(length, r1 - r0, max_len))
        if p.resize == "window":
            s = r0 + int(rng.integers(0, r1 - r0 - length + 1))
        elif p.resize == "speech_point":
            t = int(p.cand.point)
            lo, hi = max(r0, t - length + 1), min(r1 - length, t)
            s = int(rng.integers(lo, hi + 1))
        elif p.resize == "change":
            c = int(p.cand.point)
            length = max(1, min(length, 5 * (c - r0), 5 * (r1 - c)))
            f_lo, f_hi = max(0.2, 1 - (r1 - c) / length), min(0.8, (c - r0) / length)
            f = f_lo + max(0.0, f_hi - f_lo) * float(rng.random())  # float noise can give f_lo > f_hi by 1e-16
            s = c - int(round(f * length))
            s = min(max(s, r0), r1 - length)
        else:
            raise ValueError(p.resize)
        p.target_start, p.target_end = s, s + length


def _rows(picks: list[Picked], queue: str, ctx_cs: int, corpus: Corpus) -> list[dict]:
    rows = []
    for p in picks:
        rec = corpus.recs[p.cand.recording_id]
        ts, te = p.target_start, p.target_end
        cs0, cs1 = max(0, ts - ctx_cs), min(rec.duration_cs, te + ctx_cs)
        rows.append(dict(
            queue=queue, recording_id=rec.recording_id, domain=rec.domain,
            target_start_cs=ts, target_end_cs=te, target_duration_cs=te - ts,
            clip_start_cs=cs0, clip_end_cs=cs1,
            stratum=p.stratum, selection_reason=p.reason, inclusion_prob=float(p.inclusion_prob),
            is_control=bool(p.is_control), in_double_review=False, source_ref=p.cand.source_ref,
        ))
    return rows


def _assign_ids(rows: list[dict], queue: str, seed: int) -> list[dict]:
    rows = sorted(rows, key=lambda r: (natural_key(r["recording_id"]), r["target_start_cs"], r["target_end_cs"],
                                       r["stratum"], r["source_ref"] or ""))
    perm = np.random.default_rng(stable_seed(seed, queue, "presentation_order")).permutation(len(rows))
    for order, idx in enumerate(perm):
        rows[idx]["review_id"] = f"{ID_PREFIX[queue]}{order + 1:04d}"
        rows[idx]["order_index"] = order
    return rows


def _double_review(df: pd.DataFrame, dcfg: Any, seed: int, rep: Report) -> pd.DataFrame:
    df = df.copy()
    for queue, n_total, n_ctrl in ((DA, int(dcfg["from_deep"]), int(dcfg["from_deep_controls"])),
                                   (OV, int(dcfg["from_overlap"]), int(dcfg["from_overlap_controls"]))):
        sub = df[df["queue"] == queue].sort_values("review_id", kind="mergesort")
        ctrl, non = sub[sub["is_control"]], sub[~sub["is_control"]]
        rng = np.random.default_rng(stable_seed(seed, "double_review", queue))
        k_c = min(n_ctrl, len(ctrl))
        pick_c = list(ctrl["review_id"].iloc[np.sort(rng.permutation(len(ctrl))[:k_c])])
        k_n = min(n_total - k_c, len(non))
        pick_n = list(non["review_id"].iloc[np.sort(rng.permutation(len(non))[:k_n])])
        if k_c + k_n < n_total:  # top up from the other group if one ran short
            rest_c = [r for r in ctrl["review_id"] if r not in pick_c]
            pick_c += rest_c[: n_total - k_c - k_n]
        chosen = set(pick_c) | set(pick_n)
        df.loc[df["review_id"].isin(chosen), "in_double_review"] = True
        n_ctrl_got = int(df[df["review_id"].isin(chosen)]["is_control"].sum())
        rep.add("double_review", f"from_{queue}", len(sub), n_total, len(chosen),
                note=f"{n_ctrl_got} control(s) (requested {n_ctrl}); seeded, hidden from the Perceptual Reviewer")
        if n_ctrl_got < n_ctrl:
            rep.note(f"SHORTFALL double_review/{queue}: {n_ctrl_got} controls < {n_ctrl}")
    return df


def double_review_order(internal: pd.DataFrame, seed: int) -> pd.DataFrame:
    """Rows of the double-review subset in their (seeded) presentation order, order_index reset."""
    sub = internal[internal["in_double_review"]].sort_values("review_id", kind="mergesort").reset_index(drop=True)
    perm = np.random.default_rng(stable_seed(seed, "double_review", "presentation_order")).permutation(len(sub))
    out = sub.iloc[perm].reset_index(drop=True)
    out["order_index"] = np.arange(len(out), dtype=np.int64)
    return out


def build_queues(corpus: Corpus, scfg: Any, turns_cfg: Any) -> tuple[pd.DataFrame, Report]:
    seed = int(scfg["seed"])
    ctx = Ctx(corpus=corpus, seed=seed, scfg=scfg, turns_cfg=turns_cfg)
    for n in corpus.notes:
        ctx.rep.note(n)
    quick = quick_scan(ctx)
    deep = deep_controls(ctx)
    over = overlap_validation(ctx)
    deep += deep_rest(ctx)
    resize_targets(ctx, over, OV, sec_to_cs(float(scfg["overlap_validation"]["max_target_sec"])))
    resize_targets(ctx, deep, DA, sec_to_cs(float(scfg["deep_audit"]["max_target_sec"])))
    rs = [p for p in deep if p.stratum == "random_speech_control"]
    if rs and ctx.speech_total_cs:  # P(instant covered) ~ total drawn target length / speech time
        prob = min(1.0, sum(p.target_end - p.target_start for p in rs) / ctx.speech_total_cs)
        for p in rs:
            p.inclusion_prob = prob

    rows: list[dict] = []
    rows += _assign_ids(_rows(quick, QS, 0, corpus), QS, seed)
    rows += _assign_ids(_rows(deep, DA, sec_to_cs(float(scfg["deep_audit"]["context_sec"])), corpus), DA, seed)
    rows += _assign_ids(_rows(over, OV, sec_to_cs(float(scfg["overlap_validation"]["context_sec"])), corpus), OV, seed)
    df = pd.DataFrame(rows, columns=[c for c in QUEUE_INTERNAL.names if not c.endswith("_sec")])
    for c in ("target_start", "target_end", "target_duration", "clip_start", "clip_end"):
        df[f"{c}_sec"] = df[f"{c}_cs"] / 100
    for c in df.columns:
        if c.endswith("_cs") or c == "order_index":
            df[c] = df[c].astype("int64")
    df["is_control"] = df["is_control"].astype(bool)
    df["in_double_review"] = df["in_double_review"].astype(bool)
    df = _double_review(df, scfg["double_review"], seed, ctx.rep)
    return df[QUEUE_INTERNAL.names], ctx.rep
