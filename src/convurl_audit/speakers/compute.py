"""A3 core: turn merging, turn-gap sensitivity, per-speaker exposure and summaries.

All arithmetic is in integer centiseconds; ``*_sec`` columns are ``cs / 100``.
Inputs are A2 ``segments`` (only structurally valid rows with a speaker id are used) and the A4
FULL-scope ``activity_atoms`` / ``overlap_events`` / ``pairwise_overlap`` tables.
"""
from __future__ import annotations

from collections import defaultdict
from statistics import median

import pandas as pd

from ..common import schemas as S
from ..common.ids import domain_of, natural_key, sanitize_id

CORPUS = "ALL"  # recording_id used for corpus-total rows in the sensitivity table
BUCKETS = ("mostly_clean", "moderate", "heavy")  # overlap_ratio < 5% / 5-20% / > 20%


def sec_to_cs(sec: float) -> int:
    return int(round(float(sec) * 100))


def valid_segments(segments: pd.DataFrame) -> pd.DataFrame:
    seg = segments[segments["structurally_valid"].astype(bool) & segments["speaker_local_id"].notna()]
    seg = seg.assign(start_cs=seg["start_cs"].astype("int64"), end_cs=seg["end_cs"].astype("int64"))
    return seg.sort_values(["recording_id", "speaker_local_id", "start_cs", "end_cs"], kind="mergesort")


def merge_intervals(intervals: list[tuple[int, int]], gap_cs: int) -> list[tuple[int, int, int]]:
    """Merge sorted (start, end) when next.start - current.end <= gap_cs -> (start, end, num_merged)."""
    out: list[list[int]] = []
    for s, e in sorted(intervals):
        if out and s - out[-1][1] <= gap_cs:
            out[-1][1] = max(out[-1][1], e)
            out[-1][2] += 1
        else:
            out.append([s, e, 1])
    return [tuple(x) for x in out]


def _speaker_intervals(seg: pd.DataFrame) -> dict[tuple[str, str], list[tuple[int, int]]]:
    d: dict[tuple[str, str], list[tuple[int, int]]] = defaultdict(list)
    for r, spk, s, e in zip(seg["recording_id"], seg["speaker_local_id"], seg["start_cs"], seg["end_cs"]):
        d[(str(r), str(spk))].append((int(s), int(e)))
    return d


def _key(rs: tuple[str, str]) -> tuple:
    return natural_key(rs[0]), natural_key(rs[1])


def build_turns(segments: pd.DataFrame, merge_gap_sec: float) -> pd.DataFrame:
    gap = sec_to_cs(merge_gap_sec)
    rows = []
    for (rid, spk), iv in sorted(_speaker_intervals(valid_segments(segments)).items(), key=lambda kv: _key(kv[0])):
        for n, (s, e, k) in enumerate(merge_intervals(iv, gap), start=1):
            rows.append({"turn_id": f"{sanitize_id(rid)}__{spk}__t{n:04d}", "recording_id": rid,
                         "speaker_local_id": spk, "start_cs": s, "start_sec": s / 100, "end_cs": e,
                         "end_sec": e / 100, "duration_cs": e - s, "duration_sec": (e - s) / 100,
                         "num_segments": k, "merge_gap_sec": gap / 100})
    if not rows:
        return S.empty_frame(S.TURNS)
    return pd.DataFrame(rows)


def turn_sensitivity(segments: pd.DataFrame, gaps_sec, short_turn_sec: float, long_turn_sec: float,
                     recording_ids: list[str]) -> pd.DataFrame:
    """Raw valid-segment count vs merged-turn count per recording (and corpus) at each gap."""
    iv = _speaker_intervals(valid_segments(segments))
    short_cs, long_cs = sec_to_cs(short_turn_sec), sec_to_cs(long_turn_sec)
    rows = []
    for gap_sec in gaps_sec:
        gap = sec_to_cs(gap_sec)
        per_rec: dict[str, list[int]] = {r: [] for r in recording_ids}
        nseg: dict[str, int] = {r: 0 for r in recording_ids}
        for (rid, _spk), ivs in iv.items():
            if rid not in per_rec:
                continue
            nseg[rid] += len(ivs)
            per_rec[rid].extend(e - s for s, e, _ in merge_intervals(ivs, gap))
        groups = [(r, per_rec[r], nseg[r]) for r in sorted(recording_ids, key=natural_key)]
        groups.append((CORPUS, [d for r in recording_ids for d in per_rec[r]], sum(nseg.values())))
        for rid, durs, n in groups:
            rows.append({
                "recording_id": rid, "merge_gap_sec": gap / 100, "num_segments": n, "num_turns": len(durs),
                "segments_per_turn": n / len(durs) if durs else None,
                "short_turns": sum(d < short_cs for d in durs), "long_turns": sum(d > long_cs for d in durs),
                "median_turn_sec": median(durs) / 100 if durs else None,
                "mean_turn_sec": sum(durs) / len(durs) / 100 if durs else None,
                "short_turn_sec": short_cs / 100, "long_turn_sec": long_cs / 100,
                "merge_rule": merge_rule(gap / 100),
            })
    return pd.DataFrame(rows)


def speaker_occurrences(segments: pd.DataFrame, atoms: pd.DataFrame, events: pd.DataFrame,
                        pairwise: pd.DataFrame, turns: pd.DataFrame) -> pd.DataFrame:
    """One row per (recording, speaker) with >= 1 valid segment; FULL-scope atoms/events/pairwise."""
    iv = _speaker_intervals(valid_segments(segments))
    clean: dict[tuple, int] = defaultdict(int)
    ov2: dict[tuple, int] = defaultdict(int)
    ov3: dict[tuple, int] = defaultdict(int)
    for rid, s, e, n, ids in zip(atoms["recording_id"], atoms["start_cs"], atoms["end_cs"],
                                 atoms["active_speaker_count"], atoms["speaker_ids"]):
        d, n = int(e) - int(s), int(n)
        for spk in ids:
            (clean if n == 1 else ov2 if n == 2 else ov3)[(str(rid), str(spk))] += d
    n_events: dict[tuple, int] = defaultdict(int)
    for rid, ids in zip(events["recording_id"], events["speaker_ids"]):
        for spk in ids:
            n_events[(str(rid), str(spk))] += 1
    co: dict[tuple, set] = defaultdict(set)
    for rid, a, b, c in zip(pairwise["recording_id"], pairwise["speaker_a"], pairwise["speaker_b"],
                            pairwise["overlap_cs"]):
        if int(c) > 0:
            co[(str(rid), str(a))].add(str(b))
            co[(str(rid), str(b))].add(str(a))
    tdur: dict[tuple, list[int]] = defaultdict(list)
    for rid, spk, d in zip(turns["recording_id"], turns["speaker_local_id"], turns["duration_cs"]):
        tdur[(str(rid), str(spk))].append(int(d))

    rows = []
    for k in sorted(iv, key=_key):
        total = sum(e - s for s, e, _ in merge_intervals(iv[k], 0))
        o = ov2[k] + ov3[k]
        if clean[k] + o != total:
            raise AssertionError(f"{k}: atoms give clean {clean[k]} + overlap {o} != union {total} cs")
        td = tdur[k]
        rows.append({
            "recording_id": k[0], "speaker_local_id": k[1],
            "total_speech_cs": total, "total_speech_sec": total / 100,
            "clean_speech_cs": total - o, "clean_speech_sec": (total - o) / 100,
            "overlap_speech_cs": o, "overlap_speech_sec": o / 100,
            "overlap_ratio": o / total, "overlap_2spk_sec": ov2[k] / 100, "overlap_3plus_sec": ov3[k] / 100,
            "num_segments": len(iv[k]), "turn_count": len(td),
            "mean_turn_sec": sum(td) / len(td) / 100, "median_turn_sec": median(td) / 100,
            "num_overlap_events": n_events[k], "num_unique_co_speakers": len(co[k]),
        })
    if not rows:
        return S.empty_frame(S.SPEAKER_OCCURRENCES)
    df = pd.DataFrame(rows)
    rec_total = df.groupby("recording_id")["total_speech_cs"].transform("sum")
    df["speech_share"] = df["total_speech_cs"] / rec_total
    ranks = {}
    for rid, g in df.groupby("recording_id", sort=False):
        order = sorted(zip(g["total_speech_cs"], g["speaker_local_id"]), key=lambda t: (-t[0], natural_key(t[1])))
        ranks.update({(rid, spk): i for i, (_, spk) in enumerate(order, start=1)})
    df["dominance_rank"] = [ranks[(r, s)] for r, s in zip(df["recording_id"], df["speaker_local_id"])]
    df["possible_global_speaker_id"] = pd.Series([None] * len(df), dtype="string")
    df["possible_repeat_speaker"] = pd.Series([None] * len(df), dtype="boolean")
    df["identity_confidence"] = pd.Series([None] * len(df), dtype="float64")
    return df


def exposure_bucket(overlap_cs: int, total_cs: int) -> str:
    if overlap_cs * 100 < 5 * total_cs:
        return "mostly_clean"
    return "heavy" if overlap_cs * 100 > 20 * total_cs else "moderate"


def merge_rule(gap_sec: float) -> str:
    """Human-readable turn-merge rule (inclusive: 196 same-speaker gaps are exactly 0.10 s)."""
    return f"merged when gap <= {gap_sec:g} s"


def speaker_summary(occ: pd.DataFrame, split_of: dict[str, str],
                    merge_gap_sec: float | None = None) -> pd.DataFrame:
    """Readable per-speaker table (sorted naturally). turn_* columns use turns merged when gap <= merge_gap_sec."""
    rows = []
    for r in occ.itertuples(index=False):
        rows.append({
            "recording_id": r.recording_id, "domain": domain_of(r.recording_id),
            "split": split_of.get(r.recording_id), "speaker_local_id": r.speaker_local_id,
            "dominance_rank": r.dominance_rank, "speech_share": round(r.speech_share, 4),
            "total_speech_sec": r.total_speech_sec, "clean_speech_sec": r.clean_speech_sec,
            "overlap_speech_sec": r.overlap_speech_sec, "overlap_ratio": round(r.overlap_ratio, 4),
            "exposure_bucket": exposure_bucket(r.overlap_speech_cs, r.total_speech_cs),
            "overlap_2spk_sec": r.overlap_2spk_sec, "overlap_3plus_sec": r.overlap_3plus_sec,
            "num_segments": r.num_segments, "turn_count": r.turn_count,
            "mean_turn_sec": round(r.mean_turn_sec, 3), "median_turn_sec": r.median_turn_sec,
            **({} if merge_gap_sec is None else {"turn_merge_rule": merge_rule(merge_gap_sec)}),
            "num_overlap_events": r.num_overlap_events, "num_unique_co_speakers": r.num_unique_co_speakers,
        })
    cols = ["recording_id", "domain", "split", "speaker_local_id", "dominance_rank"]
    df = pd.DataFrame(rows, columns=None if rows else cols)
    if len(df):
        df = df.sort_values(["recording_id", "speaker_local_id"],
                            key=lambda s: s.map(natural_key), kind="mergesort").reset_index(drop=True)
    return df


def corpus_stats(occ: pd.DataFrame, recording_ids: list[str]) -> pd.DataFrame:
    """Long table (scope, metric, value): scope = ALL / politics / scholar."""
    rows = []
    occ = occ.assign(domain=[domain_of(r) for r in occ["recording_id"]],
                     bucket=[exposure_bucket(o, t) for o, t in zip(occ["overlap_speech_cs"], occ["total_speech_cs"])])
    scopes = [(CORPUS, occ, recording_ids)]
    for dom in sorted({domain_of(r) for r in recording_ids}):
        scopes.append((dom, occ[occ["domain"] == dom], [r for r in recording_ids if domain_of(r) == dom]))
    for scope, g, rids in scopes:
        def add(metric, value):
            rows.append({"scope": scope, "metric": metric, "value": value})
        per_rec = g.groupby("recording_id").size()
        annotated = [r for r in rids if r in per_rec.index]
        add("num_recordings", len(rids))
        add("num_recordings_with_speakers", len(annotated))
        add("num_speaker_occurrences", len(g))
        if len(per_rec):
            add("speakers_per_recording_min", int(per_rec.min()))
            add("speakers_per_recording_median", float(per_rec.median()))
            add("speakers_per_recording_mean", round(float(per_rec.mean()), 4))
            add("speakers_per_recording_max", int(per_rec.max()))
        add("total_speech_sec", int(g["total_speech_cs"].sum()) / 100)
        add("clean_speech_sec", int(g["clean_speech_cs"].sum()) / 100)
        add("overlap_speech_sec", int(g["overlap_speech_cs"].sum()) / 100)
        for b in BUCKETS:
            add(f"speakers_{b}", int((g["bucket"] == b).sum()))
        dom1 = g[g["dominance_rank"] == 1]
        add("recordings_speaker_1_not_dominant", int((dom1["speaker_local_id"] != "speaker_1").sum()))
        if len(dom1):
            add("dominant_speech_share_median", round(float(dom1["speech_share"].median()), 4))
            add("dominant_speech_share_max", round(float(dom1["speech_share"].max()), 4))
        for thr in (60, 300, 600):
            add(f"speakers_total_speech_ge_{thr}s", int((g["total_speech_cs"] >= thr * 100).sum()))
            add(f"speakers_clean_speech_ge_{thr}s", int((g["clean_speech_cs"] >= thr * 100).sum()))
        add("speakers_no_overlap", int((g["overlap_speech_cs"] == 0).sum()))
    return pd.DataFrame(rows, columns=["scope", "metric", "value"])
