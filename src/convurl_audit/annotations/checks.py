"""Structural annotation QC: parsed RTTM/UEM records -> segments, flags, summary, UEM tables.

Pure and in-memory (no filesystem access). All arithmetic on annotation times is in integer
centiseconds; audio durations are exact ``Fraction`` seconds (frames / sample_rate), so threshold
comparisons are exact. Rules (frozen; see the A2 brief / CLAUDE.md §9.2-9.3):

Per row
  MALFORMED_LINE       wrong field count / non-SPEAKER type / unparseable number / missing id.
                       The row is kept in segments iff recording id + start + duration are readable.
  MISSING_SPEAKER_ID   speaker token is <NA>/empty/absent.
  TIMESTAMP_PRECISION  >2 decimals; the lenient-rounded value is stored.
  NEGATIVE_START       start < 0.
  ZERO_DURATION        duration <= 0 (details.negative=true when < 0).
  OUT_OF_BOUNDS        end > audio duration. LOW (segment stays valid) when end <= duration + tol,
                       otherwise HIGH (invalid).
  DUPLICATE_ROW        identical (recording, speaker, start, end) -> every copy after the first in
                       file order (split order, then line) is flagged and invalid.
  structurally_valid = no invalidating flag on the row (OUT_OF_BOUNDS LOW does not invalidate).

Among valid segments
  SAME_SPEAKER_SELF_OVERLAP  one per overlapping same-speaker pair (strictly positive intersection,
                             touching is not overlap); interval = intersection; both stay valid.
  SHORT_SEGMENT              0 < duration < short_segment_sec.
  exact_dup_group            identical (start, end) shared by >= 2 distinct speakers.

Per recording (valid segments)
  RTTM_BEYOND_UEM            annotated_end > uem_end (LOW if overshoot <= uem_tol_sec else MEDIUM).
  UEM_SHORTER_THAN_AUDIO     audio - uem_end > uem_tol_sec.
  UNANNOTATED_TAIL           audio - annotated_end > unannotated_tail_sec.
  LONG_INTERNAL_GAP          each gap in the union of valid speech > long_gap_sec.
  IDENTICAL_INTERVAL_OVERLAP_CONVENTION (INFO)  cross-speaker overlap exists and 100% of it is
                             covered by exact_dup groups.
  MISSING_RTTM / MISSING_UEM known recording without RTTM rows / UEM rows (a recording whose RTTM rows
                             are all malformed has rows: it gets MALFORMED_LINE only).

flag_id = stable_id of the flag's content; a (practically impossible) collision is disambiguated
deterministically instead of failing the stage (see _Flags._unique_ids).

Different-speaker overlap is never flagged.
"""
from __future__ import annotations

import json
import logging
from collections import defaultdict
from dataclasses import dataclass
from fractions import Fraction
from typing import Iterable, Mapping

import pandas as pd

from ..common import schemas as S
from ..common.ids import natural_key, sanitize_id, stable_id
from ..common.timecodes import sec_to_cs
from .parse import Issue, RttmRecord, UemRecord

log = logging.getLogger("convurl_audit.annotations")

SOURCE = "annotations"

UEM_TABLE = S.UEM  # frozen in common/schemas.py (QA finding M2)


@dataclass(frozen=True)
class Thresholds:
    short_segment_cs: int
    long_gap_cs: int
    unannotated_tail_cs: int
    uem_tol_cs: int
    out_of_bounds_tol_cs: int

    @classmethod
    def from_mapping(cls, a: Mapping) -> "Thresholds":
        return cls(
            short_segment_cs=sec_to_cs(float(a["short_segment_sec"])),
            long_gap_cs=sec_to_cs(float(a["long_gap_sec"])),
            unannotated_tail_cs=sec_to_cs(float(a["unannotated_tail_sec"])),
            uem_tol_cs=sec_to_cs(float(a["uem_tol_sec"])),
            out_of_bounds_tol_cs=sec_to_cs(float(a["out_of_bounds_tol_sec"])),
        )


@dataclass
class AnalysisResult:
    segments: pd.DataFrame
    flags: pd.DataFrame
    summary: pd.DataFrame
    uem: pd.DataFrame


def details_json(d: dict) -> str:
    return json.dumps(d, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _sec(cs: int | None) -> float | None:
    return None if cs is None else cs / 100


def _frac_sec(x: Fraction | None) -> float | None:
    return None if x is None else float(x)


def _cs_frac(cs: int) -> Fraction:
    return Fraction(cs, 100)


class _Flags:
    def __init__(self) -> None:
        self.rows: list[dict] = []

    def add(self, flag_type: str, recording_id: str | None, *, start: float | None = None,
            end: float | None = None, speaker: str | None = None, segment_id: str | None = None,
            severity: str | None = None, details: dict | None = None, disambig: str = "") -> None:
        if flag_type not in S.FLAG_TYPES:
            raise ValueError(flag_type)
        self.rows.append({
            "flag_id": stable_id(recording_id, flag_type, start, end, speaker, segment_id, disambig),
            "recording_id": recording_id,
            "start_sec": start,
            "end_sec": end,
            "speaker_id": speaker,
            "flag_type": flag_type,
            "severity": severity or S.DEFAULT_SEVERITY[flag_type],
            "source": SOURCE,
            "details": details_json(details or {}),
            "segment_id": segment_id,
        })

    def frame(self) -> pd.DataFrame:
        if not self.rows:
            return S.empty_frame(S.ANNOTATION_FLAGS)
        df = pd.DataFrame(self._unique_ids(), columns=S.ANNOTATION_FLAGS.names)
        for c in ("start_sec", "end_sec"):
            df[c] = df[c].astype("float64")
        for c in ("flag_id", "recording_id", "speaker_id", "flag_type", "severity", "source",
                  "details", "segment_id"):
            df[c] = df[c].astype("object")
        return df

    def _unique_ids(self) -> list[dict]:
        """Rows with collision-free flag_ids. The first row (in the deterministic add order) keeps its
        stable_id; a later colliding row gets stable_id(original, "collision", k) for the smallest free k.
        Rows without collisions (all real-data flags) are unchanged."""
        seen: set[str] = set()
        out = []
        for row in self.rows:
            fid, k = row["flag_id"], 0
            while fid in seen:
                k += 1
                fid = stable_id(row["flag_id"], "collision", k)
            if k:
                log.warning("flag_id collision for %s %s; disambiguated %s -> %s",
                            row["recording_id"], row["flag_type"], row["flag_id"], fid)
            seen.add(fid)
            out.append({**row, "flag_id": fid})
        return out


# --------------------------------------------------------------------------------------------
# interval helpers (integer cs, half-open)
# --------------------------------------------------------------------------------------------


def union(intervals: Iterable[tuple[int, int]]) -> list[tuple[int, int]]:
    """Merge intervals; touching intervals are merged."""
    out: list[list[int]] = []
    for s, e in sorted(i for i in intervals if i[1] > i[0]):
        if out and s <= out[-1][1]:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return [(s, e) for s, e in out]


def internal_gaps(merged: list[tuple[int, int]]) -> list[tuple[int, int]]:
    return [(merged[i][1], merged[i + 1][0]) for i in range(len(merged) - 1)]


def multi_speaker_intervals(segs: list[tuple[int, int, str]]) -> list[tuple[int, int]]:
    """Maximal intervals where >= 2 distinct speakers are active (exact sweep)."""
    events: dict[int, list[tuple[int, str]]] = defaultdict(list)
    for s, e, spk in segs:
        if e > s:
            events[s].append((1, spk))
            events[e].append((-1, spk))
    active: dict[str, int] = defaultdict(int)
    out: list[tuple[int, int]] = []
    prev_t, prev_multi = None, False
    for t in sorted(events):
        if prev_multi and prev_t is not None and t > prev_t:
            out.append((prev_t, t))
        for delta, spk in events[t]:
            active[spk] += delta
            if active[spk] == 0:
                del active[spk]
        prev_t, prev_multi = t, len(active) >= 2
    return union(out)


def measure(intervals: Iterable[tuple[int, int]]) -> int:
    return sum(e - s for s, e in intervals)


def subtract(a: list[tuple[int, int]], b: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """a minus b, both merged & sorted."""
    out, j = [], 0
    for s, e in a:
        cur = s
        while j < len(b) and b[j][1] <= cur:
            j += 1
        k = j
        while k < len(b) and b[k][0] < e:
            if b[k][0] > cur:
                out.append((cur, b[k][0]))
            cur = max(cur, b[k][1])
            k += 1
        if cur < e:
            out.append((cur, e))
    return out


def overlapping_pairs(segs: list[tuple[int, int, int]]) -> Iterable[tuple[int, int]]:
    """Yield (i, j) index pairs with strictly positive intersection. segs = (start, end, idx)."""
    order = sorted(segs)
    for a in range(len(order)):
        s1, e1, i1 = order[a]
        for b in range(a + 1, len(order)):
            s2, e2, i2 = order[b]
            if s2 >= e1:
                break
            if min(e1, e2) > s2:
                yield i1, i2


# --------------------------------------------------------------------------------------------
# main analysis
# --------------------------------------------------------------------------------------------


def _issue_flag(flags: _Flags, iss: Issue, rec_id, start, end, speaker, segment_id, where: dict,
                disambig: str = "") -> None:
    flags.add(iss.flag_type, rec_id, start=start, end=end, speaker=speaker, segment_id=segment_id,
              details={**iss.details, **where}, disambig=disambig)


def analyze(
    rttm_records: list[RttmRecord],
    uem_records: list[UemRecord],
    known_splits: Mapping[str, str],
    audio_durations: Mapping[str, Fraction | None],
    th: Thresholds,
    split_order: tuple[str, ...] = S.SPLITS,
) -> AnalysisResult:
    """Run every structural check.

    known_splits: recording_id -> split for every recording known from lst / inventory (used for
    MISSING_RTTM / MISSING_UEM and the summary split). audio_durations: exact seconds or None.
    """
    flags = _Flags()
    split_rank = {s: i for i, s in enumerate(split_order)}

    # ---------------- UEM ----------------
    uem_by_rec: dict[str, dict] = {}
    for u in sorted(uem_records, key=lambda r: (split_rank.get(r.split, 99), r.source, r.line)):
        where = {"file": u.source, "line": u.line}
        for iss in u.issues:
            _issue_flag(flags, iss, u.recording_id, None, None, None, None, where,
                        disambig=f"{u.source}:{u.line}:{iss.flag_type}")
        if not u.usable:
            continue
        cur = uem_by_rec.get(u.recording_id)
        if cur is None:
            uem_by_rec[u.recording_id] = {"recording_id": u.recording_id, "split": u.split,
                                          "uem_start_cs": u.start_cs, "uem_end_cs": u.end_cs,
                                          "uem_path": u.source, "uem_line": u.line, "num_uem_rows": 1}
        else:
            log.warning("several UEM rows for %s; using min start / max end", u.recording_id)
            cur["uem_start_cs"] = min(cur["uem_start_cs"], u.start_cs)
            cur["uem_end_cs"] = max(cur["uem_end_cs"], u.end_cs)
            cur["num_uem_rows"] += 1

    # ---------------- RTTM rows ----------------
    records = sorted(rttm_records, key=lambda r: (split_rank.get(r.split, 99), r.source, r.line))
    rows: list[dict] = []
    seg_ids_seen: set[str] = set()
    for r in records:
        where = {"file": r.source, "line": r.line}
        if not r.kept:
            for iss in r.issues:
                _issue_flag(flags, iss, r.recording_id, None, None, r.speaker, None, where,
                            disambig=f"{r.source}:{r.line}:{iss.flag_type}")
            continue
        safe = sanitize_id(r.recording_id)
        seg_id = f"{safe}__{r.line:05d}"
        if seg_id in seg_ids_seen:  # same recording, same line number, different split file
            seg_id = f"{seg_id}__{r.split}"
            log.warning("segment_id collision for %s line %d; suffixing split", r.recording_id, r.line)
        seg_ids_seen.add(seg_id)
        rows.append({"rec": r, "segment_id": seg_id, "invalid": set(), "start": r.start_cs,
                     "end": r.end_cs, "dur": r.dur_cs, "speaker": r.speaker})

    # recordings named by any RTTM row, even an unparseable one (MISSING_RTTM only when there are none)
    rttm_seen = {r.recording_id for r in records if r.recording_id is not None}
    by_rec: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        by_rec[row["rec"].recording_id].append(row)

    seg_out: list[dict] = []
    summaries: list[dict] = []
    all_ids = sorted(set(known_splits) | set(by_rec) | set(uem_by_rec), key=natural_key)

    for rec_id in all_ids:
        rrows = by_rec.get(rec_id, [])
        uem = uem_by_rec.get(rec_id)
        audio = audio_durations.get(rec_id)
        audio_cs = None if audio is None else audio * 100  # Fraction, exact

        # ---- per-row checks
        for row in rrows:
            r: RttmRecord = row["rec"]
            sid, spk = row["segment_id"], row["speaker"]
            s, e, d = row["start"], row["end"], row["dur"]
            where = {"file": r.source, "line": r.line}
            kw = dict(start=_sec(s), end=_sec(e), speaker=spk, segment_id=sid)
            for iss in r.issues:
                _issue_flag(flags, iss, rec_id, kw["start"], kw["end"], spk, sid, where,
                            disambig=iss.flag_type)
                row["invalid"].add(iss.flag_type)
            if spk is None:
                flags.add("MISSING_SPEAKER_ID", rec_id, details=where, **kw)
                row["invalid"].add("MISSING_SPEAKER_ID")
            if s < 0:
                flags.add("NEGATIVE_START", rec_id, details={**where, "start_sec": s / 100}, **kw)
                row["invalid"].add("NEGATIVE_START")
            if d <= 0:
                flags.add("ZERO_DURATION", rec_id,
                          details={**where, "duration_sec": d / 100, "negative": d < 0}, **kw)
                row["invalid"].add("ZERO_DURATION")
            if audio_cs is not None and e > audio_cs:
                over = float((_cs_frac(e) - audio))
                within = e <= audio_cs + th.out_of_bounds_tol_cs
                flags.add("OUT_OF_BOUNDS", rec_id, severity="LOW" if within else "HIGH",
                          details={**where, "audio_duration_sec": float(audio),
                                   "overshoot_sec": round(over, 6), "within_tolerance": within}, **kw)
                if not within:
                    row["invalid"].add("OUT_OF_BOUNDS")

        # ---- duplicates (file order)
        first_by_key: dict[tuple, dict] = {}
        for row in rrows:
            key = (row["speaker"], row["start"], row["end"])
            if key in first_by_key:
                orig = first_by_key[key]
                flags.add("DUPLICATE_ROW", rec_id, start=_sec(row["start"]), end=_sec(row["end"]),
                          speaker=row["speaker"], segment_id=row["segment_id"],
                          details={"file": row["rec"].source, "line": row["rec"].line,
                                   "duplicate_of_segment_id": orig["segment_id"],
                                   "duplicate_of_line": orig["rec"].line})
                row["invalid"].add("DUPLICATE_ROW")
            else:
                first_by_key[key] = row

        valid = [row for row in rrows if not (row["invalid"] & S.INVALIDATING_FLAGS)]

        # ---- same-speaker self overlap
        by_spk: dict[str, list[int]] = defaultdict(list)
        for i, row in enumerate(valid):
            by_spk[row["speaker"]].append(i)
        for spk, idxs in by_spk.items():
            for i, j in overlapping_pairs([(valid[k]["start"], valid[k]["end"], k) for k in idxs]):
                a, b = sorted((valid[i], valid[j]), key=lambda x: (x["start"], x["end"], x["segment_id"]))
                s, e = max(a["start"], b["start"]), min(a["end"], b["end"])
                flags.add("SAME_SPEAKER_SELF_OVERLAP", rec_id, start=s / 100, end=e / 100, speaker=spk,
                          segment_id=a["segment_id"], disambig=b["segment_id"],
                          details={"segment_ids": [a["segment_id"], b["segment_id"]],
                                   "lines": [a["rec"].line, b["rec"].line],
                                   "overlap_sec": (e - s) / 100})

        # ---- short segments
        for row in valid:
            if 0 < row["dur"] < th.short_segment_cs:
                flags.add("SHORT_SEGMENT", rec_id, start=row["start"] / 100, end=row["end"] / 100,
                          speaker=row["speaker"], segment_id=row["segment_id"],
                          details={"line": row["rec"].line, "duration_sec": row["dur"] / 100})

        # ---- exact-duplicate interval groups (cross-speaker identical intervals)
        by_iv: dict[tuple[int, int], list[dict]] = defaultdict(list)
        for row in valid:
            by_iv[(row["start"], row["end"])].append(row)
        groups = [(iv, g) for iv, g in sorted(by_iv.items()) if len({x["speaker"] for x in g}) >= 2]
        safe = sanitize_id(rec_id)
        for n, (iv, g) in enumerate(groups, start=1):
            gid = f"{safe}__g{n:05d}"
            for row in g:
                row["dup_group"] = (gid, len(g))
        group_sizes: dict[int, int] = defaultdict(int)
        for _, g in groups:
            group_sizes[len(g)] += 1

        # ---- recording-level
        speech = union((row["start"], row["end"]) for row in valid)
        annotated_start = speech[0][0] if speech else None
        annotated_end = speech[-1][1] if speech else None
        gaps = internal_gaps(speech)
        largest_gap = max((e - s for s, e in gaps), default=None)

        if rec_id not in rttm_seen:
            flags.add("MISSING_RTTM", rec_id, details={"split": known_splits.get(rec_id)})
        if uem is None:
            flags.add("MISSING_UEM", rec_id, details={"split": known_splits.get(rec_id)})

        if uem is not None and annotated_end is not None and annotated_end > uem["uem_end_cs"]:
            over = annotated_end - uem["uem_end_cs"]
            flags.add("RTTM_BEYOND_UEM", rec_id, start=uem["uem_end_cs"] / 100, end=annotated_end / 100,
                      severity="LOW" if over <= th.uem_tol_cs else "MEDIUM",
                      details={"overshoot_sec": over / 100, "uem_end_sec": uem["uem_end_cs"] / 100,
                               "annotated_end_sec": annotated_end / 100})
        if uem is not None and audio_cs is not None and audio_cs - uem["uem_end_cs"] > th.uem_tol_cs:
            short = float(audio - _cs_frac(uem["uem_end_cs"]))
            flags.add("UEM_SHORTER_THAN_AUDIO", rec_id, start=uem["uem_end_cs"] / 100, end=float(audio),
                      details={"shortfall_sec": round(short, 6), "uem_end_sec": uem["uem_end_cs"] / 100,
                               "audio_duration_sec": float(audio)})
        tail = None
        if audio is not None and annotated_end is not None:
            tail = audio - _cs_frac(annotated_end)
            if audio_cs - annotated_end > th.unannotated_tail_cs:
                flags.add("UNANNOTATED_TAIL", rec_id, start=annotated_end / 100, end=float(audio),
                          details={"tail_sec": round(float(tail), 6), "annotated_end_sec": annotated_end / 100,
                                   "audio_duration_sec": float(audio)})
        for s, e in gaps:
            if e - s > th.long_gap_cs:
                flags.add("LONG_INTERNAL_GAP", rec_id, start=s / 100, end=e / 100,
                          details={"gap_sec": (e - s) / 100})

        multi = multi_speaker_intervals([(r_["start"], r_["end"], r_["speaker"]) for r_ in valid])
        overlap_cs = measure(multi)
        if overlap_cs > 0:
            dup_cover = union(iv for iv, _ in groups)
            uncovered = measure(subtract(multi, dup_cover))
            if uncovered == 0:
                non_identical = 0
                for i, j in overlapping_pairs([(r_["start"], r_["end"], k) for k, r_ in enumerate(valid)]):
                    a, b = valid[i], valid[j]
                    if a["speaker"] != b["speaker"] and (a["start"], a["end"]) != (b["start"], b["end"]):
                        non_identical += 1
                flags.add("IDENTICAL_INTERVAL_OVERLAP_CONVENTION", rec_id,
                          start=annotated_start / 100, end=annotated_end / 100,
                          details={"cross_speaker_overlap_sec": overlap_cs / 100,
                                   "dup_groups_by_size": {str(k): v for k, v in sorted(group_sizes.items())},
                                   "non_identical_overlapping_pairs": non_identical})

        # ---- segment rows
        for row in rrows:
            r = row["rec"]
            gid, gsize = row.get("dup_group", (None, 1))
            inside = (uem is not None and row["start"] >= uem["uem_start_cs"] and row["end"] <= uem["uem_end_cs"])
            seg_out.append({
                "segment_id": row["segment_id"], "recording_id": rec_id, "speaker_local_id": row["speaker"],
                "start_cs": row["start"], "start_sec": row["start"] / 100,
                "end_cs": row["end"], "end_sec": row["end"] / 100,
                "duration_cs": row["dur"], "duration_sec": row["dur"] / 100,
                "split": r.split, "rttm_line": r.line, "inside_uem": bool(inside),
                "source_annotation": r.source,
                "structurally_valid": not (row["invalid"] & S.INVALIDATING_FLAGS),
                "exact_dup_group_id": gid, "exact_dup_group_size": gsize,
            })

        split = (known_splits.get(rec_id)
                 or (rrows[0]["rec"].split if rrows else None)
                 or (uem["split"] if uem else None))
        summaries.append({
            "recording_id": rec_id, "split": split,
            "num_segments": len(rrows), "num_valid_segments": len(valid),
            "speaker_count": len({row["speaker"] for row in valid}),
            "uem_start_sec": _sec(uem["uem_start_cs"]) if uem else None,
            "uem_end_sec": _sec(uem["uem_end_cs"]) if uem else None,
            "annotated_start_sec": _sec(annotated_start), "annotated_end_sec": _sec(annotated_end),
            "tail_unannotated_sec": None if tail is None else round(float(tail), 6),
            "largest_internal_gap_sec": _sec(largest_gap),
            "rttm_beyond_uem_sec": (max(0, annotated_end - uem["uem_end_cs"]) / 100
                                    if uem is not None and annotated_end is not None else None),
            "audio_duration_sec": _frac_sec(audio),
            "overlap_cross_speaker_sec": overlap_cs / 100,
            "num_exact_dup_groups": len(groups),
        })

    flags_df = flags.frame()
    counts = flags_df["recording_id"].value_counts(dropna=True).to_dict() if len(flags_df) else {}
    for srow in summaries:
        srow["num_flags"] = int(counts.get(srow["recording_id"], 0))

    return AnalysisResult(
        segments=_typed(seg_out, S.SEGMENTS),
        flags=flags_df,
        summary=_typed(summaries, S.ANNOTATION_RECORDING_SUMMARY),
        uem=_typed([{**u, "uem_start_sec": u["uem_start_cs"] / 100, "uem_end_sec": u["uem_end_cs"] / 100}
                    for u in uem_by_rec.values()], UEM_TABLE),
    )


_PD = {S.STR: "object", S.I64: "int64", S.F64: "float64", S.BOOL: "bool"}


def _typed(rows: list[dict], schema: S.TableSchema) -> pd.DataFrame:
    if not rows:
        return S.empty_frame(schema)
    df = pd.DataFrame(rows)
    for c in schema.columns:
        if c.name not in df.columns:
            continue
        if c.dtype == S.I64 and c.nullable:
            df[c.name] = df[c.name].astype("Int64")
        elif c.dtype in _PD:
            df[c.name] = df[c.name].astype(_PD[c.dtype])
    cols = schema.names + [c for c in df.columns if c not in schema.names]
    return df[cols]
