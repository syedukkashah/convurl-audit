"""Independent QA oracle: exact centisecond-bitmap analysis of RTTM/UEM.

Independence rule: this module imports nothing from ``convurl_audit`` except
``convurl_audit.common.config`` / ``paths`` (only to locate the data). Parsing, interval logic,
overlap, turns, bins and structural checks are re-implemented here with a completely different
method (dense per-centisecond count arrays instead of sweep lines), so agreement with the
pipeline is meaningful evidence.

Exactness: timestamps are parsed with ``Decimal`` and converted to integer centiseconds; any value
that is not an integral number of centiseconds raises. Every quantity below is an integer count of
centisecond cells, so all results are exact.

Run as a script to write ``outputs/logs/qa/oracle_real_data.json`` and
``outputs/logs/qa/oracle_per_recording.csv``.
"""
from __future__ import annotations

import csv
import json
import re
import sys
import wave
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

# Half-open bins [lo, hi) in centiseconds.
BIN_EDGES_CS = (0, 25, 50, 100, 200, 500)  # last bin is [500, inf)
BIN_NAMES = ("<0.25", "0.25-0.50", "0.50-1.00", "1.00-2.00", "2.00-5.00", ">=5.00")
SHORT_SEGMENT_CS = 25

_SPK_RE = re.compile(r"^speaker_(\d+)$")


# ------------------------------------------------------------------------------------------------
# exact parsing
# ------------------------------------------------------------------------------------------------


class OracleParseError(ValueError):
    pass


def to_cs(text: str) -> int:
    """Exact decimal string -> integer centiseconds (raises if not representable exactly)."""
    try:
        d = Decimal(text.strip())
    except InvalidOperation as e:
        raise OracleParseError(f"not a number: {text!r}") from e
    if not d.is_finite():
        raise OracleParseError(f"non-finite: {text!r}")
    v = d * 100
    if v != v.to_integral_value():
        raise OracleParseError(f"not an integral number of centiseconds: {text!r}")
    return int(v)


def n_decimals(text: str) -> int:
    t = text.strip()
    return len(t.split(".", 1)[1]) if "." in t else 0


@dataclass(frozen=True)
class Seg:
    recording_id: str
    speaker: str
    start: int  # cs
    end: int    # cs
    split: str = ""
    line: int = 0


def parse_rttm_text(text: str, split: str = "") -> tuple[list[Seg], dict]:
    """Parse RTTM by whitespace tokens per physical line. Returns (segments, parse_stats)."""
    segs: list[Seg] = []
    stats = {"lines": 0, "non_speaker_lines": 0, "decimals": Counter(), "crlf_lines": 0,
             "bad_field_count": 0}
    for i, raw in enumerate(text.split("\n"), start=1):
        if raw.endswith("\r"):
            stats["crlf_lines"] += 1
        toks = raw.split()
        if not toks:
            continue
        stats["lines"] += 1
        if toks[0] != "SPEAKER":
            stats["non_speaker_lines"] += 1
            continue
        if len(toks) != 10:
            stats["bad_field_count"] += 1
        stats["decimals"][n_decimals(toks[3])] += 1
        stats["decimals"][n_decimals(toks[4])] += 1
        s = to_cs(toks[3])
        d = to_cs(toks[4])
        segs.append(Seg(toks[1], toks[7], s, s + d, split, i))
    stats["decimals"] = dict(stats["decimals"])
    return segs, stats


def parse_uem_text(text: str) -> dict[str, tuple[int, int]]:
    toks = text.split()
    if len(toks) % 4:
        raise OracleParseError(f"UEM token count {len(toks)} not a multiple of 4")
    out = {}
    for k in range(0, len(toks), 4):
        rid, _chan, s, e = toks[k:k + 4]
        if rid in out:
            raise OracleParseError(f"duplicate UEM row for {rid}")
        out[rid] = (to_cs(s), to_cs(e))
    return out


def parse_lst_text(text: str) -> list[str]:
    return text.split()


# ------------------------------------------------------------------------------------------------
# bitmap analysis of one recording
# ------------------------------------------------------------------------------------------------


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """Maximal runs of True in a 1-D bool array as half-open (start, end) index pairs."""
    if mask.size == 0:
        return []
    m = np.concatenate(([False], mask.astype(bool), [False]))
    d = np.diff(m.astype(np.int8))
    starts = np.flatnonzero(d == 1)
    ends = np.flatnonzero(d == -1)
    return list(zip(starts.tolist(), ends.tolist()))


def bin_of(dur_cs: int) -> int:
    b = 0
    for k, edge in enumerate(BIN_EDGES_CS):
        if dur_cs >= edge:
            b = k
    return b


def spk_sort_key(s: str):
    return tuple(int(t) if t.isdigit() else t for t in re.split(r"(\d+)", s))


@dataclass
class RecResult:
    speech_union_cs: int
    overlap_cs: int
    exactly_cs: dict  # {1: cs, 2: cs, 3: cs, "4+": cs}
    speaker_total_cs: dict
    speaker_clean_cs: dict
    speaker_overlap_cs: dict
    speaker_turns: dict  # spk -> list[(s, e)] (merge gap 0)
    speaker_overlap_events: dict  # spk -> number of overlap events the speaker takes part in
    speaker_co_speakers: dict  # spk -> sorted list of co-speakers
    pairwise_cs: dict  # (a, b) -> cs, a < b naturally, only > 0
    pairwise_events: dict  # (a, b) -> number of events in which a and b are co-active
    events: list  # list of dict(start, end, dur, max_count, min_count, speakers)
    bin_events: list
    bin_cs: list
    self_overlap_cs: dict  # spk -> cs where the speaker's own segments stack >= 2
    first_start: int | None
    last_end: int | None
    largest_internal_gap_cs: int
    internal_gaps: list = field(default_factory=list)

    def to_json(self) -> dict:
        return {
            "speech_union_cs": self.speech_union_cs,
            "overlap_cs": self.overlap_cs,
            "exactly_cs": {str(k): v for k, v in self.exactly_cs.items()},
            "speaker_total_cs": self.speaker_total_cs,
            "speaker_clean_cs": self.speaker_clean_cs,
            "speaker_overlap_cs": self.speaker_overlap_cs,
            "speaker_turn_count": {k: len(v) for k, v in self.speaker_turns.items()},
            "speaker_overlap_events": self.speaker_overlap_events,
            "speaker_co_speakers": self.speaker_co_speakers,
            "pairwise_cs": {f"{a}|{b}": v for (a, b), v in self.pairwise_cs.items()},
            "pairwise_events": {f"{a}|{b}": v for (a, b), v in self.pairwise_events.items()},
            "num_events": len(self.events),
            "events_with_max_count": dict(Counter(e["max_count"] for e in self.events)),
            "bin_events": dict(zip(BIN_NAMES, self.bin_events)),
            "bin_cs": dict(zip(BIN_NAMES, self.bin_cs)),
            "self_overlap_cs": self.self_overlap_cs,
            "first_start_cs": self.first_start,
            "last_end_cs": self.last_end,
            "largest_internal_gap_cs": self.largest_internal_gap_cs,
        }


def analyse(segments: Iterable[tuple[str, int, int]],
            clip: tuple[int, int] | None = None) -> RecResult:
    """Bitmap analysis of one recording.

    ``segments``: (speaker, start_cs, end_cs) with end > start expected; empty/negative ones are
    ignored. ``clip``: optional (lo, hi) window (UEM scope) — every cell outside it is dropped.
    """
    segs = [(str(sp), int(s), int(e)) for sp, s, e in segments]
    if clip is not None:
        lo, hi = clip
        segs = [(sp, max(s, lo), min(e, hi)) for sp, s, e in segs]
    segs = [(sp, s, e) for sp, s, e in segs if e > s]
    if any(s < 0 for _, s, _ in segs):
        raise OracleParseError("negative start not supported by the bitmap oracle")
    L = max((e for _, _, e in segs), default=0)
    speakers = sorted({sp for sp, _, _ in segs}, key=spk_sort_key)

    stack = {sp: np.zeros(L + 1, dtype=np.int32) for sp in speakers}
    for sp, s, e in segs:
        stack[sp][s] += 1
        stack[sp][e] -= 1
    masks: dict[str, np.ndarray] = {}
    self_ov: dict[str, int] = {}
    for sp in speakers:
        c = np.cumsum(stack[sp])[:L]
        masks[sp] = c >= 1
        self_ov[sp] = int((c >= 2).sum())
    count = np.zeros(L, dtype=np.int16)
    for sp in speakers:
        count += masks[sp]
    ov = count >= 2

    exactly = {1: int((count == 1).sum()), 2: int((count == 2).sum()), 3: int((count == 3).sum()),
               "4+": int((count >= 4).sum())}

    events = []
    bin_events = [0] * len(BIN_NAMES)
    bin_cs = [0] * len(BIN_NAMES)
    spk_events: dict[str, int] = {sp: 0 for sp in speakers}
    pair_events: dict[tuple[str, str], int] = defaultdict(int)
    for s, e in _runs(ov):
        win = count[s:e]
        present = [sp for sp in speakers if masks[sp][s:e].any()]
        for sp in present:
            spk_events[sp] += 1
        for i, a in enumerate(present):
            for b in present[i + 1:]:
                if (masks[a][s:e] & masks[b][s:e]).any():
                    pair_events[(a, b)] += 1
        dur = e - s
        b = bin_of(dur)
        bin_events[b] += 1
        bin_cs[b] += dur
        events.append({"start": s, "end": e, "dur": dur, "max_count": int(win.max()),
                       "min_count": int(win.min()), "speakers": present})

    total, clean, ovs, turns, co = {}, {}, {}, {}, {}
    for sp in speakers:
        m = masks[sp]
        total[sp] = int(m.sum())
        clean[sp] = int((m & (count == 1)).sum())
        ovs[sp] = int((m & ov).sum())
        turns[sp] = _runs(m)
    pairwise: dict[tuple[str, str], int] = {}
    for i, a in enumerate(speakers):
        for b in speakers[i + 1:]:
            v = int((masks[a] & masks[b]).sum())
            if v:
                pairwise[(a, b)] = v
    for sp in speakers:
        co[sp] = sorted({b for (x, b) in pairwise if x == sp} | {x for (x, b) in pairwise if b == sp},
                        key=spk_sort_key)

    active = count >= 1
    first = int(np.argmax(active)) if active.any() else None
    last = int(L - np.argmax(active[::-1])) if active.any() else None
    gaps = []
    if first is not None:
        gaps = [(s + first, e + first) for s, e in _runs(~active[first:last])]
    largest_gap = max((e - s for s, e in gaps), default=0)

    return RecResult(
        speech_union_cs=int(active.sum()), overlap_cs=int(ov.sum()), exactly_cs=exactly,
        speaker_total_cs=total, speaker_clean_cs=clean, speaker_overlap_cs=ovs, speaker_turns=turns,
        speaker_overlap_events=spk_events, speaker_co_speakers=co, pairwise_cs=pairwise,
        pairwise_events=dict(pair_events), events=events, bin_events=bin_events, bin_cs=bin_cs,
        self_overlap_cs=self_ov, first_start=first, last_end=last, largest_internal_gap_cs=largest_gap,
        internal_gaps=gaps,
    )


def segment_overlap_cs(segments: Sequence[tuple[str, int, int]], res_overlap_mask_src=None) -> list[int]:
    """For each segment, the number of its cs cells where >= 2 *distinct* speakers are active."""
    segs = [(str(sp), int(s), int(e)) for sp, s, e in segments]
    L = max((e for _, _, e in segs), default=0)
    speakers = sorted({sp for sp, _, _ in segs})
    count = np.zeros(L, dtype=np.int16)
    for sp in speakers:
        st = np.zeros(L + 1, dtype=np.int32)
        for x, s, e in segs:
            if x == sp and e > s:
                st[s] += 1
                st[e] -= 1
        count += np.cumsum(st)[:L] >= 1
    pref = np.concatenate(([0], np.cumsum(count >= 2)))
    return [int(pref[e] - pref[s]) if e > s else 0 for _, s, e in segs]


def structural(segments: Sequence[tuple[str, int, int]]) -> dict:
    """Identical-interval groups, partial overlaps, duplicates, self-overlap pairs, label facts."""
    segs = [(str(sp), int(s), int(e)) for sp, s, e in segments]
    by_iv: dict[tuple[int, int], list[str]] = defaultdict(list)
    for sp, s, e in segs:
        by_iv[(s, e)].append(sp)
    group_sizes = Counter()
    dup_rows = 0
    for spk_list in by_iv.values():
        c = Counter(spk_list)
        dup_rows += sum(v - 1 for v in c.values())
        n_distinct = len(c)
        if n_distinct >= 2:
            group_sizes[n_distinct] += 1
    # partial overlaps: cross-speaker pairs that intersect but are not identical; same-speaker
    # intersecting pairs = self-overlap
    order = sorted(range(len(segs)), key=lambda k: (segs[k][1], segs[k][2]))
    partial = 0
    self_pairs = 0
    for ii, a in enumerate(order):
        sa, s1, e1 = segs[a]
        for b in order[ii + 1:]:
            sb, s2, e2 = segs[b]
            if s2 >= e1:
                break
            if min(e1, e2) > max(s1, s2):
                if sa == sb:
                    if (s1, e1) != (s2, e2):
                        self_pairs += 1
                elif (s1, e1) != (s2, e2):
                    partial += 1
    labels = sorted({sp for sp, _, _ in segs}, key=spk_sort_key)
    nums = []
    all_std = True
    for lab in labels:
        m = _SPK_RE.match(lab)
        if m:
            nums.append(int(m.group(1)))
        else:
            all_std = False
    contiguous = all_std and sorted(nums) == list(range(1, len(labels) + 1))
    return {"identical_group_sizes": {str(k): v for k, v in sorted(group_sizes.items())},
            "partial_overlap_pairs": partial, "duplicate_rows": dup_rows,
            "self_overlap_pairs": self_pairs, "speaker_count": len(labels),
            "labels_contiguous": contiguous}


# ------------------------------------------------------------------------------------------------
# real corpus
# ------------------------------------------------------------------------------------------------


def locate_data_root() -> Path | None:
    try:
        from convurl_audit.common import paths
        from convurl_audit.common.config import load_config
        cfg = load_config()
        root = paths.data_root(cfg)
    except Exception:
        root = Path(__file__).resolve().parents[2] / "Conversations in the wild" / "CONVURL" / "CONVURL"
    return root if root.is_dir() else None


def _read_text(p: Path) -> str:
    return p.read_bytes().decode("utf-8")


def wav_duration_cs(p: Path) -> tuple[float, dict]:
    with wave.open(str(p), "rb") as w:
        nf, sr, ch, sw = w.getnframes(), w.getframerate(), w.getnchannels(), w.getsampwidth()
    return nf * 100 / sr, {"frames": nf, "sample_rate": sr, "channels": ch, "sample_width": sw}


def load_corpus(root: Path) -> dict:
    splits = {}
    segs: list[Seg] = []
    uem: dict[str, tuple[int, int]] = {}
    rttm_stats = {}
    for split in ("train", "dev", "test"):
        splits[split] = parse_lst_text(_read_text(root / f"convurl.{split}.lst"))
        s, st = parse_rttm_text(_read_text(root / f"convurl.{split}.rttm"), split)
        segs += s
        rttm_stats[split] = st
        for rid, v in parse_uem_text(_read_text(root / f"convurl.{split}.uem")).items():
            if rid in uem:
                raise OracleParseError(f"{rid} in two UEM files")
            uem[rid] = v
    wavs = {}
    wav_dir = root / "wav" / "wav"
    for p in sorted(wav_dir.glob("*.wav")):
        wavs[p.stem] = p
    return {"splits": splits, "segments": segs, "uem": uem, "rttm_stats": rttm_stats, "wavs": wavs}


def run_corpus(root: Path) -> tuple[dict, list[dict]]:
    c = load_corpus(root)
    segs: list[Seg] = c["segments"]
    by_rec: dict[str, list[Seg]] = defaultdict(list)
    for s in segs:
        by_rec[s.recording_id].append(s)
    split_of = {rid: sp for sp, ids in c["splits"].items() for rid in ids}
    all_ids = sorted(set(split_of) | set(by_rec) | set(c["uem"]) | set(c["wavs"]), key=spk_sort_key)

    durs = np.array([s.end - s.start for s in segs])
    per_rec_rows = []
    per_rec_json = {}
    corpus = defaultdict(int)
    corpus_uem = defaultdict(int)
    group_sizes = Counter()
    partial = dup_rows = self_pairs = 0
    seg_ov_fraction = Counter()
    fully_ov = 0
    beyond_uem = []
    tails = {}
    gaps = {}
    all_event_durs = []
    bin_events_total = [0] * len(BIN_NAMES)
    events_on_edge = 0
    turn_durs = []
    spk_counts = {}
    sum_total = sum_clean = sum_ov = sum_pair = 0
    for rid in all_ids:
        rs = by_rec.get(rid, [])
        triples = [(s.speaker, s.start, s.end) for s in rs]
        res = analyse(triples)
        st = structural(triples)
        for k, v in st["identical_group_sizes"].items():
            group_sizes[int(k)] += v
        partial += st["partial_overlap_pairs"]
        dup_rows += st["duplicate_rows"]
        self_pairs += st["self_overlap_pairs"]
        spk_counts[rid] = (st["speaker_count"], st["labels_contiguous"])
        ov_per_seg = segment_overlap_cs(triples)
        for (_, s, e), o in zip(triples, ov_per_seg):
            d = e - s
            if o == 0:
                seg_ov_fraction["0"] += 1
            elif o == d:
                seg_ov_fraction["1"] += 1
                fully_ov += 1
            else:
                seg_ov_fraction["partial"] += 1
        uem_iv = c["uem"].get(rid)
        res_u = analyse(triples, clip=uem_iv) if uem_iv else None
        wav = c["wavs"].get(rid)
        wav_cs, hdr = wav_duration_cs(wav) if wav else (None, {})
        tail = (wav_cs - res.last_end) if (wav_cs is not None and res.last_end is not None) else None
        tails[rid] = tail
        gaps[rid] = res.largest_internal_gap_cs
        beyond = (res.last_end - uem_iv[1]) if (uem_iv and res.last_end is not None) else None
        if beyond is not None and beyond > 0:
            beyond_uem.append(rid)
        for ev in res.events:
            all_event_durs.append(ev["dur"])
            if ev["dur"] in BIN_EDGES_CS[1:]:
                events_on_edge += 1
        for i, v in enumerate(res.bin_events):
            bin_events_total[i] += v
        for tl in res.speaker_turns.values():
            turn_durs += [e - s for s, e in tl]
        corpus["speech_union_cs"] += res.speech_union_cs
        corpus["overlap_cs"] += res.overlap_cs
        for k, v in res.exactly_cs.items():
            corpus[f"exactly_{k}_cs"] += v
        corpus["num_events"] += len(res.events)
        if res_u:
            corpus_uem["speech_union_cs"] += res_u.speech_union_cs
            corpus_uem["overlap_cs"] += res_u.overlap_cs
            for k, v in res_u.exactly_cs.items():
                corpus_uem[f"exactly_{k}_cs"] += v
            corpus_uem["num_events"] += len(res_u.events)
        sum_total += sum(res.speaker_total_cs.values())
        sum_clean += sum(res.speaker_clean_cs.values())
        sum_ov += sum(res.speaker_overlap_cs.values())
        sum_pair += sum(res.pairwise_cs.values())
        ratio = res.overlap_cs / res.speech_union_cs if res.speech_union_cs else 0.0
        row = {
            "recording_id": rid, "split": split_of.get(rid), "num_segments": len(rs),
            "speaker_count": st["speaker_count"], "labels_contiguous": st["labels_contiguous"],
            "wav_duration_sec": None if wav_cs is None else round(wav_cs / 100, 4),
            "sample_rate": hdr.get("sample_rate"), "channels": hdr.get("channels"),
            "sample_width": hdr.get("sample_width"),
            "uem_start_sec": None if not uem_iv else uem_iv[0] / 100,
            "uem_end_sec": None if not uem_iv else uem_iv[1] / 100,
            "first_start_sec": None if res.first_start is None else res.first_start / 100,
            "last_end_sec": None if res.last_end is None else res.last_end / 100,
            "speech_union_sec": res.speech_union_cs / 100, "overlap_sec": res.overlap_cs / 100,
            "overlap_ratio_speech": round(ratio, 6),
            "overlap_ratio_recording": None if not wav_cs else round(res.overlap_cs / wav_cs, 6),
            "exactly_1_sec": res.exactly_cs[1] / 100, "exactly_2_sec": res.exactly_cs[2] / 100,
            "exactly_3_sec": res.exactly_cs[3] / 100, "exactly_4plus_sec": res.exactly_cs["4+"] / 100,
            "num_overlap_events": len(res.events),
            "pairwise_total_sec": sum(res.pairwise_cs.values()) / 100,
            "identical_pairs": st["identical_group_sizes"].get("2", 0),
            "identical_triplets": st["identical_group_sizes"].get("3", 0),
            "partial_overlap_pairs": st["partial_overlap_pairs"],
            "self_overlap_pairs": st["self_overlap_pairs"],
            "duplicate_rows": st["duplicate_rows"],
            "tail_unannotated_sec": None if tail is None else round(tail / 100, 4),
            "largest_internal_gap_sec": res.largest_internal_gap_cs / 100,
            "rttm_beyond_uem_sec": None if beyond is None else beyond / 100,
            "uem_speech_union_sec": None if not res_u else res_u.speech_union_cs / 100,
            "uem_overlap_sec": None if not res_u else res_u.overlap_cs / 100,
            "uem_num_overlap_events": None if not res_u else len(res_u.events),
        }
        for i, name in enumerate(BIN_NAMES):
            row[f"events_bin_{i}"] = res.bin_events[i]
        per_rec_rows.append(row)
        per_rec_json[rid] = {"full": res.to_json(), "uem": None if not res_u else res_u.to_json(),
                             "structural": st, "row": row}

    ratios = {r["recording_id"]: r["overlap_ratio_speech"] for r in per_rec_rows}
    rmin = min(ratios, key=ratios.get)
    rmax = max(ratios, key=ratios.get)
    stats = c["rttm_stats"]
    decimals = Counter()
    for st in stats.values():
        decimals.update(st["decimals"])
    turn_arr = np.array(turn_durs)
    result = {
        "data_root_name": root.name,
        "splits": {k: len(v) for k, v in c["splits"].items()},
        "split_ids": {k: sorted(v, key=spk_sort_key) for k, v in c["splits"].items()},
        "id_sets_equal": len({frozenset(split_of), frozenset(by_rec), frozenset(c["uem"]),
                              frozenset(c["wavs"])}) == 1,
        "recording_in_multiple_splits": sorted(
            rid for rid, n in Counter(r for v in c["splits"].values() for r in v).items() if n > 1),
        "num_recordings": len(all_ids),
        "num_segments": len(segs),
        "rttm_decimal_places": {str(k): v for k, v in sorted(decimals.items())},
        "rttm_crlf_lines": sum(st["crlf_lines"] for st in stats.values()),
        "rttm_bad_field_count": sum(st["bad_field_count"] for st in stats.values()),
        "segment_duration_cs": {"min": int(durs.min()), "median": float(np.median(durs)),
                                "max": int(durs.max()), "n_lt_0_25": int((durs < SHORT_SEGMENT_CS).sum()),
                                "n_le_0": int((durs <= 0).sum())},
        "identical_group_sizes": {str(k): v for k, v in sorted(group_sizes.items())},
        "partial_overlap_pairs": partial,
        "duplicate_rows": dup_rows,
        "self_overlap_pairs": self_pairs,
        "segment_overlap_fraction": dict(seg_ov_fraction),
        "segments_fully_overlapped": fully_ov,
        "full_scope_cs": dict(corpus),
        "uem_scope_cs": dict(corpus_uem),
        "overlap_ratio_speech": corpus["overlap_cs"] / corpus["speech_union_cs"],
        "sum_speaker_total_cs": sum_total,
        "sum_speaker_clean_cs": sum_clean,
        "sum_speaker_overlap_cs": sum_ov,
        "pairwise_total_cs": sum_pair,
        "event_bins": dict(zip(BIN_NAMES, bin_events_total)),
        "events_exactly_on_bin_edge": events_on_edge,
        "event_duration_cs": {"min": int(min(all_event_durs)), "median": float(np.median(all_event_durs)),
                              "max": int(max(all_event_durs))},
        "turns_gap0": {"count": int(turn_arr.size), "median_cs": float(np.median(turn_arr)),
                       "max_cs": int(turn_arr.max())},
        "overlap_ratio_min": {"recording_id": rmin, "ratio": ratios[rmin]},
        "overlap_ratio_max": {"recording_id": rmax, "ratio": ratios[rmax]},
        "rttm_beyond_uem": sorted(beyond_uem, key=spk_sort_key),
        "rttm_beyond_uem_count": len(beyond_uem),
        "tails_sec_top": sorted(((rid, round(t / 100, 4)) for rid, t in tails.items() if t is not None),
                                key=lambda kv: -kv[1])[:5],
        "largest_internal_gaps_sec_top": sorted(((rid, g / 100) for rid, g in gaps.items()),
                                                key=lambda kv: -kv[1])[:5],
        "speaker_count": {rid: v[0] for rid, v in spk_counts.items()},
        "speaker_labels_contiguous_all": all(v[1] for v in spk_counts.values()),
        "audio_formats": sorted({(r["sample_rate"], r["channels"], r["sample_width"]) for r in per_rec_rows}),
        "total_wav_hours": sum(r["wav_duration_sec"] or 0 for r in per_rec_rows) / 3600,
        "per_recording": per_rec_json,
    }
    return result, per_rec_rows


def repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def write_outputs(result: dict, rows: list[dict], out_dir: Path | None = None) -> tuple[Path, Path]:
    out_dir = out_dir or repo_root() / "outputs" / "logs" / "qa"
    out_dir.mkdir(parents=True, exist_ok=True)
    jp = out_dir / "oracle_real_data.json"
    jp.write_text(json.dumps(result, indent=1, sort_keys=True, default=str) + "\n", encoding="utf-8")
    cp = out_dir / "oracle_per_recording.csv"
    with open(cp, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    return jp, cp


def main() -> int:
    root = locate_data_root()
    if root is None:
        print("CONVURL data root not found", file=sys.stderr)
        return 2
    result, rows = run_corpus(root)
    jp, cp = write_outputs(result, rows)
    summary = {k: v for k, v in result.items() if k not in ("per_recording", "speaker_count", "split_ids")}
    print(json.dumps(summary, indent=1, default=str))
    print(f"wrote {jp}\nwrote {cp}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
