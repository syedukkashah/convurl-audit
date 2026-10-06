"""Independent audit of A5 sampling + clips (run folders under ``outputs/_runs/``) and the app <-> queue contract.

Everything is recomputed from the original RTTM / WAV with the QA bitmap oracle (per-centisecond arrays), not
from pipeline tables:

* strata / controls / review_id uniqueness / double-review subset (CLAUDE.md §13);
* blinding: no stratum or selection words in anything under the handoff dirs, review_id order uncorrelated with
  stratum (§14);
* overlap targets inside one oracle overlap event with the stated speaker count; controls really overlap-free;
  quick-scan windows >= 80 % speech; flagged tails in the deep queue; non-speech controls really silent;
* pool sizes and inclusion probabilities re-derived for the cell-balanced strata;
* clips: exact sample equality with the source WAV slice for a seeded sample, time ranges and offsets (§15);
* determinism: a second run (``qa_repro``) is byte-identical to ``full_draft`` when both exist;
* the review app's ``review_core`` parses every queue, finds every clip / timeline, and the queue lock matches.

Skips cleanly when a run folder or the original release is absent.
"""
from __future__ import annotations

import hashlib
import importlib.util
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import bitmap_oracle as O

REPO = Path(__file__).resolve().parents[2]
RUNS = REPO / "outputs" / "_runs"
FULL = RUNS / "full_draft"
REPRO = RUNS / "qa_repro"
QUEUES3 = ("quick_scan", "deep_audit", "overlap_validation")
QUEUE_CSV = {q: f"{q}_queue.csv" for q in QUEUES3 + ("double_review",)}
SEED = 20261005

pytestmark = pytest.mark.real_data


def _has_run(run: Path) -> bool:
    return (run / "data" / "01_intermediate" / "sampling" / "queue_internal.parquet").exists() and \
        (run / "handoff_reviewer" / "queues").exists()


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _natural(s: str):
    return tuple(int(t) if t.isdigit() else t for t in re.split(r"(\d+)", s))


@pytest.fixture(scope="module")
def run():
    if not _has_run(FULL):
        pytest.skip("outputs/_runs/full_draft not present")
    d = FULL / "data" / "01_intermediate"
    q = pd.read_parquet(d / "sampling" / "queue_internal.parquet")
    m = pd.read_parquet(d / "clips" / "clips_manifest.parquet")
    h = FULL / "handoff_reviewer"
    csv = {k: pd.read_csv(h / "queues" / v) for k, v in QUEUE_CSV.items()}
    return {"q": q, "m": m, "h": h, "csv": csv, "dir": FULL}


@pytest.fixture(scope="module")
def bitmaps(real_root):
    """Per recording: count array (len = audio cs), per-speaker masks, speaker-set code, oracle result."""
    c = O.load_corpus(real_root)
    by = defaultdict(list)
    for s in c["segments"]:
        by[s.recording_id].append((s.speaker, s.start, s.end))
    out = {}
    for rid, segs in by.items():
        meta = O.wav_duration_cs(c["wavs"][rid])[1]
        dur = meta["frames"] * 100 // meta["sample_rate"]
        L = max(dur, max(e for _, _, e in segs)) + 1
        spk = sorted({x for x, _, _ in segs}, key=O.spk_sort_key)
        masks, code = {}, np.zeros(L, dtype=np.int64)
        for i, sp in enumerate(spk):
            st = np.zeros(L + 1, dtype=np.int32)
            for x, s, e in segs:
                if x == sp:
                    st[s] += 1
                    st[e] -= 1
            masks[sp] = np.cumsum(st)[:L] >= 1
            code |= masks[sp].astype(np.int64) << i
        count = sum(m.astype(np.int16) for m in masks.values())
        res = O.analyse(segs)
        union = res.speech_union_cs
        out[rid] = dict(count=count, masks=masks, code=code, res=res, dur=dur, wav=c["wavs"][rid],
                        domain=re.sub(r"\(.*", "", rid), ratio=res.overlap_cs / union if union else 0.0)
    order = sorted(out, key=lambda r: (out[r]["ratio"], _natural(r)))
    for i, rid in enumerate(order):
        out[rid]["cell"] = f"{out[rid]['domain']}|T{min(2, 3 * i // len(order)) + 1}"
    return out


def _win(bm, r):
    return bm[r.recording_id]["count"][int(r.target_start_cs):int(r.target_end_cs)]


# ------------------------------------------------------------------------------------------------
# structure
# ------------------------------------------------------------------------------------------------

EXPECTED_STRATA = {
    "quick_scan": {"third_1": 38, "third_2": 38, "third_3": 38},
    "deep_audit": {"random_speech_control": 30, "random_nonspeech_control": 5, "gap_or_tail": 8, "overlap_2spk": 12,
                   "overlap_3spk": 8, "speaker_change_no_overlap": 12, "short_turn": 8, "long_turn": 8,
                   "structural_flag": 9},
}


def test_strata_and_controls(run):
    q = run["q"]
    assert q["review_id"].is_unique
    for queue, want in EXPECTED_STRATA.items():
        got = q[q["queue"] == queue].groupby("stratum").size().to_dict()
        assert got == want, queue
    ov = q[q["queue"] == "overlap_validation"]
    assert len(ov) == 90
    g = ov.groupby("stratum").size().to_dict()
    assert g.pop("control_clean") == 6 and g.pop("control_speaker_change") == 6
    assert sum(v for k, v in g.items() if k.startswith("2spk|")) == 6 * 8   # 6 bins x 8 incl. borrows
    assert sum(v for k, v in g.items() if k.startswith("3spk|")) == 6 * 5
    # every queue that estimates an error/plausibility rate carries random/clean controls
    assert q[(q["queue"] == "deep_audit")]["is_control"].sum() == 35
    assert ov["is_control"].sum() == 12
    # prefix + numbering
    for queue, pre in (("quick_scan", "Q"), ("deep_audit", "D"), ("overlap_validation", "O")):
        ids = sorted(q[q["queue"] == queue]["review_id"])
        assert ids == [f"{pre}{i:04d}" for i in range(1, len(ids) + 1)]


def test_double_review_subset(run):
    q, dr = run["q"], run["csv"]["double_review"]
    sub = q[q["in_double_review"]]
    assert set(sub["queue"]) <= {"deep_audit", "overlap_validation"}
    agg = sub.groupby("queue").agg(n=("review_id", "size"), c=("is_control", "sum")).to_dict("index")
    assert agg == {"deep_audit": {"n": 30, "c": 10}, "overlap_validation": {"n": 15, "c": 3}}
    assert set(dr["review_id"]) == set(sub["review_id"]) and dr["review_id"].is_unique
    # same clip / timing as the originating queue row
    orig = pd.concat([run["csv"]["deep_audit"], run["csv"]["overlap_validation"]]).set_index("review_id")
    cols = ["clip_file", "timeline_file", "target_start_sec", "target_end_sec", "clip_start_sec", "clip_end_sec",
            "task_type"]
    a = dr.set_index("review_id")[cols].sort_index()
    b = orig.loc[a.index, cols].sort_index()
    pd.testing.assert_frame_equal(a.fillna(""), b.fillna(""), check_dtype=False)
    assert list(dr["order_index"]) == list(range(len(dr)))


def test_handoff_csvs_match_internal(run):
    q = run["q"].set_index("review_id")
    for queue in QUEUES3:
        h = run["csv"][queue].set_index("review_id")
        assert set(h.index) == set(q[q["queue"] == queue].index)
        qq = q.loc[h.index]
        for col in ("clip_start", "clip_end", "target_start", "target_end"):
            assert (h[f"{col}_sec"].mul(100).round().astype(int) == qq[f"{col}_cs"]).all(), (queue, col)
        assert (h["target_start_in_clip_sec"].mul(100).round().astype(int)
                == qq["target_start_cs"] - qq["clip_start_cs"]).all()
        assert (h["target_end_in_clip_sec"].mul(100).round().astype(int)
                == qq["target_end_cs"] - qq["clip_start_cs"]).all()
        assert (h["order_index"] == qq["order_index"]).all()
        assert list(h["order_index"]) == sorted(h["order_index"])
        assert set(h["display_label"]) == {"STANDARD_AUDIT_SAMPLE"}


# ------------------------------------------------------------------------------------------------
# blinding / leakage
# ------------------------------------------------------------------------------------------------

GENERIC_WORDS = ("stratum", "control", "random", "borrow", "suspicious", "flag", "tail", "clean", "nonspeech",
                 "speaker_change", "2spk", "3spk", "short_turn", "long_turn", "gap", "third_", "reason", "missed")


def test_no_selection_words_in_handoff(run):
    q, h = run["q"], run["h"]
    words = set(GENERIC_WORDS)
    for col in ("stratum", "selection_reason"):
        for v in q[col].dropna():
            words |= {t for t in re.split(r"[|:]", v) if t and not t[0].isdigit() and not t.startswith("<")
                      and not t.startswith(">")}
    hits = []
    for p in h.rglob("*"):
        if not p.is_file():
            continue
        rel = p.relative_to(h).as_posix().lower()
        blob = p.read_bytes() if p.suffix.lower() in (".csv", ".json", ".png", ".md", ".txt") else b""
        for w in words:
            if w.lower() in rel:
                hits.append((rel, w, "name"))
            if blob and w.lower().encode() in blob.lower():
                hits.append((rel, w, "content"))
    assert not hits, hits[:10]
    for queue, df in run["csv"].items():
        assert list(df.columns) == ["review_id", "queue", "task_type", "order_index", "recording_id", "clip_file",
                                    "timeline_file", "clip_start_sec", "clip_end_sec", "target_start_sec",
                                    "target_end_sec", "target_start_in_clip_sec", "target_end_in_clip_sec",
                                    "display_label"], queue


def _spearman(x, y) -> float:
    rx, ry = pd.Series(x).rank().to_numpy(), pd.Series(y).rank().to_numpy()
    if rx.std() == 0 or ry.std() == 0:
        return 0.0
    return float(np.corrcoef(rx, ry)[0, 1])


def test_review_order_uncorrelated_with_stratum(run):
    q = run["q"]
    for queue in QUEUES3:
        g = q[q["queue"] == queue].sort_values("review_id")
        first = Counter(g["stratum"].iloc[:10])
        assert first.most_common(1)[0][1] < 10, (queue, first)
        assert len(first) >= 3, (queue, first)
        # per-stratum mean position vs. uniform: no stratum crowded at the start or end of the queue
        pos = np.arange(len(g)) / (len(g) - 1)
        for st, idx in g.groupby("stratum").indices.items():
            if len(idx) >= 8:
                assert 0.25 < pos[idx].mean() < 0.75, (queue, st, pos[idx].mean())
        assert abs(_spearman(np.arange(len(g)), g["is_control"].astype(int))) < 0.3, queue
        assert abs(_spearman(np.arange(len(g)), g["recording_id"].map(_natural).rank())) < 0.3, queue


# ------------------------------------------------------------------------------------------------
# correctness vs the oracle
# ------------------------------------------------------------------------------------------------


def test_overlap_queue_targets(run, bitmaps):
    ov = run["q"][run["q"]["queue"] == "overlap_validation"]
    errs = []
    for r in ov.itertuples():
        bm, w = bitmaps[r.recording_id], _win(bitmaps, r)
        if r.is_control:
            if (w >= 2).any():
                errs.append((r.review_id, "control contains overlap"))
            active = [sp for sp, m in bm["masks"].items() if m[r.target_start_cs:r.target_end_cs].any()]
            if r.stratum == "control_clean" and not ((w == 1).all() and len(active) == 1):
                errs.append((r.review_id, "clean control not single-speaker throughout"))
            if r.stratum == "control_speaker_change" and len(active) < 2:
                errs.append((r.review_id, "speaker-change control has < 2 speakers"))
            continue
        grp, bin_label = r.stratum.split("|")
        evs = [e for e in bm["res"].events if e["start"] <= r.target_start_cs and r.target_end_cs <= e["end"]]
        if len(evs) != 1:
            errs.append((r.review_id, "target not inside exactly one oracle event"))
            continue
        e = evs[0]
        if not (w >= 2).all():
            errs.append((r.review_id, "target contains cells with < 2 speakers"))
        if grp == "2spk" and e["max_count"] != 2:
            errs.append((r.review_id, f"2spk item in event with max {e['max_count']}"))
        if grp == "3spk" and not (w >= 3).any():
            errs.append((r.review_id, "3spk item without any 3-active cs in the target"))
        if O.BIN_NAMES[O.bin_of(e["dur"])] != bin_label:
            errs.append((r.review_id, f"bin {bin_label} vs event {e['dur']} cs"))
        if (r.target_start_cs, r.target_end_cs) != (e["start"], min(e["end"], e["start"] + 600)):
            errs.append((r.review_id, "target is not event start .. min(end, start + 6 s)"))
    assert not errs, errs[:10]


def test_deep_queue_targets(run, bitmaps):
    de = run["q"][run["q"]["queue"] == "deep_audit"]
    errs = []
    for r in de.itertuples():
        bm, w = bitmaps[r.recording_id], _win(bitmaps, r)
        st = r.stratum
        active = [sp for sp, m in bm["masks"].items() if m[r.target_start_cs:r.target_end_cs].any()]
        if st == "random_speech_control" and not (w >= 1).any():
            errs.append((r.review_id, st))
        if st in ("random_nonspeech_control", "gap_or_tail") and (w >= 1).any():
            errs.append((r.review_id, st, "speech inside"))
        if st == "speaker_change_no_overlap" and ((w >= 2).any() or len(active) < 2):
            errs.append((r.review_id, st))
        if st == "overlap_2spk" and not ((w == 2).all()):
            errs.append((r.review_id, st))
        if st == "overlap_3spk" and not ((w >= 2).all() and (w >= 3).any()):
            errs.append((r.review_id, st))
        if r.target_end_cs > bm["dur"] or r.clip_end_cs > bm["dur"] or r.clip_start_cs < 0:
            errs.append((r.review_id, "outside audio"))
    assert not errs, errs[:10]
    # the two flagged unannotated tails are in deep, inside the tail
    for rid in ("scholar(4)", "scholar(18)"):
        rows = de[(de["recording_id"] == rid) & (de["target_start_cs"] >= bitmaps[rid]["res"].last_end)]
        assert len(rows) >= 1, rid
    # random speech controls: P(an instant is covered) ~ total drawn target length / corpus speech time
    rs = de[de["stratum"] == "random_speech_control"]
    total = sum(b["res"].speech_union_cs for b in bitmaps.values())
    assert np.allclose(rs["inclusion_prob"], rs["target_duration_cs"].sum() / total)


def _change_geometry(bm, r):
    """For a speaker-change target: (ok, reason, fraction of the change point into the target).

    Independent rule: exactly two speakers, no overlap, all cells of speaker A before all cells of B, the silence
    between them <= 0.2 s; change point = midpoint of that silence."""
    s, e = int(r.target_start_cs), int(r.target_end_cs)
    w = bm["count"][s:e]
    if (w >= 2).any():
        return False, "overlap inside", None
    act = {sp: np.flatnonzero(m[s:e]) for sp, m in bm["masks"].items() if m[s:e].any()}
    if len(act) != 2:
        return False, f"{len(act)} speakers", None
    (a, ia), (b, ib) = sorted(act.items(), key=lambda kv: kv[1][0])
    if ia[-1] >= ib[0]:
        return False, "speakers interleave", None
    gap = int(ib[0] - ia[-1] - 1)
    if gap > 20:
        return False, f"gap {gap} cs", None
    c = (int(ia[-1]) + 1 + int(ib[0])) // 2
    return True, "", c / (e - s)


def test_speaker_change_targets(run, bitmaps):
    q = run["q"]
    errs = []
    sc = q[q["stratum"].isin(["control_speaker_change", "speaker_change_no_overlap"])]
    assert len(sc) == 18
    for r in sc.itertuples():
        ok, why, f = _change_geometry(bitmaps[r.recording_id], r)
        tol = 1.5 / r.target_duration_cs  # cs rounding of the change point and of the offset
        if not ok:
            errs.append((r.review_id, why))
        elif not 0.2 - tol <= f <= 0.8 + tol:
            errs.append((r.review_id, f"change at {f:.3f} of the target"))
    assert not errs, errs


def test_h2_excludes_double_review(run):
    p = FULL / "data" / "01_intermediate" / "sampling" / "h2_sanity_sample.csv"
    if not p.exists():
        pytest.skip("no H2 list")
    h2 = pd.read_csv(p)
    dr = set(run["q"].loc[run["q"]["in_double_review"], "review_id"])
    assert len(h2) >= 5
    assert not set(h2["review_id"]) & dr
    assert not set(h2["review_id"]) & set(run["csv"]["double_review"]["review_id"])


def _length_groups(q, queue):
    g = q[q["queue"] == queue]
    resized = g["is_control"] | g["stratum"].str.startswith("speaker_change") | g["stratum"].eq("control_speaker_change")
    return g[~resized]["target_duration_cs"], {st: x["target_duration_cs"] for st, x in g[resized].groupby("stratum")}


def test_control_lengths_not_telltale(run):
    q = run["q"]
    for queue in ("overlap_validation", "deep_audit"):
        ref, groups = _length_groups(q, queue)
        q10, q90 = ref.quantile(0.1), ref.quantile(0.9)
        for st, x in groups.items():
            top = x.value_counts().iloc[0]
            assert top <= 0.5 * len(x), (queue, st, x.value_counts().head(3).to_dict())
            if st == "random_nonspeech_control":
                continue  # lengths capped by the (short) silent gaps themselves
            assert q10 <= x.median() <= q90, (queue, st, x.median(), q10, q90)


def test_quick_scan_windows(run, bitmaps):
    qs = run["q"][run["q"]["queue"] == "quick_scan"]
    errs = []
    for rid, g in qs.groupby("recording_id"):
        bm = bitmaps[rid]
        cum = np.concatenate([[0], np.cumsum(bm["count"] >= 1)])
        lo, hi = 6000, min(bm["res"].last_end, bm["dur"])
        assert hi - lo >= 3 * 1500, rid
        g = g.sort_values("target_start_cs")
        if list(g["stratum"]) != ["third_1", "third_2", "third_3"]:
            errs.append((rid, "thirds out of order"))
        for k, r in enumerate(g.itertuples()):
            s, e = int(r.target_start_cs), int(r.target_end_cs)
            t0, t1 = lo + k * (hi - lo) // 3, lo + (k + 1) * (hi - lo) // 3
            if e - s != 1500 or s % 100 or not (t0 <= s and e <= t1):
                errs.append((r.review_id, "window not a 15 s 1 s-grid window inside its third"))
            if (cum[e] - cum[s]) / 1500 < 0.8:
                errs.append((r.review_id, "speech < 80 %"))
            starts = np.arange(-(-t0 // 100) * 100, t1 - 1500 + 1, 100)
            n_ok = int((((cum[starts + 1500] - cum[starts]) / 1500) >= 0.8).sum())
            if abs(r.inclusion_prob - 1 / n_ok) > 1e-12:
                errs.append((r.review_id, f"inclusion_prob {r.inclusion_prob} vs 1/{n_ok}"))
            if r.clip_start_cs != s or r.clip_end_cs != e:
                errs.append((r.review_id, "quick clip has context"))
    assert not errs, errs[:10]


def _atoms(bm):
    code = bm["code"]
    nz = code != 0
    edges = np.flatnonzero(np.diff(np.concatenate([[0], code, [0]])) != 0)
    out = []
    for s, e in zip(edges[:-1], edges[1:]):
        if nz[s]:
            out.append((int(s), int(e), int(code[s])))
    return out


def _speaker_change_pool(bitmaps, max_len, min_side=50):
    """Consecutive single-speaker stretches A, B (different speakers, silence 0..0.2 s); change point c = midpoint
    of the silence; the usable region [max(A.start, c - max_len, 0), min(B.end, c + max_len, dur)] must offer
    >= 0.5 s on each side of c. The region contains no overlap by construction (verified)."""
    out = defaultdict(int)
    for rid, bm in bitmaps.items():
        at = _atoms(bm)
        ovcum = np.concatenate([[0], np.cumsum(bm["count"] >= 2)])
        for (s1, e1, c1), (s2, e2, c2) in zip(at, at[1:]):
            if bin(c1).count("1") != 1 or bin(c2).count("1") != 1 or c1 == c2 or not 0 <= s2 - e1 <= 20:
                continue
            c = (e1 + s2) // 2
            a, b = max(s1, c - max_len, 0), min(e2, c + max_len, bm["dur"])
            if c - a < min_side or b - c < min_side:
                continue
            assert ovcum[b] - ovcum[a] == 0
            out[bm["cell"]] += 1
    return out


def _clean_pool(bitmaps):
    out = defaultdict(int)
    for bm in bitmaps.values():
        for s, e, c in _atoms(bm):
            if bin(c).count("1") == 1 and e - s >= 300:
                out[bm["cell"]] += 1
    return out


def _check_probs(items: pd.DataFrame, pool: dict, cell_of) -> list:
    errs = []
    sel = Counter(cell_of(r) for r in items.itertuples())
    for r in items.itertuples():
        cell = cell_of(r)
        want = sel[cell] / pool[cell] if pool.get(cell) else None
        if want is None or abs(r.inclusion_prob - want) > 1e-12:
            errs.append((r.review_id, r.stratum, cell, r.inclusion_prob, want))
    return errs


def test_pool_sizes_and_inclusion_probs(run, bitmaps):
    q = run["q"]
    rep = pd.read_csv(FULL / "data" / "01_intermediate" / "sampling" / "sampling_report.csv")
    pool_of = {(r.queue, r.stratum): int(r.pool_size) for r in rep.itertuples()}
    cell = lambda r: bitmaps[r.recording_id]["cell"]  # noqa: E731
    dom = lambda r: bitmaps[r.recording_id]["domain"]  # noqa: E731
    errs = []
    # overlap events
    ev = defaultdict(lambda: defaultdict(int))  # (grp, bin) -> cell -> n ; and deep ('d2'/'d3')
    for rid, bm in bitmaps.items():
        for e in bm["res"].events:
            grp = "2spk" if e["max_count"] == 2 else "3spk"
            ev[(grp, O.BIN_NAMES[O.bin_of(e["dur"])])][bm["domain"]] += 1
            ev[("deep", grp)][bm["cell"]] += 1
    for (grp, b), cells in ev.items():
        if grp == "deep":
            continue
        assert pool_of[("overlap_validation", f"{grp}|{b}")] == sum(cells.values()), (grp, b)
        items = q[(q["queue"] == "overlap_validation") & (q["stratum"] == f"{grp}|{b}")]
        errs += _check_probs(items, cells, dom)
    for grp in ("2spk", "3spk"):
        cells = ev[("deep", grp)]
        assert pool_of[("deep_audit", f"overlap_{grp}")] == sum(cells.values())
        errs += _check_probs(q[(q["queue"] == "deep_audit") & (q["stratum"] == f"overlap_{grp}")], cells, cell)
    # speaker changes / clean regions
    for queue, stratum, half in (("overlap_validation", "control_speaker_change", 600),
                                 ("deep_audit", "speaker_change_no_overlap", 800)):
        cells = _speaker_change_pool(bitmaps, half)
        assert pool_of[(queue, stratum)] == sum(cells.values()), stratum
        errs += _check_probs(q[(q["queue"] == queue) & (q["stratum"] == stratum)], cells, cell)
    cells = _clean_pool(bitmaps)
    assert pool_of[("overlap_validation", "control_clean")] == sum(cells.values())
    errs += _check_probs(q[(q["queue"] == "overlap_validation") & (q["stratum"] == "control_clean")], cells, cell)
    # turns (gap-0 bitmap runs)
    for stratum, pred in (("short_turn", lambda d: d < 100), ("long_turn", lambda d: d > 3000)):
        cells = defaultdict(int)
        for bm in bitmaps.values():
            for runs in bm["res"].speaker_turns.values():
                cells[bm["cell"]] += sum(pred(e - s) for s, e in runs)
        assert pool_of[("deep_audit", stratum)] == sum(cells.values()), stratum
        errs += _check_probs(q[(q["queue"] == "deep_audit") & (q["stratum"] == stratum)], cells, cell)
    # non-speech gaps >= 1 s inside the annotated span (single cell)
    n_gaps = sum(1 for bm in bitmaps.values() for s, e in bm["res"].internal_gaps if e - s >= 100)
    assert pool_of[("deep_audit", "random_nonspeech_control")] == n_gaps
    ns = q[(q["queue"] == "deep_audit") & (q["stratum"] == "random_nonspeech_control")]
    assert np.allclose(ns["inclusion_prob"], len(ns) / n_gaps)
    assert not errs, errs[:10]


# ------------------------------------------------------------------------------------------------
# clips
# ------------------------------------------------------------------------------------------------


def test_clip_samples_exact(run, bitmaps):
    sf = pytest.importorskip("soundfile")
    q, m, h = run["q"].set_index("review_id"), run["m"], run["h"]
    assert len(m) == len(q) and set(m["review_id"]) == set(q.index)
    rng = np.random.default_rng(SEED)
    picks = []
    for queue in QUEUES3:  # >= 12 per queue, >= 36 total
        ids = sorted(m[m["queue"] == queue]["review_id"])
        picks += [ids[i] for i in rng.choice(len(ids), 12, replace=False)]
    mi = m.set_index("review_id")
    cache: dict = {}
    errs = []
    for rid_ in picks:
        r, qq = mi.loc[rid_], q.loc[rid_]
        rec = qq["recording_id"]
        if rec not in cache:
            cache[rec] = sf.read(str(bitmaps[rec]["wav"]), dtype="int16")
        full, sr = cache[rec]
        s0, s1 = int(qq["clip_start_cs"]) * sr // 100, int(qq["clip_end_cs"]) * sr // 100
        cp = r["clip_path"]
        clip = (run["dir"] / cp.split("/", 1)[1]) if cp.startswith("<output_root>/") else REPO / cp
        got, sr2 = sf.read(str(clip), dtype="int16")
        info = sf.info(str(clip))
        if sr2 != sr or info.channels != 1 or info.subtype != "PCM_16":
            errs.append((rid_, "format"))
        if not np.array_equal(got, full[s0:s1]):
            errs.append((rid_, "samples differ"))
        if (int(r["start_frame"]), int(r["num_frames"])) != (s0, s1 - s0):
            errs.append((rid_, "frames"))
        if _sha(clip) != r["clip_sha256"]:
            errs.append((rid_, "sha256"))
        if (h / run["csv"][qq["queue"]].set_index("review_id").loc[rid_, "clip_file"]).resolve() != clip.resolve():
            errs.append((rid_, "csv clip_file != manifest clip_path"))
        for col in ("clip_start", "clip_end", "target_start", "target_end"):
            if round(float(r[f"{col}_sec"]) * 100) != int(qq[f"{col}_cs"]):
                errs.append((rid_, col))
    assert not errs, errs[:10]


def test_every_clip_and_timeline_exists(run):
    h = run["h"]
    for queue, df in run["csv"].items():
        for r in df.itertuples():
            assert (h / r.clip_file).is_file(), (queue, r.clip_file)
            if r.task_type == "DEEP":
                assert isinstance(r.timeline_file, str) and (h / r.timeline_file).is_file(), r.review_id
            else:
                assert not isinstance(r.timeline_file, str) or not r.timeline_file, r.review_id
    on_disk = {p.relative_to(h).as_posix() for p in (h / "clips").rglob("*") if p.is_file()}
    referenced = set()
    for df in run["csv"].values():
        referenced |= set(df["clip_file"]) | {t for t in df["timeline_file"] if isinstance(t, str) and t}
    assert on_disk == referenced


# ------------------------------------------------------------------------------------------------
# determinism (needs a second run named qa_repro)
# ------------------------------------------------------------------------------------------------


def test_rerun_is_byte_identical():
    if not (_has_run(FULL) and _has_run(REPRO)):
        pytest.skip("needs outputs/_runs/full_draft and outputs/_runs/qa_repro")
    for sub in ("handoff_reviewer/queues", "handoff_reviewer/clips"):
        fa = {p.relative_to(FULL / sub).as_posix(): p for p in (FULL / sub).rglob("*") if p.is_file()}
        fb = {p.relative_to(REPRO / sub).as_posix(): p for p in (REPRO / sub).rglob("*") if p.is_file()}
        assert set(fa) == set(fb), sub
        diff = [k for k in fa if _sha(fa[k]) != _sha(fb[k])]
        assert not diff, (sub, diff[:5])
    for rel in ("sampling/queue_internal.parquet", "sampling/sampling_report.csv", "sampling/h2_sanity_sample.csv"):
        a, b = FULL / "data/01_intermediate" / rel, REPRO / "data/01_intermediate" / rel
        assert pd.read_parquet(a).equals(pd.read_parquet(b)) if rel.endswith("parquet") else _sha(a) == _sha(b), rel
    ma = pd.read_parquet(FULL / "data/01_intermediate/clips/clips_manifest.parquet").set_index("review_id")
    mb = pd.read_parquet(REPRO / "data/01_intermediate/clips/clips_manifest.parquet").set_index("review_id")
    assert (ma["clip_sha256"] == mb.loc[ma.index, "clip_sha256"]).all()
    norm = lambda s: s.str.replace(r"outputs/_runs/[^/]+/", "outputs/_runs/<run>/", regex=True)  # noqa: E731
    for col in ("clip_path", "timeline_path"):
        assert (norm(ma[col].fillna("")) == norm(mb.loc[ma.index, col].fillna(""))).all(), col
    other = [c for c in ma.columns if c not in ("clip_path", "timeline_path")]
    pd.testing.assert_frame_equal(ma[other], mb.loc[ma.index, other])


# ------------------------------------------------------------------------------------------------
# app <-> queue contract
# ------------------------------------------------------------------------------------------------


def _review_core():
    p = REPO / "handoff_reviewer" / "review_app" / "review_core.py"
    if not p.exists():
        pytest.skip("review_core.py absent")
    spec = importlib.util.spec_from_file_location("qa_review_core", p)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod  # dataclasses need the module registered
    spec.loader.exec_module(mod)
    return mod


def test_app_loads_full_draft_handoff(run, monkeypatch):
    rc = _review_core()
    monkeypatch.setenv(rc.HANDOFF_ENV, str(run["h"]))
    h = rc.resolve_handoff_dir()
    assert h == run["h"].resolve()
    labels = rc.load_labels(rc.labels_path(h))
    assert rc.available_queues(h, labels, "perceptual_reviewer") == list(QUEUES3)
    assert rc.available_queues(h, labels, "audit_engineer") == ["double_review"]
    n = {}
    for queue in QUEUE_CSV:
        items = rc.load_queue(h, queue, labels)
        n[queue] = len(items)
        assert rc.locked_queue_sha256(h, queue) is not None, queue
        assert not rc.queue_lock_mismatch(h, queue), queue
        for it in items:
            assert (h / it.clip_file).is_file(), it.review_id
            if it.task_type == "DEEP":
                assert it.timeline_file and (h / it.timeline_file).is_file(), it.review_id
            assert 0 <= it.target_start_in_clip_sec < it.target_end_in_clip_sec <= it.clip_duration_sec + 1e-9
            assert it.display_label == labels["display_label"]
        assert [it.order_index for it in items] == sorted(it.order_index for it in items)
    assert n == {"quick_scan": 114, "deep_audit": 100, "overlap_validation": 90, "double_review": 45}
