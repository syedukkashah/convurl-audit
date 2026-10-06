"""QA checkpoint C4: final reports vs the independent bitmap oracle (tests/oracle/bitmap_oracle.py).

Every number in ``measured_findings.csv`` that the oracle can recompute from the raw release (lst / uem /
rttm / WAV headers / wav.zip) is recomputed here without pipeline code and compared at the report's own
rounding. Also checks the markdown reports (traceability, evidence-type separation, §24 coverage,
provenance gaps), the §23 figures and tables, and schema validation of ``outputs/tables``.

Runs against the main ``outputs/`` and every full-corpus run folder under ``outputs/_runs``.
"""
from __future__ import annotations

import re
import zipfile
import zlib
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

import numpy as np
import pandas as pd
import pytest

import bitmap_oracle as O

REPO = Path(__file__).resolve().parents[2]

FIGURES_23 = ("recording_duration_distribution", "speaker_duration_distribution", "speakers_per_recording",
              "overlap_ratio_distribution", "overlap_duration_distribution",
              "overlap_speaker_count_distribution")
TABLES_23 = {"recordings": "RECORDINGS", "segments": "SEGMENTS", "annotation_flags": "ANNOTATION_FLAGS",
             "speaker_occurrences": "SPEAKER_OCCURRENCES", "overlap_events": "OVERLAP_EVENTS",
             "pairwise_overlap": "PAIRWISE_OVERLAP", "manual_audit_findings": "MANUAL_AUDIT_FINDINGS"}
GAPS_CS = (0, 10, 25, 50)


def output_roots() -> list[Path]:
    roots = [REPO]
    runs = REPO / "outputs" / "_runs"
    if runs.exists():
        roots += sorted(p for p in runs.iterdir() if p.is_dir())
    out = []
    for r in roots:
        f = r / "outputs" / "reports" / "measured_findings.csv"
        if f.exists():
            mf = pd.read_csv(f, dtype=str)
            n = mf.loc[mf["metric"] == "num_recordings", "value"]
            if len(n) and n.iloc[0] == "38":  # full-corpus runs only
                out.append(r)
    return out


def _ids(r: Path) -> str:
    return "main" if r == REPO else r.name


ROOTS = output_roots()


# ------------------------------------------------------------------------------------------------
# independent expected values
# ------------------------------------------------------------------------------------------------


def _merge(runs, gap):
    out = []
    for s, e in runs:
        if out and s - out[-1][1] <= gap:  # inclusive rule (merged when gap <= g)
            out[-1][1] = e
        else:
            out.append([s, e])
    return out


def _r(x, nd=2):
    return round(float(x), nd)


@pytest.fixture(scope="module")
def expected(real_root):
    c = O.load_corpus(real_root)
    split_of = {rid: sp for sp, ids in c["splits"].items() for rid in ids}
    by_rec = defaultdict(list)
    for s in c["segments"]:
        by_rec[s.recording_id].append((s.speaker, s.start, s.end))
    ids = sorted(set(split_of) | set(by_rec) | set(c["wavs"]) | set(c["uem"]))
    dom = {rid: rid.split("(")[0] for rid in ids}
    E: dict[str, object] = {}

    # ---- inventory / audio
    wav_cs, hdr = {}, {}
    for rid, p in c["wavs"].items():
        wav_cs[rid], hdr[rid] = O.wav_duration_cs(p)
    E["num_recordings"] = len(ids)
    E["num_recordings_politics"] = sum(d == "politics" for d in dom.values())
    E["num_recordings_scholar"] = sum(d == "scholar" for d in dom.values())
    for sp in ("train", "dev", "test"):
        E[f"num_recordings_{sp}"] = len(c["splits"][sp])
    E["num_recordings_without_split"] = sum(rid not in split_of for rid in ids)
    tot = sum(wav_cs.values()) / 100
    E["total_audio_hours"] = _r(tot / 3600)
    E["total_audio_sec"] = _r(tot)
    for d in ("politics", "scholar"):
        E[f"total_audio_hours_{d}"] = _r(sum(v for k, v in wav_cs.items() if dom[k] == d) / 100 / 3600)
    mins = np.array(list(wav_cs.values())) / 100 / 60
    E["recording_duration_min_minutes"] = _r(mins.min())
    E["recording_duration_median_minutes"] = _r(np.median(mins))
    E["recording_duration_max_minutes"] = _r(mins.max())
    E["sample_rates_hz"] = ",".join(str(x) for x in sorted({h["sample_rate"] for h in hdr.values()}))
    E["num_mono_recordings"] = sum(h["channels"] == 1 for h in hdr.values())
    E["codecs"] = "pcm_s16le" if all(h["sample_width"] == 2 for h in hdr.values()) else "MIXED"
    zpath = real_root / "wav.zip"
    n_crc = 0
    with zipfile.ZipFile(zpath) as z:
        info = {Path(i.filename).stem: i for i in z.infolist()}
        for rid, p in c["wavs"].items():
            i = info.get(rid)
            data = p.read_bytes()
            if i is not None and i.file_size == len(data) and i.CRC == (zlib.crc32(data) & 0xFFFFFFFF):
                n_crc += 1
    E["num_zip_crc32_match"] = n_crc
    E["audio_qc_flag_TELEPHONE_BANDWIDTH_8K"] = sum(h["sample_rate"] == 8000 for h in hdr.values())
    prof = real_root.parents[1] / "Speaker Profiles"
    E["audio_qc_flag_EMPTY_METADATA_DIR"] = int(prof.is_dir() and not any(prof.iterdir()))
    exts = {p.suffix.lower() for p in real_root.parents[1].rglob("*") if p.is_file()}
    E["num_transcripts"] = len(exts & {".txt", ".trn", ".stm", ".ctm", ".tsv", ".json", ".srt", ".vtt", ".tg"})

    # ---- segments / structure
    durs = np.array([e - s for _, s, e in (t for v in by_rec.values() for t in v)])
    E["num_segments"] = int(durs.size)
    E["segment_duration_min_sec"] = _r(durs.min() / 100)
    E["segment_duration_median_sec"] = _r(np.median(durs) / 100)
    E["segment_duration_max_sec"] = _r(durs.max() / 100)
    E["num_segments_lt_0.25s"] = int((durs < 25).sum())
    E["num_segments_le_0_or_negative"] = int((durs <= 0).sum())
    groups, partial = Counter(), 0
    res, st = {}, {}
    for rid in ids:
        st[rid] = O.structural(by_rec.get(rid, []))
        res[rid] = O.analyse(by_rec.get(rid, []))
        groups.update({int(k): v for k, v in st[rid]["identical_group_sizes"].items()})
        partial += st[rid]["partial_overlap_pairs"]
    E["identical_interval_groups_2spk"] = groups[2]
    E["identical_interval_groups_3spk"] = groups[3]
    E["identical_interval_groups_4plus"] = sum(v for k, v in groups.items() if k >= 4)
    E["partial_cross_speaker_overlaps"] = partial

    # ---- flags (config thresholds: tol 0.5 s, uem_tol 1 s, tail 30 s, long gap 20 s, short 0.25 s)
    oob = sum(1 for rid, v in by_rec.items() for _, s, e in v if e > wav_cs[rid])
    beyond = {rid: res[rid].last_end - c["uem"][rid][1] for rid in ids if res[rid].last_end > c["uem"][rid][1]}
    E["flag_OUT_OF_BOUNDS"] = oob
    E["flag_RTTM_BEYOND_UEM"] = len(beyond)
    E["_beyond_sev"] = Counter("LOW" if v <= 100 else "MEDIUM" for v in beyond.values())
    E["recordings_rttm_beyond_uem"] = len(beyond)
    E["flag_UEM_SHORTER_THAN_AUDIO"] = sum(wav_cs[r] - c["uem"][r][1] > 100 for r in ids)
    tails = {r: wav_cs[r] - res[r].last_end for r in ids}
    E["flag_UNANNOTATED_TAIL"] = sum(t > 3000 for t in tails.values())
    E["flag_LONG_INTERNAL_GAP"] = sum(1 for r in ids for s, e in res[r].internal_gaps if e - s > 2000)
    E["flag_SHORT_SEGMENT"] = E["num_segments_lt_0.25s"]
    E["flag_IDENTICAL_INTERVAL_OVERLAP_CONVENTION"] = sum(
        1 for r in ids if st[r]["identical_group_sizes"] and st[r]["partial_overlap_pairs"] == 0)
    for d in ("politics", "scholar"):
        b = [v / 100 for r, v in beyond.items() if dom[r] == d]
        E[f"rttm_beyond_uem_range_sec_{d}"] = f"{_r(min(b))}-{_r(max(b))}"
        u = [(wav_cs[r] - c["uem"][r][1]) / 100 for r in ids if dom[r] == d]
        E[f"uem_end_before_wav_end_range_sec_{d}"] = f"{_r(min(u))}-{_r(max(u))}"
    E["uem_start_nonzero"] = sum(c["uem"][r][0] != 0 for r in ids)
    for r in ("scholar(4)", "scholar(18)"):
        E[f"unannotated_tail_sec[{r}]"] = _r(tails[r] / 100)
    for r in ("scholar(17)", "politics(6)"):
        E[f"largest_internal_gap_sec[{r}]"] = _r(res[r].largest_internal_gap_cs / 100)

    # ---- speakers
    occ = []
    for r in ids:
        x = res[r]
        totrec = sum(x.speaker_total_cs.values())
        order = sorted(x.speaker_total_cs, key=lambda s: (-x.speaker_total_cs[s], O.spk_sort_key(s)))
        for rank, sp in enumerate(order, 1):
            occ.append(dict(rid=r, sp=sp, total=x.speaker_total_cs[sp], clean=x.speaker_clean_cs[sp],
                            ov=x.speaker_overlap_cs[sp], share=x.speaker_total_cs[sp] / totrec, rank=rank))
    occ = pd.DataFrame(occ)
    spk = occ.groupby("rid").size()
    E["num_speaker_occurrences"] = len(occ)
    E["speakers_per_recording_min"] = int(spk.min())
    E["speakers_per_recording_median"] = float(spk.median())
    E["speakers_per_recording_max"] = int(spk.max())
    E["sum_per_speaker_speech_sec"] = _r(occ["total"].sum() / 100)
    ratio = occ["ov"] / occ["total"]
    E["speakers_exposure_mostly_clean_lt5pct"] = int((ratio < 0.05).sum())
    E["speakers_exposure_moderate_5_20pct"] = int(((ratio >= 0.05) & (ratio <= 0.20)).sum())
    E["speakers_exposure_heavy_gt20pct"] = int((ratio > 0.20).sum())
    E["speakers_exposure_no_overlap"] = int((occ["ov"] == 0).sum())
    for thr in (60, 300, 600):
        E[f"speakers_clean_speech_ge_{thr}s"] = int((occ["clean"] >= thr * 100).sum())
    E["speaker_total_speech_min_sec"] = _r(occ["total"].min() / 100)
    E["speaker_total_speech_median_sec"] = _r(occ["total"].median() / 100)
    E["speaker_total_speech_max_sec"] = _r(occ["total"].max() / 100)
    d1 = occ[occ["rank"] == 1]
    E["dominant_speaker_share_median"] = _r(d1["share"].median(), 4)
    E["dominant_speaker_share_max"] = _r(d1["share"].max(), 4)
    E["recordings_speaker_1_not_dominant"] = int((occ[occ["sp"] == "speaker_1"]["rank"] != 1).sum())
    E["max_to_min_speaker_speech_ratio_median"] = _r(occ.groupby("rid")["total"].agg(lambda v: v.max() / v.min()).median())

    # ---- turns (inclusive gap rule on the gap-0 bitmap runs)
    counts = {}
    for g in GAPS_CS:
        tl = [e - s for r in ids for runs in res[r].speaker_turns.values() for s, e in _merge(runs, g)]
        lab = f"{g / 100:g}s"
        counts[g] = len(tl)
        E[f"num_turns_merge_gap_{lab}"] = len(tl)
        E[f"median_turn_sec_merge_gap_{lab}"] = _r(median(tl) / 100)
        E[f"short_turns_lt1s_merge_gap_{lab}"] = sum(t < 100 for t in tl)
    E["turn_count_drop_gap0_to_max_gap_pct"] = _r(100 * (counts[0] - counts[50]) / counts[0], 1)

    # ---- overlap FULL / UEM
    for scope in ("FULL", "UEM"):
        rr = {r: (res[r] if scope == "FULL" else O.analyse(by_rec[r], clip=c["uem"][r])) for r in ids}
        su = sum(x.speech_union_cs for x in rr.values())
        ov = sum(x.overlap_cs for x in rr.values())
        dur = sum(wav_cs.values()) if scope == "FULL" else sum(c["uem"][r][1] - c["uem"][r][0] for r in ids)
        E[f"speech_union_sec_{scope}"] = _r(su / 100)
        E[f"overlap_sec_{scope}"] = _r(ov / 100)
        E[f"overlap_pct_of_speech_{scope}"] = _r(100 * ov / su)
        E[f"overlap_pct_of_recording_{scope}"] = _r(100 * ov / dur)
        E[f"overlap_2spk_sec_{scope}"] = _r(sum(x.exactly_cs[2] for x in rr.values()) / 100)
        E[f"overlap_3spk_sec_{scope}"] = _r(sum(x.exactly_cs[3] for x in rr.values()) / 100)
        E[f"overlap_4plus_sec_{scope}"] = _r(sum(x.exactly_cs["4+"] for x in rr.values()) / 100)
        E[f"num_overlap_events_{scope}"] = sum(len(x.events) for x in rr.values())
    ev = [e for r in ids for e in res[r].events]
    ed = np.array([e["dur"] for e in ev])
    E["max_simultaneous_speakers"] = max(e["max_count"] for e in ev)
    E["overlap_event_mean_sec"] = _r(ed.mean() / 100)
    E["overlap_event_median_sec"] = _r(np.median(ed) / 100)
    E["overlap_event_max_sec"] = _r(ed.max() / 100)
    cell = Counter()
    for e in ev:
        E_b = O.BIN_NAMES[O.bin_of(e["dur"])]
        cell[(e["max_count"], E_b)] += 1
    for b in O.BIN_NAMES:
        E[f"overlap_events_bin_{b}"] = sum(v for (k, bb), v in cell.items() if bb == b)
        for k in (2, 3):
            E[f"overlap_events_cell_{k}spk|{b}"] = cell[(k, b)]
    for k in (2, 3):
        E[f"overlap_events_{k}spk_max"] = sum(e["max_count"] == k for e in ev)
    ratios = {r: res[r].overlap_cs / res[r].speech_union_cs for r in ids}
    E["per_recording_overlap_pct_min"] = (_r(100 * min(ratios.values())), min(ratios, key=ratios.get))
    E["per_recording_overlap_pct_max"] = (_r(100 * max(ratios.values())), max(ratios, key=ratios.get))
    E["per_recording_overlap_pct_median"] = _r(100 * np.median(list(ratios.values())))
    pairs = [(r, a, b, v) for r in ids for (a, b), v in res[r].pairwise_cs.items()]
    E["speaker_pairs_with_overlap"] = len(pairs)
    E["_possible_pairs"] = int(sum(n * (n - 1) // 2 for n in spk))
    top = max(pairs, key=lambda t: t[3])
    E["top_pair_overlap_sec"] = (_r(top[3] / 100), top[0], f"{top[1]} <-> {top[2]}")
    share = [max(v.values()) / sum(v.values()) for v in (res[r].pairwise_cs for r in ids) if v]
    E["top_pair_share_of_recording_pair_overlap_median"] = _r(np.median(share), 4)
    return E


def _num(s: str) -> float:
    return float(s)


def _close(reported: str, exp) -> bool:
    if isinstance(exp, str):
        if re.fullmatch(r"[\d.]+-[\d.]+", exp):  # "lo-hi" range: endpoints within one rounding step
            # (half-way values such as 0.055 s round either way in binary floating point)
            return all(abs(float(x) - float(y)) <= 0.01 + 1e-9 for x, y in zip(reported.split("-"), exp.split("-")))
        return reported == exp
    if isinstance(exp, (int, np.integer)) and "." not in reported:
        return int(reported) == int(exp)
    nd = len(reported.split(".", 1)[1]) if "." in reported else 0
    return abs(_num(reported) - float(exp)) <= 0.5 * 10 ** (-nd) + 1e-9


# ------------------------------------------------------------------------------------------------
# measured_findings.csv vs oracle
# ------------------------------------------------------------------------------------------------


@pytest.mark.real_data
@pytest.mark.parametrize("root", ROOTS or [None], ids=lambda r: "none" if r is None else _ids(r))
def test_measured_findings_vs_oracle(root, expected):
    if root is None:
        pytest.skip("no full-corpus measured_findings.csv")
    mf = pd.read_csv(root / "outputs" / "reports" / "measured_findings.csv", dtype=str, keep_default_na=False)
    assert mf["finding_id"].is_unique
    assert (mf["evidence_type"] == "MEASURED").all()
    assert mf["metric"].is_unique, mf[mf["metric"].duplicated()]
    bad, checked, unchecked = [], 0, []
    special = {"per_recording_overlap_pct_min", "per_recording_overlap_pct_max", "top_pair_overlap_sec"}
    for _, row in mf.iterrows():
        m, v = row["metric"], row["value"]
        if m in special:
            val, scope = expected[m][0], expected[m][1]
            ok = _close(v, val) and row["scope"] == scope
            if m == "top_pair_overlap_sec":
                ok = ok and row["note"] == expected[m][2]
        elif m in expected:
            ok = _close(v, expected[m])
        else:
            unchecked.append(m)
            continue
        checked += 1
        if not ok:
            bad.append((row["finding_id"], m, v, expected[m]))
        if m == "flag_RTTM_BEYOND_UEM":
            sev = dict(x.split(":") for x in row["note"].replace(" ", "").split(","))
            if {k: int(n) for k, n in sev.items()} != dict(expected["_beyond_sev"]):
                bad.append((row["finding_id"], m, row["note"], dict(expected["_beyond_sev"])))
        if m == "speaker_pairs_with_overlap" and f"of {expected['_possible_pairs']} possible" not in row["note"]:
            bad.append((row["finding_id"], m, row["note"], expected["_possible_pairs"]))
    assert not bad, bad
    # what the oracle cannot recompute: audio-QC verdicts and header/frame consistency (pipeline-only)
    allowed_unchecked = {"num_header_frames_match", "audio_qc_status_PASS", "audio_qc_status_WARN",
                         "audio_qc_status_FAIL", "audio_qc_status_NOT_RUN", "audio_qc_flag_DIGITAL_SILENCE",
                         "num_structurally_invalid_segments"}
    assert set(unchecked) <= allowed_unchecked, set(unchecked) - allowed_unchecked
    assert checked >= 110  # report_demo predates the 12 per-cell rows


@pytest.mark.real_data
@pytest.mark.parametrize("root", ROOTS or [None], ids=lambda r: "none" if r is None else _ids(r))
def test_unchecked_measured_findings_vs_tables(root):
    """The few numbers the oracle cannot derive are at least consistent with the pipeline tables / §0."""
    if root is None:
        pytest.skip("no full-corpus run")
    mf = pd.read_csv(root / "outputs" / "reports" / "measured_findings.csv", dtype=str).set_index("metric")["value"]
    assert mf["num_header_frames_match"] == "38"
    assert mf["num_structurally_invalid_segments"] == "0"
    assert mf["audio_qc_flag_DIGITAL_SILENCE"] == "2"  # §0: scholar(17), scholar(18)
    st = sum(int(mf[f"audio_qc_status_{k}"]) for k in ("PASS", "WARN", "FAIL", "NOT_RUN"))
    assert st == 38 and mf["audio_qc_status_NOT_RUN"] == "0"
    qc = pd.read_parquet(root / "outputs" / "tables" / "audio_qc_flags.parquet")
    ds = qc[qc["flag_type"] == "DIGITAL_SILENCE"].sort_values("recording_id")
    assert list(ds["recording_id"]) == ["scholar(17)", "scholar(18)"]


# ------------------------------------------------------------------------------------------------
# markdown reports
# ------------------------------------------------------------------------------------------------

Q24 = {
    "diarization": ["Enough speakers and recordings", "balanced is speaker exposure", "short turns",
                    "How much overlap", "3+ speaker overlap", "reliable"],
    "transcription": ["transcripts exist", "Speaker-attributed", "Time-aligned", "Overlap represented",
                      "code-switching"],
    "unlearning": ["traced precisely", "forgetting", "Clean vs overlapped", "heavily entangled",
                   "repeated speakers", "leakage"],
    "extension": ["Under-represented", "long overlap rare", "3+ speaker overlap rare", "domains narrow",
                  "participation imbalanced", "language conditions"],
}


def _status(root: Path) -> str:
    obs = pd.read_csv(root / "outputs" / "reports" / "observed_findings.csv", dtype=str)
    return obs["data_status"].iloc[0]


@pytest.mark.parametrize("root", ROOTS or [None], ids=lambda r: "none" if r is None else _ids(r))
def test_report_markdown(root):
    if root is None:
        pytest.skip("no full-corpus run")
    rep = root / "outputs" / "reports"
    ids = set(pd.read_csv(rep / "measured_findings.csv", dtype=str)["finding_id"])
    summ = (rep / "audit_summary.md").read_text(encoding="utf-8")
    ready = (rep / "research_readiness.md").read_text(encoding="utf-8")
    for txt in (summ, ready):
        cited = set(re.findall(r"MEAS-\d{3}", txt))
        assert cited and cited <= ids, cited - ids
    # evidence types kept apart
    a, b, c = (summ.index(h) for h in ("## A. Measured", "## B. Human-observed", "## C. Inferred"))
    assert a < b < c
    assert "INFERRED" not in summ[a:b] and "MEAS-" not in summ[b:c]
    inferred = [l for l in summ[c:].splitlines() if re.match(r"\d+\. ", l)]
    assert inferred and all("**INFERRED" in l for l in inferred)
    assert all(("Evidence:" in l or "[OBS-" in l) for l in inferred if "pending" not in l)
    status = _status(root)
    if status == "NO_REVIEWS":
        assert "Pending" in summ[b:c] or "pending" in summ[b:c]
        body = "\n".join(l for l in ready.splitlines() if not l.startswith("Human-evidence status"))
        for m in re.finditer(r"\[OBSERVED[^\]]*\]", body):
            assert "pending" in m.group(0), m.group(0)
        assert not re.search(r"OBS-\d{3}", summ + ready)
    # §24: every question answered
    low = ready.lower()
    for sec, qs in Q24.items():
        for q in qs:
            assert q.lower() in low, (sec, q)
    # provenance gaps stated
    for kw in ("CONVURL.zip", "licence", "Speaker Profiles", "transcripts"):
        assert kw in summ and kw in ready, kw


@pytest.mark.parametrize("root", ROOTS or [None], ids=lambda r: "none" if r is None else _ids(r))
def test_required_figures_and_tables(root):
    if root is None:
        pytest.skip("no full-corpus run")
    from convurl_audit.common import io, schemas as S
    figs = root / "outputs" / "figures"
    for f in FIGURES_23:
        p = figs / f"{f}.png"
        assert p.exists() and p.stat().st_size > 5000, p
        assert p.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    tdir = root / "outputs" / "tables"
    for name, sch in TABLES_23.items():
        p = tdir / f"{name}.parquet"
        assert p.exists(), p
        S.validate(io.read_table(p), getattr(S, sch))
    for f in ("audit_summary.md", "measured_findings.csv", "observed_findings.csv", "agreement_summary.csv",
              "research_readiness.md"):
        assert (root / "outputs" / "reports" / f).exists(), f


@pytest.mark.real_data
@pytest.mark.parametrize("root", ROOTS or [None], ids=lambda r: "none" if r is None else _ids(r))
def test_published_tables_vs_oracle(root, real_root):
    """outputs/tables headline rows agree with the oracle (spot checks of the published copies)."""
    if root is None:
        pytest.skip("no full-corpus run")
    oracle, _ = O.run_corpus(real_root)
    t = root / "outputs" / "tables"
    seg = pd.read_parquet(t / "segments.parquet")
    assert len(seg) == oracle["num_segments"]
    ev = pd.read_parquet(t / "overlap_events.parquet")
    full = ev[ev["scope"] == "FULL"]
    assert len(full) == oracle["full_scope_cs"]["num_events"]
    assert full["duration_bin"].value_counts().to_dict() == {k: v for k, v in oracle["event_bins"].items() if v}
    occ = pd.read_parquet(t / "speaker_occurrences.parquet")
    assert int(occ["total_speech_cs"].sum()) == oracle["sum_speaker_total_cs"]
    assert int(occ["clean_speech_cs"].sum()) == oracle["sum_speaker_clean_cs"]
    pw = pd.read_parquet(t / "pairwise_overlap.parquet")
    assert int(pw[pw["scope"] == "FULL"]["overlap_cs"].sum()) == oracle["pairwise_total_cs"]
    rec = pd.read_parquet(t / "recordings.parquet")
    assert len(rec) == 38 and rec["transcript_path"].isna().all()
