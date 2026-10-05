"""Contract tests for whatever intermediate outputs exist (skip-if-missing).

* every ``data/01_intermediate/<stage>/<table>.parquet`` whose stem names a frozen schema is
  validated with ``convurl_audit.common.schemas.validate``;
* CLAUDE.md §19 invariants are checked on the tables that carry them;
* ``scripts/check_ownership.py --agent ALL`` is run when it exists.
"""
from __future__ import annotations

import subprocess
import sys
import wave
from pathlib import Path

import pandas as pd
import pytest

S = pytest.importorskip("convurl_audit.common.schemas")

REPO = Path(__file__).resolve().parents[2]
INTER = REPO / "data" / "01_intermediate"

# file stem -> schema name, where the stem is not itself a schema name
ALIASES = {"inventory_flags": "audio_qc_flags"}


RUNS = REPO / "outputs" / "_runs"


def _parquets() -> list[Path]:
    """Main-run intermediates plus every run folder's (outputs/_runs/<name>/data/01_intermediate)."""
    out = sorted(INTER.glob("*/*.parquet")) if INTER.is_dir() else []
    if RUNS.is_dir():
        out += sorted(RUNS.glob("*/data/01_intermediate/*/*.parquet"))
    return out


def _handoff_csvs() -> list[Path]:
    return sorted(RUNS.glob("*/handoff_reviewer/queues/*_queue.csv")) if RUNS.is_dir() else []


def _table(stage: str, name: str) -> pd.DataFrame:
    p = INTER / stage / f"{name}.parquet"
    if not p.exists():
        pytest.skip(f"{p.relative_to(REPO).as_posix()} not written yet")
    return pd.read_parquet(p)


def _schema_for(p: Path):
    name = ALIASES.get(p.stem, p.stem)
    return S.TABLES.get(name)


def _durations_cs() -> dict[str, float]:
    """Audio duration per recording in cs: A1 recordings_base if present, else the WAV headers."""
    base = INTER / "inventory" / "recordings_base.parquet"
    out: dict[str, float] = {}
    if base.exists():
        df = pd.read_parquet(base)
        for rid, nf, sr in zip(df["recording_id"], df["num_frames"], df["sample_rate"]):
            if pd.notna(nf) and pd.notna(sr) and sr:
                out[rid] = float(nf) * 100 / float(sr)
        return out
    from convurl_audit.common import paths
    from convurl_audit.common.config import load_config
    cfg = load_config()
    d = paths.audio_dir(cfg)
    for p in sorted(d.glob("*.wav")) if d.is_dir() else []:
        with wave.open(str(p), "rb") as w:
            out[p.stem] = w.getnframes() * 100 / w.getframerate()
    return out


def _oob_tol_cs() -> int:
    try:
        from convurl_audit.common.config import load_config
        return int(round(float(load_config()["annotations"]["out_of_bounds_tol_sec"]) * 100))
    except Exception:
        return 50


# ------------------------------------------------------------------------------------------------
# schema validation of every known table
# ------------------------------------------------------------------------------------------------

_PARQ = _parquets()


@pytest.mark.parametrize("path", _PARQ or [None], ids=[p.relative_to(REPO).as_posix() for p in _PARQ] or ["none"])
def test_schema_validates(path):
    if path is None:
        pytest.skip("no intermediate parquet outputs yet")
    schema = _schema_for(path)
    if schema is None:
        pytest.skip(f"no frozen schema for {path.name} (reported in QA log)")
    from convurl_audit.common import io
    df = io.read_table(path)  # read_table restores Int64 / list columns, then validates
    S.validate(df, schema)


_CSV = _handoff_csvs()


@pytest.mark.parametrize("path", _CSV or [None], ids=[p.relative_to(REPO).as_posix() for p in _CSV] or ["none"])
def test_handoff_queue_csv_validates(path):
    """Reviewer-facing queue CSVs carry exactly the frozen HANDOFF_QUEUE columns (no strata, CLAUDE.md §14)."""
    if path is None:
        pytest.skip("no run folders with handoff queues")
    schema = S.TABLES.get("handoff_queue")
    if schema is None:
        pytest.skip("no HANDOFF_QUEUE schema")
    df = pd.read_csv(path, dtype={"timeline_file": "string"})
    df["timeline_file"] = df["timeline_file"].astype(object).where(df["timeline_file"].notna(), None)
    assert list(df.columns) == list(schema.names)
    S.validate(df, schema)
    assert df["review_id"].is_unique


@pytest.mark.parametrize("path", _PARQ or [None], ids=[p.relative_to(REPO).as_posix() for p in _PARQ] or ["none"])
def test_cs_sec_columns_agree(path):
    if path is None:
        pytest.skip("no intermediate parquet outputs yet")
    df = pd.read_parquet(path)
    checked = 0
    for c in df.columns:
        if c.endswith("_cs") and c[:-3] + "_sec" in df.columns:
            cs = df[c]
            sec = df[c[:-3] + "_sec"]
            m = cs.notna() & sec.notna()
            assert ((cs[m].astype("float64") / 100 - sec[m].astype("float64")).abs() < 1e-9).all(), c
            assert (cs.isna() == sec.isna()).all(), f"{c}: null pattern differs from *_sec"
            checked += 1
        if c.endswith("start_cs") and c.replace("start_cs", "end_cs") in df.columns \
                and c.replace("start_cs", "duration_cs") in df.columns:
            e, d = df[c.replace("start_cs", "end_cs")], df[c.replace("start_cs", "duration_cs")]
            m = df[c].notna() & e.notna() & d.notna()
            assert ((e[m] - df[c][m]) == d[m]).all(), f"{c}: duration != end - start"
    if not checked:
        pytest.skip("no *_cs/*_sec pairs")


# ------------------------------------------------------------------------------------------------
# §19 invariants
# ------------------------------------------------------------------------------------------------


def test_segments_bounds():
    seg = _table("annotations", "segments")
    v = seg[seg["structurally_valid"].astype(bool)]
    assert (v["start_cs"] >= 0).all(), "valid segment with start < 0"
    assert (v["end_cs"] > v["start_cs"]).all(), "valid segment with end <= start"
    dur = _durations_cs()
    tol = _oob_tol_cs()
    over = []
    for rid, g in v.groupby("recording_id"):
        if rid in dur:
            mx = int(g["end_cs"].max())
            if mx > dur[rid] + tol:
                over.append((rid, mx, dur[rid]))
    assert not over, f"valid segments end beyond audio duration + tol: {over}"


def test_segments_ids_and_lines_unique():
    seg = _table("annotations", "segments")
    assert seg["segment_id"].is_unique
    assert not seg.duplicated(["source_annotation", "rttm_line"]).any()


def test_invalid_segments_have_flags():
    seg = _table("annotations", "segments")
    flags = _table("annotations", "annotation_flags")
    bad = seg[~seg["structurally_valid"].astype(bool)]
    if len(bad) == 0:
        pytest.skip("no invalid segments")
    flagged = set(flags["segment_id"].dropna())
    missing = sorted(set(bad["segment_id"]) - flagged)
    assert not missing, f"invalid segments without an invalidating flag: {missing[:10]}"


def test_no_cross_speaker_overlap_flag():
    flags = _table("annotations", "annotation_flags")
    # different-speaker overlap is NOT an error; the convention flag must stay INFO
    conv = flags[flags["flag_type"] == "IDENTICAL_INTERVAL_OVERLAP_CONVENTION"]
    assert (conv["severity"] == "INFO").all()


def test_union_le_duration():
    summ = _table("overlap", "overlap_recording_summary")
    full = summ[summ["scope"] == "FULL"]
    tol = _oob_tol_cs()
    bad = full[full["speech_union_cs"] > full["recording_duration_sec"] * 100 + tol]
    assert bad.empty, bad[["recording_id", "speech_union_cs", "recording_duration_sec"]].to_dict("records")
    uem = summ[summ["scope"] == "UEM"]
    bad = uem[uem["speech_union_cs"] > uem["recording_duration_sec"] * 100 + 1e-6]
    assert bad.empty
    assert (summ["overlap_cs"] <= summ["speech_union_cs"]).all()


def test_overlap_events_ge2():
    ev = _table("overlap", "overlap_events")
    assert (ev["active_speaker_count"] >= 2).all()
    assert (ev["min_active_speaker_count"] >= 2).all()
    assert (ev["duration_cs"] > 0).all()
    for (rid, scope), g in ev.groupby(["recording_id", "scope"]):
        g = g.sort_values("start_cs")
        # maximal: consecutive events neither overlap nor touch
        assert (g["start_cs"].to_numpy()[1:] > g["end_cs"].to_numpy()[:-1]).all(), (rid, scope)


def test_summary_totals_match_events():
    ev = _table("overlap", "overlap_events")
    summ = _table("overlap", "overlap_recording_summary")
    agg = ev.groupby(["recording_id", "scope"])["duration_cs"].agg(["sum", "count"])
    for r in summ.itertuples():
        s, n = agg.loc[(r.recording_id, r.scope)] if (r.recording_id, r.scope) in agg.index else (0, 0)
        assert r.overlap_cs == s and r.num_overlap_events == n, (r.recording_id, r.scope)


def test_speaker_clean_plus_overlap_equals_total():
    so = _table("speakers", "speaker_occurrences")
    assert ((so["clean_speech_cs"] + so["overlap_speech_cs"]) == so["total_speech_cs"]).all()
    assert ((so["overlap_ratio"] >= 0) & (so["overlap_ratio"] <= 1)).all()
    for rid, g in so.groupby("recording_id"):
        assert sorted(g["dominance_rank"]) == list(range(1, len(g) + 1)), rid
        assert abs(g["speech_share"].sum() - 1) < 1e-9, rid


def test_turns_disjoint_per_speaker():
    t = _table("speakers", "turns")
    for (rid, spk), g in t.groupby(["recording_id", "speaker_local_id"]):
        g = g.sort_values("start_cs")
        gap = float(g["merge_gap_sec"].iloc[0]) * 100
        assert (g["start_cs"].to_numpy()[1:] - g["end_cs"].to_numpy()[:-1] > gap).all(), (rid, spk)


def test_recordings_base_facts():
    rb = _table("inventory", "recordings_base")
    assert rb["recording_id"].is_unique
    assert rb["transcript_path"].isna().all()
    for c in ("audio_path", "rttm_path", "uem_path"):
        vals = rb[c].dropna()
        assert not vals.map(lambda s: Path(s).is_absolute() or ":" in s[:3]).any(), f"{c} has absolute paths"


# ------------------------------------------------------------------------------------------------
# ownership
# ------------------------------------------------------------------------------------------------


def test_ownership_script():
    script = REPO / "scripts" / "check_ownership.py"
    if not script.exists():
        pytest.skip("scripts/check_ownership.py not present yet")
    r = subprocess.run([sys.executable, str(script), "--agent", "ALL"], cwd=REPO,
                       capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, f"ownership check failed:\n{r.stdout}\n{r.stderr}"
