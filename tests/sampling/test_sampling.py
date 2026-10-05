"""A5 sampling: unit tests, fixture-corpus invariants, real-data golden counts (marker real_data)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from convurl_audit.common import io, paths, stages
from convurl_audit.common import schemas as S
from convurl_audit.common.config import load_config
from convurl_audit.sampling.intervals import Coverage, Occupancy, gaps, merge
from convurl_audit.sampling.select import Cand, cut_target, make_pool

FIXTURE_CONFIG = Path(__file__).resolve().parents[1] / "fixtures" / "fixture_config.yaml"
UPSTREAM = ["inventory", "audio_qc", "annotations", "overlap", "speakers"]


# 10 s fixture recordings: small quotas / short targets so every queue gets items
SMALL = {"sampling": {"deep_audit": {"random_speech_control": 2, "random_nonspeech_control": 1, "max_target_sec": 1.0,
                                     "context_sec": 0.5},
                      "overlap_validation": {"max_target_sec": 0.5, "context_sec": 0.5, "per_cell_2spk": 1,
                                             "per_cell_3spk": 1}}}


def _cfg(root: Path, real: bool = False, run_name: str = "main"):
    if real:
        return load_config(overrides={"output_root": str(root), "run_name": run_name})
    return load_config(path=FIXTURE_CONFIG, overrides={"output_root": str(root), "run_name": run_name, **SMALL})


def _internal(cfg) -> pd.DataFrame:
    return io.read_table(paths.intermediate_dir(cfg, "sampling") / "queue_internal.parquet", S.QUEUE_INTERNAL)


def _durations(cfg) -> dict[str, int]:
    b = io.read_table(paths.intermediate_dir(cfg, "audio_qc") / "recordings_base.parquet")
    return {r: int(n) * 100 // int(sr) for r, n, sr in zip(b["recording_id"], b["num_frames"], b["sample_rate"])}


def check_invariants(cfg, df: pd.DataFrame) -> None:
    S.validate(df, S.QUEUE_INTERNAL, strict=True)
    assert df["review_id"].is_unique
    for q, prefix in (("quick_scan", "Q"), ("deep_audit", "D"), ("overlap_validation", "O")):
        sub = df[df["queue"] == q]
        assert sub["review_id"].str.startswith(prefix).all()
        assert sorted(sub["order_index"]) == list(range(len(sub)))
    assert ((df["inclusion_prob"] > 0) & (df["inclusion_prob"] <= 1)).all()
    dur = _durations(cfg)
    assert (df["target_end_cs"] > df["target_start_cs"]).all()
    assert (df["target_duration_cs"] == df["target_end_cs"] - df["target_start_cs"]).all()
    assert (df["clip_start_cs"] >= 0).all()
    assert (df["clip_end_cs"] <= df["recording_id"].map(dur)).all()
    assert ((df["clip_start_cs"] <= df["target_start_cs"]) & (df["target_end_cs"] <= df["clip_end_cs"])).all()
    for c in ("target_start", "target_end", "clip_start", "clip_end"):
        assert np.allclose(df[f"{c}_sec"], df[f"{c}_cs"] / 100)
    # no overlapping targets within a queue, nor across deep + overlap, in the same recording
    for group in (["quick_scan"], ["deep_audit", "overlap_validation"]):
        sub = df[df["queue"].isin(group)]
        for _, g in sub.groupby("recording_id"):
            g = g.sort_values("target_start_cs")
            assert (g["target_start_cs"].to_numpy()[1:] >= g["target_end_cs"].to_numpy()[:-1]).all()
    # double review subset only from deep / overlap
    dr = df[df["in_double_review"]]
    assert set(dr["queue"]) <= {"deep_audit", "overlap_validation"}


# --------------------------------------------------------------------------------------------
# unit
# --------------------------------------------------------------------------------------------


def test_interval_helpers():
    u = merge([(5, 10), (0, 3), (3, 4), (8, 12)])
    assert u == [(0, 4), (5, 12)]
    assert gaps(u, 0, 20) == [(4, 5), (12, 20)]
    cov = Coverage(u)
    assert list(cov.covered(np.array([0, 2, 4, 11]), np.array([20, 6, 5, 30]))) == [11, 3, 0, 1]
    assert list(Coverage([]).covered(np.array([0]), np.array([10]))) == [0]
    occ = Occupancy()
    occ.add("r", 10, 20)
    assert occ.collides("r", 15, 25) and not occ.collides("r", 20, 30) and not occ.collides("x", 10, 20)


def test_cut_target_window_deterministic_and_clamped():
    c = Cand("r", 100, 5000, "a", "ref", "x", 800)
    t1 = cut_target(c, 1, "q", "s", 10_000)
    assert t1 == cut_target(c, 1, "q", "s", 10_000)
    assert t1[1] - t1[0] == 800 and 100 <= t1[0] and t1[1] <= 5000
    assert cut_target(Cand("r", 100, 5000, "a", None, "x", 800, "start"), 1, "q", "s", 10_000) == (100, 900)
    assert cut_target(Cand("r", 100, 5000, "a", None, "x", 800, "end"), 1, "q", "s", 10_000) == (4200, 5000)
    assert cut_target(Cand("r", 9900, 10500, "a", None, "x", 800), 1, "q", "s", 10_000) == (9900, 10_000)
    assert cut_target(Cand("r", 10_100, 10_500, "a", None, "x", 800), 1, "q", "s", 10_000) is None


def test_cellpool_balances_cells_and_resamples_collisions():
    cands = [Cand("r1", i * 1000, i * 1000 + 500, "A", f"a{i}", "x", 500) for i in range(10)]
    cands += [Cand("r2", i * 1000, i * 1000 + 500, "B", f"b{i}", "x", 500) for i in range(3)]
    occ = Occupancy()
    occ.add("r1", 0, 5000)  # blocks a0..a4
    pool = make_pool(7, "q", "s", cands)
    got = pool.draw(8, seed=7, durations={"r1": 10**6, "r2": 10**6}, occ=occ, is_control=False)
    pool.assign_probs(got)
    cells = [p.cand.cell for p in got]
    assert cells.count("B") == 3 and cells.count("A") == 5  # B exhausted, A fills
    assert all(p.target_start >= 5000 for p in got if p.cand.cell == "A")
    assert 0 < pool.collisions <= 5  # drawing stops once the quota is met
    assert {p.inclusion_prob for p in got if p.cand.cell == "B"} == {1.0}
    assert {p.inclusion_prob for p in got if p.cand.cell == "A"} == {0.5}
    # same seed -> same picks
    pool2 = make_pool(7, "q", "s", cands)
    occ2 = Occupancy()
    occ2.add("r1", 0, 5000)
    got2 = pool2.draw(8, seed=7, durations={"r1": 10**6, "r2": 10**6}, occ=occ2, is_control=False)
    assert [p.cand for p in got] == [p.cand for p in got2]


# --------------------------------------------------------------------------------------------
# fixture corpus
# --------------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def fixture_run(tmp_path_factory):
    cfg = _cfg(tmp_path_factory.mktemp("a5fix"))
    stages.run_stages(cfg, UPSTREAM + ["sampling"], None)
    return cfg


def test_fixture_invariants(fixture_run):
    cfg = fixture_run
    df = _internal(cfg)
    check_invariants(cfg, df)
    # 10 s recordings < intro_skip: quick scan falls back but still yields 3 windows per recording
    q = df[df["queue"] == "quick_scan"]
    assert q.groupby("recording_id").size().to_dict() == {"synth(1)": 3, "synth(2)": 3, "synth(3)": 3}
    rep = (paths.intermediate_dir(cfg, "sampling") / "sampling_report.md").read_text(encoding="utf-8")
    assert "shorter than 3 x 15 s" in rep
    assert "synth(3) third_1: no 1 s-grid window" in rep  # unannotated recording -> best-covered fallback
    assert "SHORTFALL" in rep  # tiny corpus cannot fill quotas
    r = pd.read_csv(paths.intermediate_dir(cfg, "sampling") / "sampling_report.csv")
    assert (r["shortfall"] == (r["requested"] - r["selected"] - r["borrowed_in"]).clip(lower=0)).all()
    # tiny corpus: nearly all deep/overlap items are hidden double-review items, which H2 never uses
    assert len(pd.read_csv(paths.intermediate_dir(cfg, "sampling") / "h2_sanity_sample.csv")) >= 2


def test_fixture_sampling_writes_nothing_to_handoff(fixture_run):
    handoff = paths.handoff_dir(fixture_run)
    assert not handoff.exists() or not list(handoff.rglob("queue_internal*"))


def test_fixture_deterministic(fixture_run, tmp_path):
    cfg2 = _cfg(tmp_path)
    stages.run_stages(cfg2, UPSTREAM + ["sampling"], None)
    a, b = _internal(fixture_run), _internal(cfg2)
    assert io.frame_content_hash(a) == io.frame_content_hash(b)
    for name in ("sampling_report.csv", "h2_sanity_sample.csv", "sampling_report.md", "queue_internal.parquet"):
        assert (paths.intermediate_dir(fixture_run, "sampling") / name).read_bytes() == \
               (paths.intermediate_dir(cfg2, "sampling") / name).read_bytes()


def test_fixture_subset_and_empty_pools(tmp_path):
    cfg = _cfg(tmp_path)
    stages.run_stages(cfg, UPSTREAM + ["sampling"], ["synth(3)"])  # no annotation at all
    df = _internal(cfg)
    check_invariants(cfg, df)
    assert set(df["queue"]) == {"quick_scan"} and len(df) == 3


# --------------------------------------------------------------------------------------------
# real data
# --------------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def real_run(tmp_path_factory):
    cfg = _cfg(tmp_path_factory.mktemp("a5real"), real=True)
    stages.run_stages(cfg, UPSTREAM + ["sampling"], None)
    return cfg


@pytest.mark.real_data
def test_real_counts_and_strata(real_run):
    cfg = real_run
    df = _internal(cfg)
    check_invariants(cfg, df)
    counts = df["queue"].value_counts().to_dict()
    assert counts == {"quick_scan": 114, "deep_audit": 100, "overlap_validation": 90}
    assert (df[df["queue"] == "quick_scan"].groupby("recording_id").size() == 3).all()
    dr = df[df["in_double_review"]]
    assert len(dr[dr["queue"] == "deep_audit"]) == 30 and dr[dr["queue"] == "deep_audit"]["is_control"].sum() == 10
    assert len(dr[dr["queue"] == "overlap_validation"]) == 15
    assert dr[dr["queue"] == "overlap_validation"]["is_control"].sum() == 3
    rep = pd.read_csv(paths.intermediate_dir(cfg, "sampling") / "sampling_report.csv")
    for st in cfg["sampling"]["deep_audit"]:
        if st in ("max_target_sec", "context_sec"):
            continue
        row = rep[(rep["queue"] == "deep_audit") & (rep["stratum"] == st)]
        assert len(row) == 1
        n = int((df["stratum"] == st).sum())
        assert n == cfg["sampling"]["deep_audit"][st] or int(row["shortfall"].iloc[0]) > 0
    # every overlap cell credited in full (own + borrowed)
    ov = rep[(rep["queue"] == "overlap_validation") & rep["stratum"].str.contains(r"\|")]
    assert len(ov) == 12 and (ov["shortfall"] == 0).all()
    assert (rep[rep["stratum"].isin(["2spk|<0.25", "3spk|<0.25"])]["borrowed_in"] > 0).all()
    # forced tails
    tails = df[(df["stratum"] == "gap_or_tail") & df["selection_reason"].str.startswith("unannotated_tail_flagged")]
    assert set(tails["recording_id"]) == {"scholar(4)", "scholar(18)"}
    # random controls present and flagged
    assert (df[df["stratum"].isin(["random_speech_control", "random_nonspeech_control",
                                   "control_speaker_change", "control_clean"])]["is_control"]).all()
    assert int((df["stratum"] == "random_speech_control").sum()) == 30


@pytest.mark.real_data
def test_real_targets_line_up_with_rttm(real_run):
    cfg = real_run
    df = _internal(cfg)
    ev = io.read_table(paths.intermediate_dir(cfg, "overlap") / "overlap_events.parquet").set_index("event_id")
    ovl = df[df["selection_reason"].str.startswith("overlap_event")]
    assert len(ovl) >= 90
    for r in ovl.itertuples():
        e = ev.loc[r.source_ref]
        assert e["recording_id"] == r.recording_id
        assert r.target_start_cs == e["start_cs"] and r.target_end_cs <= e["end_cs"]
    atoms = io.read_table(paths.intermediate_dir(cfg, "overlap") / "activity_atoms.parquet")
    atoms = atoms[atoms["scope"] == "FULL"]
    ctrl = df[df["stratum"].isin(["control_clean", "control_speaker_change", "speaker_change_no_overlap"])]
    for r in ctrl.itertuples():  # no annotated overlap anywhere in a clean / speaker-change target
        a = atoms[(atoms["recording_id"] == r.recording_id) & (atoms["end_cs"] > r.target_start_cs)
                  & (atoms["start_cs"] < r.target_end_cs)]
        assert (a["active_speaker_count"] == 1).all()
        if r.stratum == "control_clean":
            assert a["speaker_ids"].map(tuple).nunique() == 1


@pytest.mark.real_data
def test_real_rerun_identical(real_run):
    cfg = real_run
    p = paths.intermediate_dir(cfg, "sampling") / "queue_internal.parquet"
    before = p.read_bytes()
    stages.run_stages(cfg, ["sampling"], None)
    assert p.read_bytes() == before


# --------------------------------------------------------------------------------------------
# QA C3: H2 never un-blinds double review; target length never reveals controls / speaker changes
# --------------------------------------------------------------------------------------------


def _h2_disjoint_from_double_review(cfg) -> None:
    df = _internal(cfg)
    h2 = pd.read_csv(paths.intermediate_dir(cfg, "sampling") / "h2_sanity_sample.csv")
    assert len(h2)
    assert not set(h2["review_id"]) & set(df[df["in_double_review"]]["review_id"])


def _ks(a, b) -> float:
    a, b = np.sort(np.asarray(a, float)), np.sort(np.asarray(b, float))
    grid = np.concatenate([a, b])
    return float(np.max(np.abs(np.searchsorted(a, grid, "right") / len(a) - np.searchsorted(b, grid, "right") / len(b))))


def test_fixture_h2_excludes_double_review(fixture_run):
    _h2_disjoint_from_double_review(fixture_run)


def test_ks_helper():
    assert _ks([1, 2, 3], [1, 2, 3]) == 0.0
    assert _ks([1, 2], [5, 6]) == 1.0


@pytest.mark.real_data
def test_real_h2_excludes_double_review(real_run):
    _h2_disjoint_from_double_review(real_run)


@pytest.mark.real_data
def test_real_target_lengths_blind(real_run):
    df = _internal(real_run)
    df["L"] = (df["target_duration_cs"] / 100).round(2)
    spk = df["stratum"].str.contains("speaker_change")
    for q in ("deep_audit", "overlap_validation"):
        s = df[df["queue"] == q]
        ctrl, non = s[s["is_control"]]["L"], s[~s["is_control"] & ~spk.loc[s.index]]["L"]
        for name, grp in (("controls", ctrl), ("speaker changes", s[spk.loc[s.index]]["L"])):
            assert grp.value_counts(normalize=True).iloc[0] <= 0.5, (q, name)
            assert _ks(grp, non) < 0.5, (q, name)
            lo, hi = non.quantile(0.1), non.quantile(0.9)
            assert lo <= grp.median() <= hi, (q, name)
            assert grp.nunique() >= min(len(grp), 4), (q, name)


@pytest.mark.real_data
def test_real_speaker_change_inside_target(real_run):
    cfg = real_run
    df = _internal(cfg)
    atoms = io.read_table(paths.intermediate_dir(cfg, "overlap") / "activity_atoms.parquet")
    atoms = atoms[atoms["scope"] == "FULL"]
    items = df[df["stratum"].str.contains("speaker_change")]
    assert len(items) == 18
    rel_pos = []
    for r in items.itertuples():
        a = atoms[(atoms["recording_id"] == r.recording_id) & (atoms["end_cs"] > r.target_start_cs)
                  & (atoms["start_cs"] < r.target_end_cs)].sort_values("start_cs")
        assert (a["active_speaker_count"] == 1).all()
        sets = [tuple(x) for x in a["speaker_ids"]]
        assert len(set(sets)) >= 2, r.review_id  # the change is audible inside the target
        change = int(a["start_cs"].iloc[[i for i in range(1, len(sets)) if sets[i] != sets[i - 1]][0]])
        rel_pos.append((change - r.target_start_cs) / r.target_duration_cs)
    assert min(rel_pos) >= 0.15 and max(rel_pos) <= 0.85
    assert np.std(rel_pos) > 0.05  # not always centred
