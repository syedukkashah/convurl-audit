"""Kappa, Wilson, agreement and observed-findings logic on hand-computed cases."""
from __future__ import annotations

import math

import pytest
from review_synth import queue_internal, write_scenario

from convurl_audit.reporting import observed as O
from convurl_audit.reporting import stats as ST
from convurl_audit.review_import import core


def test_kappa_hand_computed():
    assert ST.cohen_kappa(list("aabb"), list("abbb")) == pytest.approx(0.5)  # po .75, pe .5
    assert ST.cohen_kappa(list("abab"), list("abab")) == pytest.approx(1.0)  # perfect
    assert ST.cohen_kappa(list("aabb"), list("abab")) == pytest.approx(0.0)  # chance level
    # 3 categories: po = 4/6, pe = (2*2 + 2*3 + 2*1)/36 = 12/36
    assert ST.cohen_kappa(list("aabbcc"), list("aabbbb")) == pytest.approx((4 / 6 - 1 / 3) / (1 - 1 / 3))
    assert math.isnan(ST.cohen_kappa(list("aaa"), list("aaa")))  # undefined: p_e == 1
    assert math.isnan(ST.cohen_kappa([], []))


def test_wilson_known_values():
    p, lo, hi = ST.wilson(5, 10)
    assert (p, round(lo, 4), round(hi, 4)) == (0.5, 0.2366, 0.7634)
    p, lo, hi = ST.wilson(0, 10)
    assert (p, lo, round(hi, 4)) == (0.0, 0.0, 0.2775)
    p, lo, hi = ST.wilson(81, 263)  # Wilson's / Newcombe's worked example: 0.2553-0.3662
    assert (round(lo, 4), round(hi, 4)) == (0.2553, 0.3662)
    assert all(math.isnan(x) for x in ST.wilson(0, 0))


def test_bootstrap_deterministic():
    a, b = list("aabbabab"), list("abbbabaa")
    assert ST.bootstrap_ci(a, b, ST.cohen_kappa, 7, 300) == ST.bootstrap_ci(a, b, ST.cohen_kappa, 7, 300)


@pytest.fixture
def findings(tmp_path):
    write_scenario(tmp_path)
    recs, preq, _ = core.load_review_files(tmp_path)
    return core.import_reviews(recs, queue_internal(), preq).findings


def test_agreement_scenario(findings):
    agr, cms = O.agreement(findings, seed=1, n_boot=200)  # 3 pairs < 5 -> insufficient
    assert set(agr["status"]) == {"insufficient data"} and agr["kappa"].isna().all()
    agr, cms = O.agreement(findings, seed=1, n_boot=200, min_pairs=1)
    r = agr[(agr["metric"] == "overlap_present") & (agr["variant"] == "full")].iloc[0]
    # pairs: D0001 YES/YES (original blind), D0002 YES/NO, O0001 YES/YES
    assert r["n_pairs"] == 3 and r["percent_agreement"] == pytest.approx(2 / 3) and r["kappa"] == pytest.approx(0.0)
    r = agr[(agr["metric"] == "audible_speaker_count") & (agr["variant"] == "full")].iloc[0]
    assert r["percent_agreement"] == pytest.approx(1.0)  # original blind "2" used, not the POST_REVEAL "3+"
    r = agr[(agr["metric"] == "annotation_result") & (agr["variant"] == "collapsed_correct_vs_error")].iloc[0]
    assert r["n_pairs"] == 2 and r["kappa"] == pytest.approx(1.0)
    cm = cms["overlap_present"].set_index("perceptual_reviewer \\ audit_engineer")
    assert cm.loc["YES", "YES"] == 2 and cm.loc["YES", "NO"] == 1 and int(cm.values.sum()) == 3


def test_agreement_uncertain_handling():
    import pandas as pd
    rows = []
    pr = ["YES", "NO", "UNCERTAIN", "YES", "NO", "YES"]
    ae = ["YES", "NO", "YES", "YES", "YES", "UNCERTAIN"]
    for i, (a, b) in enumerate(zip(pr, ae)):
        for who, q, v in (("perceptual_reviewer", "overlap_validation", a), ("audit_engineer", "double_review", b)):
            rows.append({"review_id": f"O{i}", "reviewer_id": who, "queue": q, "task_type": "OVERLAP",
                         "agree_overlap_present": v, "agree_audible_speaker_count": "2", "annotation_result": None,
                         "is_control": False, "stratum": "x"})
    agr, _ = O.agreement(pd.DataFrame(rows), seed=3, n_boot=100, min_pairs=1)
    full = agr[(agr["metric"] == "overlap_present") & (agr["variant"] == "full")].iloc[0]
    excl = agr[(agr["metric"] == "overlap_present") & (agr["variant"] == "excl_uncertain")].iloc[0]
    assert full["n_pairs"] == 6 and full["n_pairs_with_uncertain"] == 2 and excl["n_pairs"] == 4
    assert excl["percent_agreement"] == pytest.approx(3 / 4)


def test_observed_findings_scenario(findings):
    obs = O.observed_findings(findings, seed=1, n_boot=200, queue_sizes={"deep_audit": 3})
    assert set(obs["evidence_type"]) == {"OBSERVED"}
    assert obs["finding_id"].is_unique
    h = obs[(obs["category"] == "annotation_error_headline") & (obs["metric"] == "error_rate_any")].iloc[0]
    assert h["n"] == 1 and h["value"] == 1.0  # D0001 random control: MISSED_OVERLAP
    st = obs[(obs["category"] == "annotation_error_by_stratum") & (obs["metric"] == "error_rate_any")]
    assert dict(zip(st["group"], st["value"])) == {"overlap_2spk": 0.0, "random_speech_control": 1.0}
    ov = obs[obs["metric"] == "overlap_confirmed_rate"].iloc[0]
    assert ov["group"] == "2spk|1.00-2.00" and ov["value"] == 1.0
    ctrl = obs[obs["metric"] == "overlap_heard_rate"].iloc[0]
    assert ctrl["group"] == "control_clean" and ctrl["value"] == 0.0
    qc = obs[obs["metric"] == "queue_completion"].iloc[0]
    assert qc["value"] == pytest.approx(1.0)  # 3 deep items answered (one incomplete still counts as a row)
    assert O.modal_quality(findings) == {"politics(1)": "DIFFICULT"}


def test_observed_empty():
    obs = O.observed_findings(core.finalize(__import__("pandas").DataFrame()), seed=1)
    assert len(obs) == 1 and "pending" in obs.iloc[0]["note"]
    agr, cms = O.agreement(core.finalize(__import__("pandas").DataFrame()), seed=1)
    assert (agr["n_pairs"] == 0).all() and set(agr["status"]) == {"insufficient data"}


def test_overlap_cells_never_rate_on_zero_items(findings):
    """N1: every duration-bin x speaker-count cell is listed; empty / all-UNCERTAIN cells get n=0 and no rate,
    and an item counts under its own bin (the stratum of the event), not the bin it was borrowed for."""
    import pandas as pd

    from convurl_audit.reporting import reports as R

    extra = findings[findings["review_id"] == "O0001"].copy()
    extra["review_id"], extra["stratum"], extra["overlap_present"] = "O0099", "3spk|1.00-2.00", "UNCERTAIN"
    extra["audible_speaker_count"] = "UNCERTAIN"
    f = pd.concat([findings, extra], ignore_index=True)
    cells = {c: 5 for c in O.OVERLAP_CELLS}
    cells.update({"2spk|<0.25": 0, "3spk|<0.25": 0, "3spk|0.25-0.50": 0, "3spk|0.50-1.00": 0})
    obs = O.observed_findings(f, seed=1, n_boot=200, overlap_cell_events=cells)
    assert obs["finding_id"].is_unique
    conf = obs[obs["metric"] == "overlap_confirmed_rate"].set_index("group")
    assert set(O.OVERLAP_CELLS) <= set(conf.index)
    assert conf.loc["2spk|1.00-2.00", "value"] == 1.0 and conf.loc["2spk|1.00-2.00", "n"] == 1
    # all answers UNCERTAIN -> 0 decided items -> no rate
    assert conf.loc["3spk|1.00-2.00", "n"] == 0 and math.isnan(conf.loc["3spk|1.00-2.00", "value"])
    assert conf.loc["3spk|1.00-2.00", "note"] == "no items"
    # empty in the corpus -> says so and points at the borrowing
    assert conf.loc["3spk|<0.25", "n"] == 0 and math.isnan(conf.loc["3spk|<0.25", "value"])
    assert "0 RTTM overlap events" in conf.loc["3spk|<0.25", "note"] and "borrowed_for" in conf.loc["3spk|<0.25", "note"]
    assert "5 RTTM overlap events" in conf.loc["2spk|>=5.00", "note"]
    # global invariant: no value on n == 0
    zero = obs[obs["n"] == 0]
    assert zero["value"].isna().all() and zero["note"].str.startswith("no items").all()
    # the report shows "no items", never a percentage, for those cells
    ctx = R.Context(meas=None, obs=obs, agr=O.agreement(f, seed=1, n_boot=50)[0], findings=f, status="SIMULATED",
                    queue_sizes=None, tables=None, recordings=None)
    lines = R.human_section(ctx)
    row = next(x for x in lines if x.startswith("| 3spk\\|<0.25 | overlap_confirmed_rate"))
    assert "| no items | - | 0 |" in row
    assert any("3spk\\|<0.25" in x and "0 RTTM overlap events" in x for x in lines)


def test_overlap_cell_event_counts():
    import pandas as pd

    ev = pd.DataFrame({"scope": ["FULL", "FULL", "FULL", "UEM"], "active_speaker_count": [2, 3, 2, 2],
                       "duration_bin": ["0.25-0.50", "1.00-2.00", "0.25-0.50", "<0.25"]})
    c = O.overlap_cell_event_counts(ev)
    assert c["2spk|0.25-0.50"] == 2 and c["3spk|1.00-2.00"] == 1 and c["2spk|<0.25"] == 0
    assert list(c) == list(O.OVERLAP_CELLS)
