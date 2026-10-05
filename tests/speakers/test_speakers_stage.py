"""Fixture-corpus expectations and real-data golden checks for the speakers stage."""
from __future__ import annotations

import pandas as pd
import pytest

from convurl_audit.common import io
from convurl_audit.common import schemas as S
from convurl_audit.speakers import stage


def _run_fixture(cfg):
    from convurl_audit.annotations import stage as ann_stage
    from convurl_audit.overlap import stage as ov_stage
    ann_stage.run(cfg, None)
    ov_stage.run(cfg, None)
    return stage.run(cfg, None)


def test_fixture_expected(fixture_cfg, expected):
    outs = _run_fixture(fixture_cfg)
    occ = io.read_table(outs["speaker_occurrences"], S.SPEAKER_OCCURRENCES)
    turns = io.read_table(outs["turns"], S.TURNS)
    assert len(occ) == expected["corpus"]["speaker_occurrence_rows"]
    assert int(occ["total_speech_cs"].sum()) == expected["corpus"]["sum_speaker_total_speech_cs"]
    assert len(turns) == expected["corpus"]["turns_merge_gap_0"]
    for rec in ("synth-1", "synth-2", "synth-3"):
        e = expected[rec]
        rid = e["recording_id"]
        got = occ[occ.recording_id == rid].set_index("speaker_local_id")
        assert sorted(got.index) == sorted(e["speaker_occurrences"])
        for spk, exp in e["speaker_occurrences"].items():
            for col, v in exp.items():
                if col == "raw_segment_sum_cs":
                    continue
                assert got.loc[spk, col] == pytest.approx(v), (rid, spk, col)
        t = turns[turns.recording_id == rid]
        got_t = sorted(zip(t.speaker_local_id, t.start_cs, t.end_cs, t.num_segments))
        exp_t = sorted((x["speaker_local_id"], x["start_cs"], x["end_cs"], x["num_segments"])
                       for x in e["turns_merge_gap_0"])
        assert got_t == exp_t
    summ = pd.read_csv(outs["speaker_summary"])
    assert len(summ) == len(occ)
    sens = pd.read_csv(outs["turn_sensitivity"])
    assert sens[(sens.recording_id == "ALL") & (sens.merge_gap_sec == 0.0)]["num_turns"].item() == len(turns)


# --------------------------------------------------------------------------------------------
# real data (reads upstream parquet; run the pipeline first)
# --------------------------------------------------------------------------------------------


@pytest.fixture
def real_outputs(real_cfg):
    from convurl_audit.common import paths
    d = paths.intermediate_dir(real_cfg, "speakers")
    if not (d / "speaker_occurrences.parquet").exists() or not stage.input_paths(real_cfg)["segments"].exists():
        pytest.skip("speakers stage outputs absent; run the pipeline first")
    inp = {k: io.read_table(p) for k, p in stage.input_paths(real_cfg).items()}
    return (io.read_table(d / "speaker_occurrences.parquet", S.SPEAKER_OCCURRENCES),
            io.read_table(d / "turns.parquet", S.TURNS), inp, d)


@pytest.mark.real_data
def test_real_golden(real_outputs):
    occ, turns, inp, d = real_outputs
    assert len(occ) == 246
    assert int(occ.total_speech_cs.sum()) == 9_138_492
    assert int(occ.clean_speech_cs.sum()) == 7_824_622
    assert int(occ.overlap_speech_cs.sum()) == 1_313_870
    assert (occ.clean_speech_cs + occ.overlap_speech_cs == occ.total_speech_cs).all()
    for c in ("possible_global_speaker_id", "possible_repeat_speaker", "identity_confidence"):
        assert occ[c].isna().all()
    # turns never exceed segments, per speaker
    assert (occ.turn_count <= occ.num_segments).all()
    assert int(turns.num_segments.sum()) == int(occ.num_segments.sum())
    sens = pd.read_csv(d / "turn_sensitivity.csv")
    assert (sens.num_turns <= sens.num_segments).all()
    # speaker_1 dominant in only 2 of 18 scholar recordings
    dom = occ[occ.dominance_rank == 1]
    sch = dom[dom.recording_id.str.startswith("scholar")]
    assert len(sch) == 18 and int((sch.speaker_local_id == "speaker_1").sum()) == 2


@pytest.mark.real_data
def test_real_segment_overlap_all_or_nothing(real_outputs):
    """Identical-interval convention: each valid segment is either fully clean or fully overlapped."""
    _, _, inp, _ = real_outputs
    seg = inp["segments"]
    seg = seg[seg.structurally_valid]
    atoms = inp["activity_atoms"]
    atoms = atoms[(atoms.scope == "FULL") & (atoms.active_speaker_count >= 2)]
    fully = 0
    for rid, g in seg.groupby("recording_id"):
        a = atoms[atoms.recording_id == rid]
        ivs = [(int(s), int(e), set(ids)) for s, e, ids in zip(a.start_cs, a.end_cs, a.speaker_ids)]
        for spk, s, e in zip(g.speaker_local_id, g.start_cs, g.end_cs):
            ov = sum(max(0, min(e, ae) - max(s, as_)) for as_, ae, ids in ivs if spk in ids)
            assert ov in (0, e - s), (rid, spk, s, e, ov)
            fully += ov == e - s
    assert fully == 4661


@pytest.mark.real_data
def test_real_stage_deterministic(real_cfg, real_outputs):
    _, _, _, d = real_outputs
    before = {k: io.frame_content_hash(io.read_table(d / f"{k}.parquet")) for k in stage.OUTPUT_SCHEMAS}
    import tempfile
    from convurl_audit.common.config import load_config
    with tempfile.TemporaryDirectory() as tmp:
        # recompute into a scratch output root from the same upstream inputs
        cfg2 = load_config(overrides={"output_root": tmp})
        import shutil
        from convurl_audit.common import paths
        for st in ("annotations", "overlap"):
            shutil.copytree(paths.intermediate_dir(real_cfg, st), paths.intermediate_dir(cfg2, st))
        outs = stage.run(cfg2, None)
        after = {k: io.frame_content_hash(io.read_table(outs[k])) for k in stage.OUTPUT_SCHEMAS}
    assert before == after
