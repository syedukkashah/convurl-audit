"""Golden real-data checks, fixture checks and stage reproducibility for the overlap engine."""
from __future__ import annotations

import json
import wave
from pathlib import Path

import pandas as pd
import pytest

from convurl_audit.common import paths
from convurl_audit.common import schemas as S
from convurl_audit.common.config import load_config
from convurl_audit.common.timecodes import parse_cs
from convurl_audit.overlap.engine import N_BINS, compute_overlap

REPO = Path(__file__).resolve().parents[2]


def _real_cfg():
    cfg = load_config()
    if not paths.split_file(cfg, "rttm", "train").exists():
        pytest.skip("original CONVURL release not on disk")
    return cfg


# TEMPORARY: used only while A2's segments.parquet does not exist yet. Whitespace-token RTTM / UEM
# parsing with exact parse_cs. Replace by A2 output as soon as it is present (see _real_inputs).
def _temp_parse(cfg):
    seg_rows, uem = [], {}
    for split in cfg["splits"]:
        for line in paths.split_file(cfg, "rttm", split).read_text(encoding="utf-8").splitlines():
            t = line.split()
            if len(t) < 8 or t[0] != "SPEAKER":
                continue
            s = parse_cs(t[3])
            seg_rows.append((t[1], t[7], s, s + parse_cs(t[4])))
        toks = paths.split_file(cfg, "uem", split).read_text(encoding="utf-8").split()
        for i in range(0, len(toks) - 3, 4):
            uem[toks[i]] = (parse_cs(toks[i + 2]), parse_cs(toks[i + 3]))
    seg = pd.DataFrame(seg_rows, columns=["recording_id", "speaker_local_id", "start_cs", "end_cs"])
    seg["structurally_valid"] = True
    dur = {}
    for rid in set(seg.recording_id) | set(uem):
        with wave.open(str(paths.audio_path(cfg, rid)), "rb") as w:
            dur[rid] = w.getnframes() * 100 / w.getframerate()
    return seg, dur, uem


def _real_inputs(cfg):
    from convurl_audit.common import io
    from convurl_audit.overlap.stage import _durations_cs, input_paths

    inp = input_paths(cfg)
    if not inp["segments"].exists():
        return _temp_parse(cfg) + ("TEMP_RTTM_PARSE",)
    seg = io.read_table(inp["segments"])
    u = io.read_table(inp["uem"]) if inp["uem"].exists() else pd.DataFrame(columns=["recording_id"])
    uem = {r: (int(s), int(e)) for r, s, e in zip(u.recording_id, u.get("uem_start_cs", []), u.get("uem_end_cs", []))}
    ids = sorted(set(seg.recording_id) | set(uem))
    return seg, _durations_cs(cfg, ids, inp["recordings_base"]), uem, "A2_SEGMENTS"


@pytest.fixture(scope="module")
def real():
    cfg = _real_cfg()
    seg, dur, uem, source = _real_inputs(cfg)
    return compute_overlap(seg, dur, uem), dur, source


@pytest.mark.real_data
def test_real_full_golden(real):
    out, dur, source = real
    s = out["overlap_recording_summary"]
    f = s[s.scope == "FULL"].set_index("recording_id")
    assert len(f) == 38
    assert int(f.speech_union_cs.sum()) == 8_460_457
    assert int(f.overlap_cs.sum()) == 635_835
    assert round(f.overlap_cs.sum() / f.speech_union_cs.sum() * 100, 2) == 7.52
    assert round(f.overlap_3spk_sec.sum(), 2) == 422.00
    assert round(f.overlap_2spk_sec.sum(), 2) == 5936.35
    assert f.overlap_4plus_sec.sum() == 0
    p = out["pairwise_overlap"]
    assert int(p[p.scope == "FULL"].overlap_cs.sum()) == 720_235
    assert f.overlap_ratio_speech.idxmin() == "scholar(11)"
    assert round(f.overlap_ratio_speech.min() * 100, 2) == 0.42
    assert f.overlap_ratio_speech.idxmax() == "scholar(1)"
    assert round(f.overlap_ratio_speech.max() * 100, 2) == 19.17
    ev = out["overlap_events"]
    assert (ev.active_speaker_count >= 2).all()
    for rid, row in f.iterrows():
        assert row.speech_union_cs <= dur[rid] + 1e-9, rid  # union <= audio duration
    # per-bin counts sum to event count
    assert sum(int(f[f"events_bin_{i}"].sum()) for i in range(N_BINS)) == int(f.num_overlap_events.sum())


@pytest.mark.real_data
def test_real_uem_scope_consistent(real):
    out, _, _ = real
    s = out["overlap_recording_summary"]
    full = s[s.scope == "FULL"].set_index("recording_id")
    u = s[s.scope == "UEM"].set_index("recording_id")
    assert len(u) == 38
    assert (u.speech_union_cs <= full.loc[u.index, "speech_union_cs"]).all()
    assert (u.overlap_cs <= full.loc[u.index, "overlap_cs"]).all()
    assert (u.speech_union_cs <= u.recording_duration_sec * 100 + 1e-9).all()


# --------------------------------------------------------------------------------------------
# synthetic fixtures (P0) — values come from tests/fixtures/expected/*.json when present
# --------------------------------------------------------------------------------------------


def _fixture_inputs():
    exp_dir = REPO / "tests" / "fixtures" / "expected"
    if not exp_dir.is_dir() or not any(exp_dir.glob("*.json")):
        pytest.skip("tests/fixtures/expected not present yet")
    return exp_dir


def test_fixture_overlap_expected(request):
    exp_dir = _fixture_inputs()
    try:
        cfg = request.getfixturevalue("fixture_cfg")
    except pytest.FixtureLookupError:
        pytest.skip("fixture_cfg not available")
    from convurl_audit.overlap import stage
    if not stage.input_paths(cfg)["segments"].exists():
        try:
            from convurl_audit.annotations import stage as ann_stage  # A2
            ann_stage.run(cfg, None)
        except Exception as exc:  # noqa: BLE001
            pytest.skip(f"annotations stage unavailable for fixtures: {exc}")
    outs = stage.run(cfg, None)
    from convurl_audit.common import io
    summ = io.read_table(outs["overlap_recording_summary"])
    pw = io.read_table(outs["pairwise_overlap"])
    ev = io.read_table(outs["overlap_events"])
    f = summ[summ.scope == "FULL"].set_index("recording_id")
    u = summ[summ.scope == "UEM"].set_index("recording_id")
    # golden values from the task spec; cross-checked against the expected JSON when it names them
    assert f.loc["synth(1)", "speech_union_sec"] == pytest.approx(8.10)
    assert f.loc["synth(1)", "overlap_sec"] == pytest.approx(1.50)
    assert f.loc["synth(1)", "overlap_2spk_sec"] == pytest.approx(1.00)
    assert f.loc["synth(1)", "overlap_3spk_sec"] == pytest.approx(0.50)
    e1 = ev[(ev.recording_id == "synth(1)") & (ev.scope == "FULL")].sort_values("start_cs")
    assert sorted(zip(e1.duration_cs, e1.duration_bin)) == [(50, "0.50-1.00"), (100, "1.00-2.00")]
    p1 = pw[(pw.recording_id == "synth(1)") & (pw.scope == "FULL")]
    got = {(a.split("_")[-1], b.split("_")[-1]): c for a, b, c in zip(p1.speaker_a, p1.speaker_b, p1.overlap_cs)}
    assert got == {("1", "2"): 150, ("1", "3"): 50, ("2", "3"): 50}
    assert f.loc["synth(2)", "speech_union_sec"] == pytest.approx(5.90)
    assert u.loc["synth(2)", "speech_union_sec"] == pytest.approx(5.40)
    assert f.loc["synth(2)", "overlap_sec"] == pytest.approx(1.00)
    e2 = ev[(ev.recording_id == "synth(2)") & (ev.scope == "FULL")]
    assert list(e2.duration_cs) == [50, 50]
    p2 = pw[(pw.recording_id == "synth(2)") & (pw.scope == "FULL")]
    assert list(p2.overlap_cs) == [100]
    if "synth(3)" in f.index:
        assert f.loc["synth(3)", "speech_union_cs"] == 0 and f.loc["synth(3)", "num_overlap_events"] == 0
    for path in exp_dir.glob("*.json"):
        data = json.loads(path.read_text(encoding="utf-8"))
        ov = data.get("overlap") if isinstance(data, dict) else None
        if isinstance(ov, dict) and "recording_id" in data:
            rid = data["recording_id"]
            for key, col in (("speech_union_sec", "speech_union_sec"), ("overlap_sec", "overlap_sec")):
                if key in ov:
                    assert f.loc[rid, col] == pytest.approx(ov[key]), (path.name, key)


# --------------------------------------------------------------------------------------------
# stage reproducibility on real data (needs A2 output)
# --------------------------------------------------------------------------------------------


@pytest.mark.real_data
def test_stage_twice_identical(tmp_path):
    cfg = _real_cfg()
    from convurl_audit.common import io
    from convurl_audit.overlap import stage
    if not stage.input_paths(cfg)["segments"].exists():
        pytest.skip("A2 segments.parquet not present yet")
    hashes = []
    for _ in range(2):
        outs = stage.run(cfg, None)
        hashes.append({k: io.frame_content_hash(io.read_table(p, stage.OUTPUT_SCHEMAS[k])) for k, p in outs.items()})
    assert hashes[0] == hashes[1]
    summ = io.read_table(outs["overlap_recording_summary"], S.OVERLAP_RECORDING_SUMMARY)
    assert set(summ.scope) == {"FULL", "UEM"}
