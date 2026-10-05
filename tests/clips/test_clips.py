"""A5 clips: handoff contract, no leakage, frame-exact clips, idempotency, app compatibility."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import soundfile as sf

from convurl_audit.common import io, paths, stages
from convurl_audit.common import schemas as S
from convurl_audit.common.config import load_config

REPO = Path(__file__).resolve().parents[2]
FIXTURE_CONFIG = REPO / "tests" / "fixtures" / "fixture_config.yaml"
ALL = ["inventory", "audio_qc", "annotations", "overlap", "speakers", "sampling", "clips"]


# 10 s fixture recordings: small quotas / short targets so every queue gets items
SMALL = {"sampling": {"deep_audit": {"random_speech_control": 2, "random_nonspeech_control": 1, "max_target_sec": 1.0,
                                     "context_sec": 0.5},
                      "overlap_validation": {"max_target_sec": 0.5, "context_sec": 0.5, "per_cell_2spk": 1,
                                             "per_cell_3spk": 1}}}


def _cfg(root: Path, real: bool = False):
    ov = {"output_root": str(root), "run_name": "main"}
    return load_config(overrides=ov) if real else load_config(path=FIXTURE_CONFIG, overrides={**ov, **SMALL})


def _run(root: Path, real: bool = False, ids=None):
    cfg = _cfg(root, real)
    stages.run_stages(cfg, ALL, ids)
    return cfg


def _tree_hashes(root: Path) -> dict[str, str]:
    return {p.relative_to(root).as_posix(): io.file_sha256(p) for p in sorted(root.rglob("*")) if p.is_file()}


def check_handoff(cfg) -> None:
    handoff = paths.handoff_dir(cfg)
    internal = io.read_table(paths.intermediate_dir(cfg, "sampling") / "queue_internal.parquet", S.QUEUE_INTERNAL)
    manifest = io.read_table(paths.intermediate_dir(cfg, "clips") / "clips_manifest.parquet", S.CLIPS_MANIFEST)
    hidden = (set(internal["stratum"]) | set(internal["selection_reason"])) - {""}
    csvs = {}
    for q in S.QUEUES:
        p = handoff / "queues" / f"{q}_queue.csv"
        text = p.read_text(encoding="utf-8")
        df = pd.read_csv(p, dtype=str, keep_default_na=False)
        assert list(df.columns) == S.HANDOFF_QUEUE.names
        for h in hidden:
            assert h not in text, (q, h)
        csvs[q] = df
    # no leakage via file names, no internal tables inside the handoff
    for f in handoff.rglob("*"):
        assert f.suffix != ".parquet"
        for h in hidden:
            assert h not in f.name
    # queue lock
    lock = json.loads((handoff / "queues" / "queue_lock.json").read_text(encoding="utf-8"))
    assert lock == {f"{q}_queue.csv": io.file_sha256(handoff / "queues" / f"{q}_queue.csv") for q in S.QUEUES}
    # per-queue rows
    for q in S.QUEUES[:3]:
        df, sub = csvs[q], internal[internal["queue"] == q]
        assert set(df["review_id"]) == set(sub["review_id"])
        assert (df["task_type"] == S.QUEUE_TASK[q]).all()
        assert list(df["order_index"].astype(int)) == list(range(len(df)))
        assert (df["display_label"] == cfg["review"]["display_label"]).all()
        if q == "deep_audit":
            assert all((handoff / t).is_file() and t.endswith(".png") for t in df["timeline_file"])
        else:
            assert (df["timeline_file"] == "").all()
        for r in df.itertuples():
            assert (handoff / r.clip_file).is_file()
            assert r.clip_file.startswith(f"clips/{S.CLIP_SUBDIR[q]}/{r.review_id}__")
            assert abs(float(r.target_start_in_clip_sec) - (float(r.target_start_sec) - float(r.clip_start_sec))) < 1e-9
    # double review reuses the original rows
    dr = csvs["double_review"]
    flagged = internal[internal["in_double_review"]]
    assert set(dr["review_id"]) == set(flagged["review_id"])
    assert (dr["queue"] == "double_review").all()
    orig = pd.concat([csvs["deep_audit"], csvs["overlap_validation"]]).set_index("review_id")
    for r in dr.itertuples():
        o = orig.loc[r.review_id]
        assert (r.task_type, r.clip_file, r.timeline_file) == (o["task_type"], o["clip_file"], o["timeline_file"])
    assert list(dr["order_index"].astype(int)) == list(range(len(dr)))
    # clips are frame-exact slices of the source
    assert len(manifest) == len(internal)
    for m in manifest.itertuples():
        clip = cfg.repo_root / m.clip_path if not Path(m.clip_path).is_absolute() else Path(m.clip_path)
        if not clip.exists():
            clip = Path(m.clip_path)
        data, sr = sf.read(str(clip), dtype="int16")
        info = sf.info(str(clip))
        assert sr == m.sample_rate and info.subtype == "PCM_16" and info.channels == 1
        assert len(data) == m.num_frames
        assert abs(len(data) / sr - (m.clip_end_sec - m.clip_start_sec)) < 1e-9
        src, _ = sf.read(str(paths.audio_path(cfg, m.recording_id)), dtype="int16",
                         start=m.start_frame, frames=m.num_frames)
        assert np.array_equal(data, src)
        assert io.file_sha256(clip) == m.clip_sha256


@pytest.fixture(scope="module")
def fixture_run(tmp_path_factory):
    return _run(tmp_path_factory.mktemp("a5clips"))


def test_fixture_handoff_contract(fixture_run):
    check_handoff(fixture_run)


def test_fixture_queue_internal_not_in_handoff(fixture_run):
    handoff = paths.handoff_dir(fixture_run)
    assert not list(handoff.rglob("queue_internal*")) and not list(handoff.rglob("sampling_report*"))


def test_fixture_rerun_identical_and_stale_removed(fixture_run):
    cfg = fixture_run
    handoff = paths.handoff_dir(cfg)
    before = _tree_hashes(handoff)
    stale = handoff / "clips" / "deep" / "D9999__old.wav"
    stale.write_bytes(b"x")
    stages.run_stages(cfg, ["clips"], None)
    assert not stale.exists()
    assert _tree_hashes(handoff) == before
    man = json.loads((paths.intermediate_dir(cfg, "clips") / "run_manifest.json").read_text(encoding="utf-8"))
    assert man["extra"]["clips_skipped_by_manifest"] == man["extra"]["num_items"]


def test_fixture_independent_runs_identical(fixture_run, tmp_path):
    cfg2 = _run(tmp_path)
    assert _tree_hashes(paths.handoff_dir(fixture_run)) == _tree_hashes(paths.handoff_dir(cfg2))
    a = io.read_table(paths.intermediate_dir(fixture_run, "clips") / "clips_manifest.parquet")
    b = io.read_table(paths.intermediate_dir(cfg2, "clips") / "clips_manifest.parquet")
    assert list(a["clip_sha256"]) == list(b["clip_sha256"])


def test_fixture_review_app_loads_queues(fixture_run):
    app_dir = REPO / "handoff_reviewer" / "review_app"
    sys.path.insert(0, str(app_dir))
    try:
        import review_core as rc
    finally:
        sys.path.remove(str(app_dir))
    handoff = paths.handoff_dir(fixture_run)
    labels = rc.load_labels(app_dir / "labels.json")
    for q in S.QUEUES:
        items = rc.load_queue(handoff, q, labels)
        assert items and all((handoff / it.clip_file).is_file() for it in items)
        assert not rc.queue_lock_mismatch(handoff, q)
    assert rc.available_queues(handoff, labels, "perceptual_reviewer") == list(S.QUEUES[:3])
    assert rc.available_queues(handoff, labels, "audit_engineer") == ["double_review"]


@pytest.mark.real_data
def test_real_slice_clips(tmp_path):
    cfg_ids = list(load_config()["subsets"]["slice"])
    cfg = _run(tmp_path / "a", real=True, ids=cfg_ids)
    check_handoff(cfg)
    # overlap items: target lies inside the source overlap event; clips line up with RTTM
    internal = io.read_table(paths.intermediate_dir(cfg, "sampling") / "queue_internal.parquet", S.QUEUE_INTERNAL)
    ev = io.read_table(paths.intermediate_dir(cfg, "overlap") / "overlap_events.parquet").set_index("event_id")
    for r in internal[internal["selection_reason"].str.startswith("overlap_event")].itertuples():
        e = ev.loc[r.source_ref]
        assert e["start_cs"] <= r.target_start_cs < r.target_end_cs <= e["end_cs"]
    # second independent run: identical handoff bytes
    cfg2 = _run(tmp_path / "b", real=True, ids=cfg_ids)
    assert _tree_hashes(paths.handoff_dir(cfg)) == _tree_hashes(paths.handoff_dir(cfg2))
