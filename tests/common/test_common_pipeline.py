"""provenance, stage registry/runner, CLI, and the two helper scripts."""
import importlib.util
import json
import subprocess
import sys
import types
from pathlib import Path

import pandas as pd
import pytest

from convurl_audit import cli
from convurl_audit.common import io, paths, provenance, schemas as S, stages
from convurl_audit.common.config import REPO_ROOT

PY = sys.executable


def _load_script(name):
    spec = importlib.util.spec_from_file_location(f"_script_{name}", REPO_ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ------------------------------------------------------------------ provenance


def test_run_manifest(fixture_cfg, tmp_path):
    out_dir = paths.ensure(paths.intermediate_dir(fixture_cfg, "demo"))
    t = io.write_table(S.empty_frame("turns"), out_dir / "turns.parquet", S.TURNS)
    txt = out_dir / "note.txt"
    txt.write_text("hi")
    rttm = paths.split_file(fixture_cfg, "rttm", "train")
    m = provenance.write_run_manifest(fixture_cfg, "demo", inputs=[rttm], outputs=[t, txt],
                                      extra={"started_at": "2026-01-01T00:00:00Z", "k": (1, 2)})
    assert m == out_dir / "run_manifest.json"
    d = json.loads(m.read_text(encoding="utf-8"))
    assert d["stage"] == "demo" and d["schema_version"] == S.SCHEMA_VERSION
    assert d["config_sha256"] == fixture_cfg.config_sha256 and d["run_name"] == "main"
    assert d["data_root"] == fixture_cfg["data_root"]  # recorded separately; not part of config_sha256
    assert set(d["package_versions"]) == {"pandas", "numpy", "pyarrow", "soundfile", "PyYAML"}
    assert {"commit", "dirty"} <= set(d["git"])
    assert d["timing"]["started_at"] == "2026-01-01T00:00:00Z" and d["timing"]["finished_at"]
    assert "started_at" not in d["extra"] and d["extra"]["k"] == [1, 2]
    (inp,) = d["inputs"]
    assert inp["path"] == "tests/fixtures/fixture data/CONVURL/convurl.train.rttm"
    assert inp["sha256"] == io.file_sha256(rttm) and inp["size"] == rttm.stat().st_size
    outs = {Path(o["path"]).name: o for o in d["outputs"]}
    assert outs["turns.parquet"]["rows"] == 0 and len(outs["turns.parquet"]["frame_content_hash"]) == 64
    assert "rows" not in outs["note.txt"]
    # only timing differs between two runs
    first = provenance.strip_timing(d)
    provenance.write_run_manifest(fixture_cfg, "demo", inputs=[rttm], outputs=[t, txt], extra={"k": (1, 2)})
    second = provenance.strip_timing(json.loads(m.read_text(encoding="utf-8")))
    assert first == second


def test_run_manifest_no_input_hash(fixture_cfg):
    rttm = paths.split_file(fixture_cfg, "rttm", "dev")
    m = provenance.write_run_manifest(fixture_cfg, "demo2", [rttm], [], hash_inputs=False)
    assert json.loads(m.read_text(encoding="utf-8"))["inputs"][0]["sha256"] is None


def test_git_state_tolerates_non_repo(tmp_path):
    assert provenance.git_state(tmp_path) == {"commit": None, "dirty": None}


# ------------------------------------------------------------------ stages


def test_stage_order_and_dependencies():
    assert stages.STAGE_NAMES == ("inventory", "audio_qc", "annotations", "overlap", "speakers",
                                  "sampling", "clips", "review_import", "reporting")
    pos = {n: i for i, n in enumerate(stages.STAGE_NAMES)}
    for s in stages.STAGES:
        assert s.module == f"convurl_audit.{s.name}.stage"
        assert all(pos[d] < pos[s.name] for d in s.depends_on)
    assert set(stages.get("reporting").depends_on) == set(stages.STAGE_NAMES[:-1])
    assert set(stages.get("sampling").depends_on) == {"speakers", "overlap", "annotations", "audio_qc"}


def test_resolve():
    assert [s.name for s in stages.resolve(["all"])] == list(stages.STAGE_NAMES)
    assert [s.name for s in stages.resolve(["overlap", "inventory", "overlap"])] == ["inventory", "overlap"]
    with pytest.raises(stages.StageError, match="unknown stage"):
        stages.resolve(["inventroy"])
    with pytest.raises(stages.StageError):
        stages.resolve([])
    with pytest.raises(stages.StageError):
        stages.resolve(["all", "inventory"])


def test_missing_stage_module_clear_error():
    with pytest.raises(stages.StageError, match="not implemented yet"):
        stages.load_stage_module(stages.Stage("ghost", "convurl_audit.ghost_module.stage", ()))


def _fake_stage(monkeypatch, name, fn):
    mod = types.ModuleType(f"convurl_audit.{name}.stage")
    mod.run = fn
    monkeypatch.setitem(sys.modules, mod.__name__, mod)
    return mod


def test_run_stages_writes_manifest_and_log(fixture_cfg, monkeypatch):
    seen = {}

    def run(cfg, recording_ids):
        seen["ids"] = recording_ids
        out = paths.ensure(paths.intermediate_dir(cfg, "inventory")) / "x.parquet"
        io.write_table(S.empty_frame("recordings_base"), out, S.RECORDINGS_BASE)
        return {"recordings_base": out}

    _fake_stage(monkeypatch, "inventory", run)
    res = stages.run_stages(fixture_cfg, ["inventory"], ["synth(1)"])
    assert seen["ids"] == ["synth(1)"]
    assert res["inventory"]["recordings_base"].name == "x.parquet"
    man = json.loads((paths.intermediate_dir(fixture_cfg, "inventory") / "run_manifest.json").read_text())
    assert man["extra"]["recording_ids"] == ["synth(1)"]
    assert man["outputs"][0]["rows"] == 0
    log = (paths.logs_dir(fixture_cfg) / "pipeline.log").read_text(encoding="utf-8")
    assert "stage inventory: done" in log


def test_run_stages_keeps_stage_written_manifest(fixture_cfg, monkeypatch):
    def run(cfg, recording_ids):
        provenance.write_run_manifest(cfg, "inventory", [], [], extra={"mine": True})
        return {}

    _fake_stage(monkeypatch, "inventory", run)
    stages.run_stages(fixture_cfg, ["inventory"], None)
    man = json.loads((paths.intermediate_dir(fixture_cfg, "inventory") / "run_manifest.json").read_text())
    assert man["extra"] == {"mine": True}


def test_run_stages_propagates_failure(fixture_cfg, monkeypatch):
    def boom(cfg, recording_ids):
        raise RuntimeError("kaput")

    _fake_stage(monkeypatch, "inventory", boom)
    with pytest.raises(RuntimeError, match="kaput"):
        stages.run_stages(fixture_cfg, ["inventory"], None)
    assert "FAILED" in (paths.logs_dir(fixture_cfg) / "pipeline.log").read_text(encoding="utf-8")


# ------------------------------------------------------------------ CLI


def test_cli_list_stages(capsys):
    assert cli.main(["list-stages"]) == 0
    lines = capsys.readouterr().out.strip().splitlines()
    assert [ln.split()[0] for ln in lines] == list(stages.STAGE_NAMES)


def test_cli_module_entrypoint():
    r = subprocess.run([PY, "-m", "convurl_audit", "list-stages"], capture_output=True, text=True, cwd=REPO_ROOT)
    assert r.returncode == 0 and "inventory" in r.stdout and "reporting" in r.stdout


def test_cli_parse_args():
    a = cli.build_parser().parse_args(["run", "--stages", "inventory,annotations", "--subset", "slice",
                                       "--run-name", "t1", "--data-root", "x y/z"])
    assert (a.stages, a.subset, a.run_name, a.data_root, a.config) == (
        "inventory,annotations", "slice", "t1", "x y/z", None)
    with pytest.raises(SystemExit):
        cli.build_parser().parse_args(["run"])  # --stages required


def test_cli_split_and_subset(fixture_cfg):
    assert cli.split_csv("politics(1), scholar(2),,") == ["politics(1)", "scholar(2)"]
    assert cli.resolve_subset(fixture_cfg, "all") is None
    assert cli.resolve_subset(fixture_cfg, "slice") == ["synth(1)", "synth(2)", "synth(3)"]
    assert cli.resolve_subset(fixture_cfg, "synth(2),synth(1)") == ["synth(2)", "synth(1)"]


def test_cli_make_config_overrides(monkeypatch):
    monkeypatch.delenv("CONVURL_DATA_ROOT", raising=False)
    a = cli.build_parser().parse_args(["run", "--stages", "all", "--run-name", "t1", "--data-root", "dr"])
    cfg = cli.make_config(a)
    assert cfg["run_name"] == "t1" and cfg["data_root"] == "dr"
    assert paths.output_root(cfg).parts[-2:] == ("_runs", "t1")


def test_cli_run_errors(capsys):
    assert cli.main(["run", "--stages", "bogus"]) == 2
    assert "unknown stage" in capsys.readouterr().err


def test_cli_run_with_fake_stage(fixture_cfg, monkeypatch):
    got = {}
    _fake_stage(monkeypatch, "inventory", lambda cfg, ids: got.setdefault("ids", ids) and {})
    monkeypatch.setattr(cli, "make_config", lambda args: fixture_cfg)
    assert cli.main(["run", "--stages", "inventory", "--subset", "slice"]) == 0
    assert got["ids"] == ["synth(1)", "synth(2)", "synth(3)"]
    _fake_stage(monkeypatch, "inventory", lambda cfg, ids: 1 / 0)
    assert cli.main(["run", "--stages", "inventory"]) == 1


# ------------------------------------------------------------------ scripts


def test_export_labels(fixture_cfg, tmp_path):
    mod = _load_script("export_labels")
    labels = mod.build_labels(fixture_cfg)
    assert labels["schema_version"] == S.SCHEMA_VERSION
    assert labels["reviewers"] == list(S.REVIEWERS)
    assert set(labels["answer_fields"]) == {"QUICK|SINGLE", "OVERLAP|SINGLE", "DEEP|BLIND", "DEEP|FINAL"}
    assert labels["answer_fields"]["DEEP|FINAL"]["annotation_result"] == list(S.ANNOTATION_RESULT)
    assert labels["review_record_fields"] == list(S.REVIEW_RECORD_FIELDS)
    assert labels["display_label"] == "STANDARD_AUDIT_SAMPLE"
    out = tmp_path / "labels.json"
    assert mod.main(["--out", str(out)]) == 0
    first = out.read_bytes()
    mod.main(["--out", str(out)])
    assert out.read_bytes() == first
    committed = REPO_ROOT / "handoff_reviewer" / "review_app" / "labels.json"
    assert committed.read_bytes() == first, "labels.json is stale: run python scripts/export_labels.py"


def test_check_ownership_given_paths():
    mod = _load_script("check_ownership")
    assert mod.owner_of("src/convurl_audit/annotations/parse.py") == "A2"
    assert mod.owner_of("handoff_reviewer/review_app/labels.json") == "P0"
    assert mod.owner_of("handoff_reviewer/review_app/app.py") == "A6"
    assert mod.owner_of("tests\\fixtures\\fixture data\\CONVURL\\wav.zip") == "P0"
    assert mod.owner_of("handoff_reviewer/review_data/review_results.jsonl") == "ORCH"
    assert mod.owner_of("random/file.txt") is None
    assert mod.main(["--agent", "A2", "--paths", "src/convurl_audit/annotations/x.py", "tests/annotations/t.py"]) == 0
    assert mod.main(["--agent", "A2", "--paths", "src/convurl_audit/overlap/x.py"]) == 1
    assert mod.main(["--agent", "a4", "--paths", "src/convurl_audit/overlap/x.py"]) == 0
    assert mod.main(["--agent", "P0", "--paths", "src/convurl_audit/common/__pycache__/x.pyc"]) == 0
    assert mod.main(["--agent", "ALL", "--paths", "CLAUDE.md", "scripts/x.py"]) == 0
    assert mod.main(["--agent", "ALL", "--paths", "nowhere.txt"]) == 1
    assert mod.main(["--agent", "ZZ", "--paths", "x"]) == 2


def test_check_ownership_cli_subprocess():
    r = subprocess.run([PY, "scripts/check_ownership.py", "--agent", "A1", "--paths", "src/convurl_audit/cli.py"],
                       capture_output=True, text=True, cwd=REPO_ROOT)
    assert r.returncode == 1 and "P0" in r.stderr
