from pathlib import Path

import pytest
import yaml

from convurl_audit.common import config as C
from convurl_audit.common import paths

FIXTURE_CONFIG = Path(__file__).resolve().parents[1] / "fixtures" / "fixture_config.yaml"


@pytest.fixture
def no_env(monkeypatch):
    monkeypatch.delenv(C.DATA_ROOT_ENV, raising=False)


def test_default_config_loads(no_env):
    cfg = C.load_config(use_local=False)
    assert cfg["data_root"] == "Conversations in the wild/CONVURL/CONVURL"
    assert cfg["run_name"] == "main"
    assert len(cfg.config_sha256) == 64
    assert cfg.repo_root == C.REPO_ROOT


def test_config_is_frozen(no_env):
    cfg = C.load_config(use_local=False)
    with pytest.raises(TypeError):
        cfg.raw["data_root"] = "x"  # MappingProxyType
    with pytest.raises(TypeError):
        cfg["annotations"]["long_gap_sec"] = 1.0
    assert isinstance(cfg["subsets"]["slice"], tuple)
    with pytest.raises(Exception):
        cfg.config_sha256 = "x"  # frozen dataclass


def test_explicit_overrides_deep_merge(no_env):
    base = C.load_config(use_local=False)
    cfg = C.load_config(use_local=False, overrides={"annotations": {"long_gap_sec": 5.0}, "run_name": "t"})
    assert cfg["annotations"]["long_gap_sec"] == 5.0
    assert cfg["annotations"]["short_segment_sec"] == base["annotations"]["short_segment_sec"]
    assert cfg.config_sha256 != base.config_sha256
    assert C.load_config(use_local=False).config_sha256 == base.config_sha256


def test_env_var_overrides_data_root(monkeypatch):
    monkeypatch.setenv(C.DATA_ROOT_ENV, "/elsewhere/CONVURL")
    assert C.load_config(use_local=False)["data_root"] == "/elsewhere/CONVURL"
    # explicit override beats the env var
    cfg = C.load_config(use_local=False, overrides={"data_root": "explicit"})
    assert cfg["data_root"] == "explicit"


def test_local_override_file(monkeypatch, tmp_path, no_env):
    base = tmp_path / "audit.yaml"
    base.write_text(C.DEFAULT_CONFIG.read_text(encoding="utf-8"), encoding="utf-8")
    local = tmp_path / "local.yaml"
    local.write_text(yaml.safe_dump({"data_root": "local/root", "audio_qc": {"clip_abs": 1}}), encoding="utf-8")
    monkeypatch.setattr(C, "DEFAULT_CONFIG", base)
    monkeypatch.setattr(C, "LOCAL_OVERRIDE", local)
    cfg = C.load_config()
    assert cfg["data_root"] == "local/root"
    assert cfg["audio_qc"]["clip_abs"] == 1
    assert cfg["audio_qc"]["low_rms_dbfs"] == -40.0
    assert C.load_config(use_local=False)["data_root"] != "local/root"
    # an explicit path never picks up local.yaml
    assert C.load_config(path=base)["data_root"] != "local/root"


def test_fixture_config_thresholds(no_env):
    cfg = C.load_config(path=FIXTURE_CONFIG)
    a = cfg["annotations"]
    assert (a["long_gap_sec"], a["unannotated_tail_sec"], a["uem_tol_sec"], a["out_of_bounds_tol_sec"],
            a["short_segment_sec"]) == (0.8, 0.55, 1.0, 0.5, 0.25)
    assert list(cfg["subsets"]["slice"]) == ["synth(1)", "synth(2)", "synth(3)"]
    assert cfg["overlap"]["bin_edges_sec"][-1] == float("inf")
    default = C.load_config(use_local=False)
    assert set(cfg.raw) == set(default.raw)


def test_paths_with_spaces_and_parentheses(fixture_cfg):
    root = paths.data_root(fixture_cfg)
    assert " " in str(root) and root.is_dir()
    wav = paths.audio_path(fixture_cfg, "synth(1)")
    assert wav.name == "synth(1).wav" and wav.exists()
    assert paths.split_file(fixture_cfg, "rttm", "train").exists()
    assert paths.wav_zip(fixture_cfg).exists()
    assert paths.rel_to_repo(fixture_cfg, wav) == "tests/fixtures/fixture data/CONVURL/wav/wav/synth(1).wav"
    assert paths.metadata_dirs(fixture_cfg) == []


def test_output_routing(tmp_path, no_env):
    main = C.load_config(use_local=False, overrides={"output_root": str(tmp_path)})
    assert paths.output_root(main) == tmp_path
    assert paths.intermediate_dir(main, "overlap") == tmp_path / "data" / "01_intermediate" / "overlap"
    assert paths.tables_dir(main) == tmp_path / "outputs" / "tables"
    assert paths.logs_dir(main) == tmp_path / "outputs" / "logs"
    assert paths.handoff_dir(main) == tmp_path / "handoff_reviewer"
    run = C.load_config(use_local=False, overrides={"output_root": str(tmp_path), "run_name": "trial"})
    assert paths.output_root(run) == tmp_path / "outputs" / "_runs" / "trial"
    d = paths.ensure(paths.intermediate_dir(run, "x"))
    assert d.is_dir()


def test_rel_to_repo_outside_repo(fixture_cfg, tmp_path):
    # fixture_cfg routes output_root to tmp_path -> stored with the <output_root> prefix, never absolute
    p = tmp_path / "a b" / "c.txt"
    assert paths.rel_to_repo(fixture_cfg, p) == "<output_root>/a b/c.txt"
    assert paths.resolve_stored(fixture_cfg, "<output_root>/a b/c.txt") == tmp_path / "a b" / "c.txt"


def test_data_root_outside_repo_is_portable(tmp_path, no_env):
    """L1: a data_root override outside the repo stores <data_root>/... and leaves config_sha256 unchanged."""
    a = C.load_config(use_local=False, overrides={"data_root": str(tmp_path / "m1" / "CONVURL")})
    b = C.load_config(use_local=False, overrides={"data_root": str(tmp_path / "m2 (copy)" / "CONVURL")})
    base = C.load_config(use_local=False)
    assert a.config_sha256 == b.config_sha256 == base.config_sha256
    # where outputs go does not change the hash (QA C4 R2), real settings do
    assert C.load_config(use_local=False, overrides={"run_name": "x"}).config_sha256 == base.config_sha256
    assert C.load_config(use_local=False, overrides={"sampling": {"seed": 1}}).config_sha256 != base.config_sha256
    wav = paths.audio_path(b, "politics(1)")
    stored = paths.rel_to_repo(b, wav)
    assert stored == "<data_root>/wav/wav/politics(1).wav"
    assert paths.resolve_stored(b, stored) == wav
    # the default (in-repo) data_root still stores repo-relative paths, unchanged
    assert paths.rel_to_repo(base, paths.audio_path(base, "politics(1)")) == \
        "Conversations in the wild/CONVURL/CONVURL/wav/wav/politics(1).wav"
    assert paths.resolve_stored(base, "configs/audit.yaml") == C.REPO_ROOT / "configs" / "audit.yaml"


def test_env_var_data_root_does_not_change_hash(monkeypatch, no_env):
    base = C.load_config(use_local=False)
    monkeypatch.setenv(C.DATA_ROOT_ENV, "/elsewhere/CONVURL")
    assert C.load_config(use_local=False).config_sha256 == base.config_sha256
