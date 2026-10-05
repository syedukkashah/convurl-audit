"""Shared pytest fixtures.

* ``fixture_cfg`` -- config for the synthetic corpus in tests/fixtures, all outputs under tmp_path.
* ``real_cfg``    -- default config for the original CONVURL release (skips if it is not on disk).
* ``expected``    -- hand-computed expectations: {"synth-1": {...}, "synth-2": {...}, "synth-3": {...}, "corpus": {...}}.
* marker ``real_data`` -- tests needing the original release; auto-skipped when it is absent.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from convurl_audit.common import paths
from convurl_audit.common.config import DATA_ROOT_ENV, load_config

TESTS_DIR = Path(__file__).resolve().parent
FIXTURES_DIR = TESTS_DIR / "fixtures"
FIXTURE_CONFIG = FIXTURES_DIR / "fixture_config.yaml"
EXPECTED_DIR = FIXTURES_DIR / "expected"
SAMPLE_TABLES_DIR = FIXTURES_DIR / "sample_tables"


def _real_data_present() -> bool:
    try:
        cfg = load_config()
    except Exception:  # noqa: BLE001
        return False
    root = paths.data_root(cfg)
    return root.is_dir() and paths.split_file(cfg, "rttm", "train").exists()


REAL_DATA_PRESENT = _real_data_present()


def pytest_configure(config):
    config.addinivalue_line("markers", "real_data: needs the original CONVURL release on disk (skipped if absent)")


def pytest_collection_modifyitems(config, items):
    if REAL_DATA_PRESENT:
        return
    skip = pytest.mark.skip(reason="original CONVURL release not found under data_root")
    for item in items:
        if "real_data" in item.keywords:
            item.add_marker(skip)


@pytest.fixture
def fixture_cfg(tmp_path, monkeypatch):
    """Fixture-corpus config; outputs (data/, outputs/, handoff_reviewer/) are redirected to tmp_path."""
    monkeypatch.delenv(DATA_ROOT_ENV, raising=False)
    return load_config(path=FIXTURE_CONFIG, overrides={"output_root": str(tmp_path), "run_name": "main"})


@pytest.fixture
def real_cfg():
    if not REAL_DATA_PRESENT:
        pytest.skip("original CONVURL release not found under data_root")
    return load_config()


@pytest.fixture(scope="session")
def expected() -> dict:
    return {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in sorted(EXPECTED_DIR.glob("*.json"))}


@pytest.fixture(scope="session")
def sample_tables_dir() -> Path:
    return SAMPLE_TABLES_DIR
