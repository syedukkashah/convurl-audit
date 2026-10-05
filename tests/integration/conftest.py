"""Integration fixtures: expose the QA oracle (tests/oracle) to integration tests."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ORACLE_DIR = Path(__file__).resolve().parents[1] / "oracle"
if str(ORACLE_DIR) not in sys.path:
    sys.path.insert(0, str(ORACLE_DIR))

import bitmap_oracle as O  # noqa: E402

REPO = Path(__file__).resolve().parents[2]


def pytest_configure(config):
    config.addinivalue_line("markers", "real_data: needs the original CONVURL release on disk")


@pytest.fixture(scope="session")
def repo_root():
    return REPO


@pytest.fixture(scope="session")
def real_root():
    root = O.locate_data_root()
    if root is None or not (root / "convurl.train.rttm").exists():
        pytest.skip("CONVURL release not on disk")
    return root
