"""QA oracle test fixtures. Makes ``bitmap_oracle`` / ``fuzz`` importable and caches the real-data run."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import bitmap_oracle as O  # noqa: E402


def pytest_configure(config):
    config.addinivalue_line("markers", "real_data: needs the original CONVURL release on disk")


@pytest.fixture(scope="session")
def data_root():
    root = O.locate_data_root()
    if root is None or not (root / "convurl.train.rttm").exists():
        pytest.skip("CONVURL release not on disk")
    return root


@pytest.fixture(scope="session")
def oracle_real(data_root):
    result, rows = O.run_corpus(data_root)
    O.write_outputs(result, rows)
    return result
