from __future__ import annotations

import copy
import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, Mapping

import yaml

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CONFIG = REPO_ROOT / "configs" / "audit.yaml"
LOCAL_OVERRIDE = REPO_ROOT / "configs" / "local.yaml"
DATA_ROOT_ENV = "CONVURL_DATA_ROOT"
DATA_ROOT_TOKEN = "<data_root>"


def _deep_merge(base: dict, override: Mapping) -> dict:
    out = copy.deepcopy(base)
    for k, v in override.items():
        if isinstance(v, Mapping) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def _freeze(obj: Any) -> Any:
    if isinstance(obj, dict):
        return MappingProxyType({k: _freeze(v) for k, v in obj.items()})
    if isinstance(obj, list):
        return tuple(_freeze(v) for v in obj)
    return obj


@dataclass(frozen=True)
class AuditConfig:
    raw: Mapping[str, Any]
    repo_root: Path
    config_sha256: str

    def __getitem__(self, key: str) -> Any:
        return self.raw[key]

    def get(self, key: str, default: Any = None) -> Any:
        return self.raw.get(key, default)


def load_config(
    path: Path | str | None = None,
    overrides: Mapping[str, Any] | None = None,
    repo_root: Path | str | None = None,
    use_local: bool = True,
) -> AuditConfig:
    """Load audit.yaml, then configs/local.yaml, then CONVURL_DATA_ROOT, then explicit overrides."""
    cfg_path = Path(path) if path else DEFAULT_CONFIG
    data = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
    if use_local and path is None and LOCAL_OVERRIDE.exists():
        data = _deep_merge(data, yaml.safe_load(LOCAL_OVERRIDE.read_text(encoding="utf-8")) or {})
    if os.environ.get(DATA_ROOT_ENV):
        data["data_root"] = os.environ[DATA_ROOT_ENV]
    if overrides:
        data = _deep_merge(data, overrides)
    # where the data lives is machine-specific: hash with data_root normalised (it is recorded
    # separately in each run manifest) so the same config hashes the same on every machine
    # likewise run_name / output_root only choose where outputs go, not what is computed (QA C4 R2)
    canonical = json.dumps({**data, "data_root": DATA_ROOT_TOKEN, "run_name": "<run>", "output_root": "<output_root>"},
                           sort_keys=True, default=str).encode("utf-8")
    return AuditConfig(
        raw=_freeze(data),
        repo_root=Path(repo_root) if repo_root else REPO_ROOT,
        config_sha256=hashlib.sha256(canonical).hexdigest(),
    )
