"""Run manifests: what produced a stage's outputs, from which inputs, with which code/config.

Only the top-level ``timing`` block is nondeterministic; reproducibility checks drop it and compare
the rest byte-for-byte.
"""
from __future__ import annotations

import datetime as _dt
import importlib.metadata as _md
import platform
import subprocess
from pathlib import Path
from typing import Any, Mapping

from .. import __version__
from . import io, paths
from .config import AuditConfig
from .schemas import SCHEMA_VERSION

KEY_PACKAGES = ("pandas", "numpy", "pyarrow", "soundfile", "PyYAML")
MANIFEST_NAME = "run_manifest.json"


def utc_now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def package_versions() -> dict[str, str | None]:
    out: dict[str, str | None] = {}
    for name in KEY_PACKAGES:
        try:
            out[name] = _md.version(name)
        except _md.PackageNotFoundError:
            out[name] = None
    return out


def git_state(repo_root: Path) -> dict[str, Any]:
    """{'commit': sha|None, 'dirty': bool|None}; tolerant of missing git / not a repo."""
    def _git(*args: str) -> str | None:
        try:
            r = subprocess.run(["git", *args], cwd=repo_root, capture_output=True, text=True, timeout=20)
        except (OSError, subprocess.SubprocessError):
            return None
        return r.stdout if r.returncode == 0 else None

    commit = _git("rev-parse", "HEAD")
    if commit is None:
        return {"commit": None, "dirty": None}
    status = _git("status", "--porcelain", "--untracked-files=no")
    return {"commit": commit.strip(), "dirty": None if status is None else bool(status.strip())}


def _thaw(obj: Any) -> Any:
    if isinstance(obj, Mapping):
        return {str(k): _thaw(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_thaw(v) for v in obj]
    return obj


def _file_entry(cfg: AuditConfig, p: Path, hash_file: bool, table_info: bool) -> dict[str, Any]:
    p = Path(p)
    entry: dict[str, Any] = {"path": paths.rel_to_repo(cfg, p)}
    if not p.exists():
        entry.update(exists=False, size=None, sha256=None)
        return entry
    if p.is_dir():
        entry.update(exists=True, is_dir=True, size=None, sha256=None)
        return entry
    entry["size"] = p.stat().st_size
    entry["sha256"] = io.file_sha256(p) if hash_file else None
    if table_info and p.suffix == ".parquet":
        df = io.read_table(p)
        entry["rows"] = int(len(df))
        entry["frame_content_hash"] = io.frame_content_hash(df)
    return entry


def write_run_manifest(
    cfg: AuditConfig,
    stage: str,
    inputs: list[Path],
    outputs: list[Path],
    extra: dict | None = None,
    hash_inputs: bool = True,
) -> Path:
    """Write ``intermediate_dir(cfg, stage)/run_manifest.json`` and return its path.

    ``extra['started_at']`` (ISO UTC) is moved into ``timing`` if given.
    """
    extra = dict(extra or {})
    started = extra.pop("started_at", None) or utc_now()
    out_dir = paths.ensure(paths.intermediate_dir(cfg, stage))
    manifest = {
        "stage": stage,
        "schema_version": SCHEMA_VERSION,
        "package_version": __version__,
        "python_version": platform.python_version(),
        "package_versions": package_versions(),
        "git": git_state(cfg.repo_root),
        "config_sha256": cfg.config_sha256,
        "data_root": str(cfg.get("data_root")),  # as configured; not part of config_sha256
        "run_name": cfg.get("run_name", "main"),
        "inputs": [_file_entry(cfg, Path(p), hash_inputs, False) for p in sorted(map(Path, inputs), key=str)],
        "outputs": [_file_entry(cfg, Path(p), True, True) for p in sorted(map(Path, outputs), key=str)],
        "extra": _thaw(extra),
        "timing": {"started_at": started, "finished_at": utc_now()},
    }
    return io.write_json(manifest, out_dir / MANIFEST_NAME)


def strip_timing(manifest: dict) -> dict:
    """Manifest without its nondeterministic part (for reproducibility comparisons)."""
    return {k: v for k, v in manifest.items() if k != "timing"}
