"""Pipeline stage registry and runner.

Stage modules are imported lazily by dotted path, so a stage that has not been written yet only
fails when it is actually requested. Each module exposes::

    run(cfg: AuditConfig, recording_ids: list[str] | None) -> dict[str, Path]
"""
from __future__ import annotations

import importlib
import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from . import paths, provenance
from .config import AuditConfig

LOGGER_NAME = "convurl_audit"


@dataclass(frozen=True)
class Stage:
    name: str
    module: str
    depends_on: tuple[str, ...]


STAGES: tuple[Stage, ...] = (
    Stage("inventory", "convurl_audit.inventory.stage", ()),
    Stage("audio_qc", "convurl_audit.audio_qc.stage", ("inventory",)),
    Stage("annotations", "convurl_audit.annotations.stage", ("inventory",)),
    Stage("overlap", "convurl_audit.overlap.stage", ("annotations",)),
    Stage("speakers", "convurl_audit.speakers.stage", ("overlap",)),
    Stage("sampling", "convurl_audit.sampling.stage", ("speakers", "overlap", "annotations", "audio_qc")),
    Stage("clips", "convurl_audit.clips.stage", ("sampling",)),
    Stage("review_import", "convurl_audit.review_import.stage", ("sampling",)),
    Stage(
        "reporting",
        "convurl_audit.reporting.stage",
        ("inventory", "audio_qc", "annotations", "overlap", "speakers", "sampling", "clips", "review_import"),
    ),
)
STAGE_NAMES: tuple[str, ...] = tuple(s.name for s in STAGES)
_BY_NAME = {s.name: s for s in STAGES}


class StageError(RuntimeError):
    pass


def get(name: str) -> Stage:
    try:
        return _BY_NAME[name]
    except KeyError:
        raise StageError(f"unknown stage {name!r}; known: {', '.join(STAGE_NAMES)}") from None


def resolve(names: Iterable[str]) -> list[Stage]:
    """['all'] -> every stage; otherwise the named stages (deduplicated) in pipeline order.

    Dependencies are NOT added implicitly: upstream outputs must already exist on disk.
    """
    names = [n.strip() for n in names if n and n.strip()]
    if not names:
        raise StageError("no stages given")
    if "all" in names:
        if len(names) > 1:
            raise StageError("'all' cannot be combined with other stage names")
        return list(STAGES)
    wanted = {get(n).name for n in names}
    return [s for s in STAGES if s.name in wanted]


def setup_logging(cfg: AuditConfig, level: int = logging.INFO) -> logging.Logger:
    log = logging.getLogger(LOGGER_NAME)
    log.setLevel(level)
    log_file = paths.ensure(paths.logs_dir(cfg)) / "pipeline.log"
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
    have_console = any(getattr(h, "_convurl_console", False) for h in log.handlers)
    if not have_console:
        ch = logging.StreamHandler()
        ch.setFormatter(fmt)
        ch._convurl_console = True  # type: ignore[attr-defined]
        log.addHandler(ch)
    target = str(log_file.resolve())
    for h in list(log.handlers):
        if isinstance(h, logging.FileHandler) and h.baseFilename != target:
            log.removeHandler(h)
            h.close()
    if not any(isinstance(h, logging.FileHandler) for h in log.handlers):
        fh = logging.FileHandler(log_file, encoding="utf-8")
        fh.setFormatter(fmt)
        log.addHandler(fh)
    log.propagate = False
    return log


def load_stage_module(stage: Stage):
    try:
        mod = importlib.import_module(stage.module)
    except ModuleNotFoundError as e:
        if e.name and stage.module.startswith(e.name):
            raise StageError(
                f"stage {stage.name!r} is not implemented yet (module {stage.module} not found)"
            ) from e
        raise
    if not callable(getattr(mod, "run", None)):
        raise StageError(f"stage module {stage.module} has no run(cfg, recording_ids) function")
    return mod


def _stat_sig(p: Path) -> tuple[int, int] | None:
    try:
        st = p.stat()
    except OSError:
        return None
    return (st.st_mtime_ns, st.st_size)


def run_stages(
    cfg: AuditConfig, names: Iterable[str], recording_ids: list[str] | None = None
) -> dict[str, dict[str, Path]]:
    """Run the resolved stages in order; returns {stage: outputs}. Raises on the first failure."""
    log = setup_logging(cfg)
    plan = resolve(names)
    ids = None if recording_ids is None else list(recording_ids)
    log.info("run_name=%s stages=%s recordings=%s config_sha256=%s",
             cfg.get("run_name", "main"), [s.name for s in plan],
             "all" if ids is None else ids, cfg.config_sha256[:12])
    results: dict[str, dict[str, Path]] = {}
    for stage in plan:
        mod = load_stage_module(stage)
        started = provenance.utc_now()
        manifest = paths.intermediate_dir(cfg, stage.name) / provenance.MANIFEST_NAME
        before = _stat_sig(manifest)
        t0 = time.perf_counter()
        log.info("stage %s: start", stage.name)
        try:
            outputs = mod.run(cfg, ids) or {}
        except Exception:
            log.exception("stage %s: FAILED after %.2fs", stage.name, time.perf_counter() - t0)
            raise
        elapsed = time.perf_counter() - t0
        outputs = {k: Path(v) for k, v in outputs.items()}
        after = _stat_sig(manifest)
        if after is None or after == before:  # stage did not write its own manifest
            provenance.write_run_manifest(
                cfg, stage.name, inputs=[], outputs=list(outputs.values()),
                extra={"started_at": started, "recording_ids": ids, "written_by": "stages.run_stages",
                       "output_keys": sorted(outputs)},
            )
        log.info("stage %s: done in %.2fs (%d outputs)", stage.name, elapsed, len(outputs))
        results[stage.name] = outputs
    return results
