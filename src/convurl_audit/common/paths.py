from __future__ import annotations

from pathlib import Path

from .config import AuditConfig


def _abs(cfg: AuditConfig, p: str | Path) -> Path:
    p = Path(p)
    return p if p.is_absolute() else (cfg.repo_root / p)


def data_root(cfg: AuditConfig) -> Path:
    return _abs(cfg, cfg["data_root"])


def audio_dir(cfg: AuditConfig) -> Path:
    return data_root(cfg) / cfg["audio_subdir"]


def audio_path(cfg: AuditConfig, recording_id: str) -> Path:
    return audio_dir(cfg) / f"{recording_id}.wav"


def wav_zip(cfg: AuditConfig) -> Path:
    return data_root(cfg) / cfg["wav_zip"]


def split_file(cfg: AuditConfig, kind: str, split: str) -> Path:
    """kind is one of lst, rttm, uem."""
    return data_root(cfg) / cfg["file_pattern"][kind].format(split=split)


def metadata_dirs(cfg: AuditConfig) -> list[Path]:
    return [(data_root(cfg) / d).resolve() for d in cfg.get("metadata_dirs", ())]


def rel_to_repo(cfg: AuditConfig, p: Path) -> str:
    """Repo-relative POSIX path for storing in tables (never absolute)."""
    try:
        return Path(p).resolve().relative_to(cfg.repo_root.resolve()).as_posix()
    except ValueError:
        return Path(p).as_posix()


def output_root(cfg: AuditConfig) -> Path:
    root = _abs(cfg, cfg.get("output_root", "."))
    run = cfg.get("run_name", "main")
    return root if run == "main" else root / "outputs" / "_runs" / run


def intermediate_dir(cfg: AuditConfig, stage: str) -> Path:
    return output_root(cfg) / "data" / "01_intermediate" / stage


def derived_dir(cfg: AuditConfig) -> Path:
    return output_root(cfg) / "data" / "02_derived"


def tables_dir(cfg: AuditConfig) -> Path:
    return output_root(cfg) / "outputs" / "tables"


def figures_dir(cfg: AuditConfig) -> Path:
    return output_root(cfg) / "outputs" / "figures"


def reports_dir(cfg: AuditConfig) -> Path:
    return output_root(cfg) / "outputs" / "reports"


def logs_dir(cfg: AuditConfig) -> Path:
    return output_root(cfg) / "outputs" / "logs"


def handoff_dir(cfg: AuditConfig) -> Path:
    return output_root(cfg) / "handoff_reviewer"


def ensure(p: Path) -> Path:
    p.mkdir(parents=True, exist_ok=True)
    return p
