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


DATA_ROOT_PREFIX = "<data_root>"
OUTPUT_ROOT_PREFIX = "<output_root>"


def rel_to_repo(cfg: AuditConfig, p: Path) -> str:
    """Portable POSIX path for storing in tables and manifests (never an absolute machine path).

    Convention, first match wins:
      * under the repo        -> repo-relative, e.g. ``Conversations in the wild/.../x.wav``
      * under data_root       -> ``<data_root>/wav/wav/x.wav``   (data_root overridden outside the repo)
      * under output_root     -> ``<output_root>/handoff_reviewer/...`` (output_root outside the repo)
    Anything else (never produced by a stage) falls back to the plain POSIX path.
    ``resolve_stored`` is the inverse.
    """
    rp = Path(p).resolve()
    for base, prefix in ((cfg.repo_root, None), (data_root(cfg), DATA_ROOT_PREFIX),
                         (_abs(cfg, cfg.get("output_root", ".")), OUTPUT_ROOT_PREFIX)):
        try:
            rel = rp.relative_to(Path(base).resolve()).as_posix()
        except ValueError:
            continue
        return rel if prefix is None else (prefix if rel == "." else f"{prefix}/{rel}")
    return Path(p).as_posix()


def resolve_stored(cfg: AuditConfig, s: str) -> Path:
    """Absolute path for a string written by ``rel_to_repo``."""
    for prefix, base in ((DATA_ROOT_PREFIX, data_root), (OUTPUT_ROOT_PREFIX,
                                                          lambda c: _abs(c, c.get("output_root", ".")))):
        if s == prefix or s.startswith(prefix + "/"):
            return base(cfg) / s[len(prefix) + 1:]
    return _abs(cfg, s)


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
