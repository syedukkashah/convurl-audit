"""Command line entry point.

    python -m convurl_audit list-stages
    python -m convurl_audit run --stages inventory,annotations|all --subset slice|all|<id,id,...>
                                [--run-name X] [--config path] [--data-root path]
"""
from __future__ import annotations

import argparse
import logging
import sys
from typing import Sequence

from .common import stages
from .common.config import AuditConfig, load_config


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="convurl_audit", description="CONVURL audit pipeline")
    sub = p.add_subparsers(dest="command", required=True)

    sub.add_parser("list-stages", help="print stages in pipeline order with dependencies")

    r = sub.add_parser("run", help="run one or more pipeline stages")
    r.add_argument("--stages", required=True, help="comma-separated stage names, or 'all'")
    r.add_argument("--subset", default="all",
                   help="'slice' (config subsets.slice), 'all', a named config subset, or comma-separated recording IDs")
    r.add_argument("--run-name", default=None, help="non-'main' runs write to outputs/_runs/<name>/")
    r.add_argument("--config", default=None, help="config YAML (default configs/audit.yaml)")
    r.add_argument("--data-root", default=None, help="override data_root")
    r.add_argument("-v", "--verbose", action="store_true")
    return p


def split_csv(text: str) -> list[str]:
    """Split on commas that are not inside parentheses (IDs like politics(17) contain none, but be safe)."""
    out, buf, depth = [], [], 0
    for ch in text:
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth = max(0, depth - 1)
        if ch == "," and depth == 0:
            out.append("".join(buf).strip())
            buf = []
        else:
            buf.append(ch)
    out.append("".join(buf).strip())
    return [x for x in out if x]


def resolve_subset(cfg: AuditConfig, subset: str) -> list[str] | None:
    subset = (subset or "all").strip()
    if subset == "all":
        return None
    named = cfg.get("subsets") or {}
    if subset in named:
        return list(named[subset])
    ids = split_csv(subset)
    if not ids:
        raise ValueError(f"empty --subset {subset!r}")
    return ids


def make_config(args: argparse.Namespace) -> AuditConfig:
    overrides = {}
    if args.run_name:
        overrides["run_name"] = args.run_name
    if args.data_root:
        overrides["data_root"] = args.data_root
    return load_config(path=args.config, overrides=overrides or None)


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "list-stages":
        for s in stages.STAGES:
            deps = ", ".join(s.depends_on) or "-"
            print(f"{s.name:<14} <- {deps:<40} {s.module}")
        return 0

    try:
        cfg = make_config(args)
        names = split_csv(args.stages)
        stages.resolve(names)  # fail fast on unknown names
        ids = resolve_subset(cfg, args.subset)
        stages.run_stages(cfg, names, ids)
    except stages.StageError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    except Exception as e:  # noqa: BLE001 - CLI boundary
        logging.getLogger(stages.LOGGER_NAME).debug("failure", exc_info=True)
        print(f"error: {type(e).__name__}: {e}", file=sys.stderr)
        if args.verbose:
            raise
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
