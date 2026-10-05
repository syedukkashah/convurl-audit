"""Check that changed paths belong to the agent that changed them.

    python scripts/check_ownership.py --agent A2 [--paths p1 p2 ...]
    python scripts/check_ownership.py --agent ALL          # path -> owner report

Without --paths the changed files come from ``git status --porcelain --untracked-files=all``.
Exit 1 if any path is not owned by the agent (or, for ALL, if any path is unowned).
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

# Glob-style prefixes: entries ending in "/" own the whole directory, others match exactly.
OWNERSHIP: dict[str, tuple[str, ...]] = {
    "P0": (
        "src/convurl_audit/common/", "src/convurl_audit/cli.py", "src/convurl_audit/__main__.py",
        "src/convurl_audit/__init__.py", "scripts/", "tests/common/", "tests/fixtures/",
        "tests/conftest.py", "configs/", "handoff_reviewer/review_app/labels.json",
        "pyproject.toml", ".gitignore", ".gitattributes",
    ),
    "A1": ("src/convurl_audit/inventory/", "src/convurl_audit/audio_qc/", "tests/inventory/", "tests/audio_qc/"),
    "A2": ("src/convurl_audit/annotations/", "tests/annotations/"),
    "A3": ("src/convurl_audit/speakers/", "tests/speakers/"),
    "A4": ("src/convurl_audit/overlap/", "tests/overlap/"),
    "A5": (
        "src/convurl_audit/sampling/", "src/convurl_audit/clips/", "tests/sampling/", "tests/clips/",
        "handoff_reviewer/queues/", "handoff_reviewer/clips/",
    ),
    "A6": ("handoff_reviewer/review_app/", "handoff_reviewer/README_FOR_REVIEWER.md", "tests/review_app/"),
    "A7": (
        "src/convurl_audit/review_import/", "src/convurl_audit/reporting/", "tests/reporting/",
        "outputs/tables/", "outputs/figures/", "outputs/reports/",
    ),
    "QA": ("tests/integration/", "tests/oracle/", "outputs/logs/qa/"),
    "ORCH": ("CLAUDE.md", "README.md", "handoff_reviewer/review_data/"),
}
# Explicit carve-outs from a broader owner's prefix: path -> (owner it is excluded from).
EXCLUDE = {"handoff_reviewer/review_app/labels.json": "A6"}

# Generated noise that never needs an owner.
IGNORED_PARTS = ("__pycache__/", ".pytest_cache/", ".egg-info/")


def normalise(p: str) -> str:
    p = p.strip().strip('"').replace("\\", "/")
    while p.startswith("./"):
        p = p[2:]
    return p


def _matches(path: str, pattern: str) -> int:
    """Length of the match (0 = no match); longer = more specific."""
    if pattern.endswith("/"):
        return len(pattern) if path.startswith(pattern) else 0
    return len(pattern) if path == pattern else 0


def owner_of(path: str) -> str | None:
    """Most specific owner for ``path`` (None if unowned)."""
    path = normalise(path)
    best, best_len = None, 0
    for agent, patterns in OWNERSHIP.items():
        if EXCLUDE.get(path) == agent:
            continue
        for pat in patterns:
            n = _matches(path, pat)
            if n > best_len:
                best, best_len = agent, n
    return best


def is_ignored(path: str) -> bool:
    path = normalise(path)
    return any(part in path for part in IGNORED_PARTS) or path.endswith(".pyc")


def git_changed_paths(repo_root: Path = REPO_ROOT) -> list[str]:
    r = subprocess.run(
        ["git", "-c", "core.quotepath=off", "status", "--porcelain", "--untracked-files=all"],
        cwd=repo_root, capture_output=True, text=True, encoding="utf-8", check=True,
    )
    out = []
    for line in r.stdout.splitlines():
        if len(line) < 4:
            continue
        rest = line[3:]
        if " -> " in rest:  # rename: check the new path
            rest = rest.split(" -> ", 1)[1]
        out.append(normalise(rest))
    return out


def check(agent: str, paths: list[str]) -> tuple[list[str], list[tuple[str, str | None]]]:
    """Return (owned, violations[(path, actual_owner)])."""
    owned, bad = [], []
    for p in sorted({normalise(x) for x in paths if x.strip()}):
        if is_ignored(p):
            continue
        o = owner_of(p)
        (owned if o == agent else bad).append(p if o == agent else (p, o))
    return owned, bad


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Verify file ownership per agent")
    ap.add_argument("--agent", required=True, help=f"one of {', '.join(OWNERSHIP)} or ALL")
    ap.add_argument("--paths", nargs="*", default=None, help="paths to check (default: git status)")
    args = ap.parse_args(argv)

    agent = args.agent.upper() if args.agent.upper() in {*OWNERSHIP, "ALL"} else args.agent
    if agent not in OWNERSHIP and agent != "ALL":
        print(f"unknown agent {args.agent!r}", file=sys.stderr)
        return 2
    paths = args.paths if args.paths is not None else git_changed_paths()

    if agent == "ALL":
        unowned = 0
        for p in sorted({normalise(x) for x in paths}):
            if is_ignored(p):
                continue
            o = owner_of(p)
            if o is None:
                unowned += 1
            print(f"{(o or 'UNOWNED'):<6} {p}")
        if unowned:
            print(f"\n{unowned} unowned path(s)", file=sys.stderr)
            return 1
        return 0

    owned, bad = check(agent, paths)
    if bad:
        print(f"{len(bad)} path(s) not owned by {agent}:", file=sys.stderr)
        for p, o in bad:
            print(f"  {p}  (owner: {o or 'UNOWNED'})", file=sys.stderr)
        return 1
    print(f"OK: {len(owned)} path(s) owned by {agent}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
