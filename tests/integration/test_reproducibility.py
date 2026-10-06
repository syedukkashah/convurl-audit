"""QA checkpoint C4: reproducibility gate (CLAUDE.md §19, plan "Verification 2").

Needs two complete from-scratch runs of the whole pipeline:

    python -m convurl_audit run --stages inventory,audio_qc,annotations,overlap,speakers,sampling,clips,\
review_import,reporting --subset all --run-name repro_a      (and again with --run-name repro_b)

Skips cleanly when either folder is absent. Compares every file: Parquet by frame_content_hash, everything
else byte for byte (PNG falls back to pixel arrays), run manifests after dropping "timing". The only
tolerated differences are the run folder name inside stored paths and the run-name-dependent
config_sha256 (both reported as LOW findings in qa_report_c4.md; the strict variants are xfail).
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
RUNS = REPO / "outputs" / "_runs"
A, B = RUNS / "repro_a", RUNS / "repro_b"
FULL_DRAFT = RUNS / "full_draft"
SKIP_FILES = {"outputs/logs/pipeline.log"}  # timestamps by design

need_ab = pytest.mark.skipif(not (A.is_dir() and B.is_dir()), reason="repro_a / repro_b runs not present")


def _files(root: Path) -> dict[str, Path]:
    return {p.relative_to(root).as_posix(): p for p in root.rglob("*") if p.is_file()}


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _norm(b: bytes, run: str) -> bytes:
    return b.replace(run.encode(), b"<RUN>")


def _manifest(p: Path, run: str, drop_config_hash: bool) -> dict:
    from convurl_audit.common.provenance import strip_timing

    m = strip_timing(json.loads(p.read_bytes()))
    m = json.loads(_norm(json.dumps(m, sort_keys=True).encode(), run))
    if drop_config_hash:
        m.pop("config_sha256", None)
        # clips_manifest.parquet differs only by run-name paths (finding R1), so its hashes do too
        for e in m.get("inputs", []) + m.get("outputs", []):
            if e.get("path", "").endswith("clips_manifest.parquet"):
                for k in ("sha256", "frame_content_hash", "size"):
                    e.pop(k, None)
    return m


def _same_content(rel: str, pa: Path, pb: Path, normalise: bool) -> bool:
    from convurl_audit.common import io

    ba, bb = pa.read_bytes(), pb.read_bytes()
    if ba == bb:
        return True
    if pa.suffix == ".parquet":
        da, db = io.read_table(pa), io.read_table(pb)
        if io.frame_content_hash(da) == io.frame_content_hash(db):
            return True
        if not normalise:
            return False
        for df, run in ((da, A.name), (db, B.name)):
            for c in df.columns:
                if df[c].dtype == object or str(df[c].dtype) == "string":
                    df[c] = df[c].map(lambda v, r=run: v.replace(r, "<RUN>") if isinstance(v, str) else v)
        return io.frame_content_hash(da) == io.frame_content_hash(db)
    if pa.suffix == ".png":
        import matplotlib.image as mpimg
        import numpy as np

        ia, ib = mpimg.imread(pa), mpimg.imread(pb)
        return ia.shape == ib.shape and bool(np.array_equal(ia, ib))
    return normalise and _norm(ba, A.name) == _norm(bb, B.name)


@pytest.fixture(scope="module")
def ab():
    fa, fb = _files(A), _files(B)
    return fa, fb


@need_ab
def test_same_file_set(ab):
    fa, fb = ab
    assert set(fa) == set(fb)
    assert len(fa) >= 470  # 27 parquet + 304 WAV + 108 PNG + csv/json/md


@need_ab
def test_all_outputs_identical_modulo_run_name(ab):
    fa, fb = ab
    bad = []
    for rel in sorted(set(fa) & set(fb)):
        if rel in SKIP_FILES:
            continue
        if rel.endswith("run_manifest.json"):
            if _manifest(fa[rel], A.name, True) != _manifest(fb[rel], B.name, True):
                bad.append(rel)
            continue
        if not _same_content(rel, fa[rel], fb[rel], normalise=True):
            bad.append(rel)
    assert not bad, bad


@need_ab
def test_reviewer_facing_artifacts_byte_identical(ab):
    """Queues, queue_lock, clips, timelines, reports, figures, published tables: no tolerance at all."""
    fa, fb = ab
    rels = [r for r in fa if r.startswith(("handoff_reviewer/", "outputs/reports/", "outputs/figures/"))]
    assert len(rels) >= 409 + 9 + 8
    bad = [r for r in rels if _sha(fa[r]) != _sha(fb[r])]
    assert not bad, bad
    from convurl_audit.common import io

    tables = [r for r in fa if r.startswith("outputs/tables/")]
    assert len(tables) == 10
    bad = [r for r in tables if io.frame_content_hash(io.read_table(fa[r])) != io.frame_content_hash(io.read_table(fb[r]))]
    assert not bad, bad


@need_ab
def test_clips_manifest_strictly_identical(ab):
    fa, fb = ab
    rel = "data/01_intermediate/clips/clips_manifest.parquet"
    assert _same_content(rel, fa[rel], fb[rel], normalise=False)


@need_ab
def test_config_hash_run_invariant(ab):
    fa, fb = ab
    rel = "data/01_intermediate/overlap/run_manifest.json"
    assert json.loads(fa[rel].read_bytes())["config_sha256"] == json.loads(fb[rel].read_bytes())["config_sha256"]


@pytest.mark.skipif(not (A.is_dir() and FULL_DRAFT.is_dir()), reason="repro_a / full_draft not present")
def test_handoff_matches_full_draft():
    ha, hf = _files(A / "handoff_reviewer"), _files(FULL_DRAFT / "handoff_reviewer")
    assert set(ha) == set(hf)
    bad = [r for r in ha if _sha(ha[r]) != _sha(hf[r])]
    assert not bad, bad
    from convurl_audit.common import io

    rel = "data/01_intermediate/sampling/queue_internal.parquet"
    assert io.frame_content_hash(io.read_table(A / rel)) == io.frame_content_hash(io.read_table(FULL_DRAFT / rel))


@pytest.mark.skipif(not A.is_dir(), reason="repro_a not present")
def test_tables_match_main_run():
    """Every table that does not depend on the run name equals the main run's copy."""
    from convurl_audit.common import io

    pairs = [(p, REPO / p.relative_to(A)) for p in (A / "data" / "01_intermediate").rglob("*.parquet")]
    pairs += [(p, REPO / "outputs" / "tables" / p.name) for p in (A / "outputs" / "tables").glob("*.parquet")]
    compared, bad = 0, []
    for pa, pm in pairs:
        if not pm.exists():  # main has no sampling/clips until the queues are promoted after H2
            continue
        compared += 1
        if io.frame_content_hash(io.read_table(pa)) != io.frame_content_hash(io.read_table(pm)):
            bad.append(pm.relative_to(REPO).as_posix())
    assert compared >= 25 and not bad, bad
