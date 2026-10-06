from __future__ import annotations

import json

import pandas as pd
import pytest

from a1_synth import make_corpus
from convurl_audit.common import io, paths, schemas
from convurl_audit.common.config import DEFAULT_CONFIG, load_config
from convurl_audit.inventory import discovery, stage
from convurl_audit.inventory.audio_files import HashCache, hash_file, read_header


def test_token_lines_mixed_endings(tmp_path):
    p = tmp_path / "a b (c).lst"
    p.write_bytes(b"politics(1)\r\npolitics(2)\nscholar(3)\r\n\r\nscholar(4)")
    assert discovery.parse_lst_ids(p) == ["politics(1)", "politics(2)", "scholar(3)", "scholar(4)"]


def test_rttm_ids_dedup(tmp_path):
    p = tmp_path / "x.rttm"
    p.write_bytes(b"SPEAKER a(1) 1 0.00 1.00 <NA> <NA> s1 <NA> <NA>\r\n"
                  b"SPEAKER a(1) 1 1.00 1.00 <NA> <NA> s2 <NA> <NA>\r\n"
                  b"SPEAKER b(2) 1 0.00 1.00 <NA> <NA> s1 <NA> <NA>")
    assert discovery.parse_rttm_ids(p) == ["a(1)", "b(2)"]


def test_header_and_hash(tmp_path):
    cfg, root = make_corpus(tmp_path)
    wav = root / "wav" / "wav" / "politics(1).wav"
    h = read_header(wav)
    assert h["num_frames"] == 32000 and h["sample_rate"] == 8000 and h["channels"] == 1
    assert h["sample_width_bytes"] == 2 and h["codec"] == "pcm_s16le" and h["header_frames_match"]
    assert h["duration_sec"] == 4.0
    sha, crc = hash_file(wav)
    assert sha == io.file_sha256(wav)


def test_hash_cache_identical(tmp_path):
    cfg, root = make_corpus(tmp_path)
    wav = root / "wav" / "wav" / "politics(1).wav"
    c = HashCache(tmp_path / "cache.json")
    a = c.get(wav, "rel")
    c.save()
    c2 = HashCache(tmp_path / "cache.json")
    assert c2.get(wav, "rel") == a and c2.hits == 1 and c2.misses == 0


def test_build_full(tmp_path):
    cfg, root = make_corpus(tmp_path)
    rec, fl, rep, notes = stage.build(cfg)
    schemas.validate(rec, schemas.RECORDINGS_BASE)
    schemas.validate(fl, schemas.AUDIO_QC_FLAGS)
    assert rec["recording_id"].tolist() == ["politics(1)", "politics(3)", "scholar(2)"]
    r = rec.set_index("recording_id")
    assert r.loc["politics(1)", "split"] == "train" and r.loc["scholar(2)", "split"] == "dev"
    assert r.loc["politics(3)", "split"] == "test"
    assert r.loc["politics(1)", "safe_id"] == "politics-1"
    assert r.loc["politics(3)", "rttm_path"] is pd.NA or pd.isna(r.loc["politics(3)", "rttm_path"])
    assert r.loc["politics(1)", "rttm_path"].endswith("convurl.train.rttm")
    assert rec["transcript_path"].isna().all()
    assert rec["zip_crc32_match"].all() and rec["header_frames_match"].all()
    assert (rec["audio_qc_status"] == "NOT_RUN").all()
    assert r.loc["politics(1)", "duration_sec"] == 4.0
    types = fl["flag_type"].tolist()
    assert types.count("EMPTY_METADATA_DIR") == 1
    mism = fl[fl["flag_type"] == "ID_SET_MISMATCH"]
    assert mism["recording_id"].tolist() == ["politics(3)"]
    assert json.loads(mism["details"].iloc[0])["missing_from"] == ["uem", "rttm"]
    assert "MULTI_SPLIT_RECORDING" not in types and "ZIP_CRC_MISMATCH" not in types
    assert any("CONVURL.zip" in n for n in notes)
    assert len(rep) == 3 and "duration_hms" in rep.columns


def test_zip_crc_mismatch(tmp_path):
    cfg, _ = make_corpus(tmp_path, corrupt_zip_for="scholar(2)")
    rec, fl, _, _ = stage.build(cfg)
    r = rec.set_index("recording_id")
    assert bool(r.loc["scholar(2)", "zip_crc32_match"]) is False
    assert bool(r.loc["politics(1)", "zip_crc32_match"]) is True
    z = fl[fl["flag_type"] == "ZIP_CRC_MISMATCH"]
    assert z["recording_id"].tolist() == ["scholar(2)"] and z["severity"].iloc[0] == "HIGH"


def test_missing_audio_and_multisplit(tmp_path):
    cfg, root = make_corpus(tmp_path)
    (root / "convurl.dev.lst").write_bytes(b"scholar(2)\r\npolitics(1)\npolitics(9)")
    rec, fl, _, _ = stage.build(cfg)
    by = fl.groupby("flag_type")["recording_id"].apply(list).to_dict()
    assert by["MULTI_SPLIT_RECORDING"] == ["politics(1)"]
    assert by["MISSING_AUDIO"] == ["politics(9)"]
    assert "politics(9)" in by["ID_SET_MISMATCH"]
    assert rec.set_index("recording_id").loc["politics(1)", "split"] == "train"


def test_non_empty_metadata_dir_not_flagged(tmp_path):
    cfg, _ = make_corpus(tmp_path, empty_meta=False)
    _, fl, _, _ = stage.build(cfg)
    assert "EMPTY_METADATA_DIR" not in set(fl["flag_type"])


def test_subset(tmp_path):
    cfg, _ = make_corpus(tmp_path)
    rec, fl, _, _ = stage.build(cfg, ["scholar(2)"])
    assert rec["recording_id"].tolist() == ["scholar(2)"]
    assert set(fl["recording_id"].dropna()) <= {"scholar(2)"}


def test_flag_ids_deterministic(tmp_path):
    cfg, _ = make_corpus(tmp_path)
    a = stage.build(cfg)[1]
    b = stage.build(cfg)[1]
    assert a["flag_id"].tolist() == b["flag_id"].tolist()
    assert a["flag_id"].is_unique and a["flag_id"].str.startswith("inv_").all()


def test_run_writes_outputs_and_is_reproducible(tmp_path):
    cfg, _ = make_corpus(tmp_path)
    out1 = stage.run(cfg, None)
    h1 = {k: io.frame_content_hash(io.read_table(p)) for k, p in out1.items() if p.suffix == ".parquet"}
    out2 = stage.run(cfg, None)
    h2 = {k: io.frame_content_hash(io.read_table(p)) for k, p in out2.items() if p.suffix == ".parquet"}
    assert h1 == h2
    io.read_table(out1["recordings_base"], schemas.RECORDINGS_BASE)
    io.read_table(out1["inventory_flags"], schemas.AUDIO_QC_FLAGS)
    d = paths.intermediate_dir(cfg, "inventory")
    assert (d / "run_manifest.json").is_file() and (d / "sha256_cache.json").is_file()
    assert out1["inventory_report"].read_text(encoding="utf-8").startswith("recording_id,")


def test_sanitize_collision_fails_loudly(tmp_path):
    """L2: politics(1) and politics-1 share a safe_id -> the inventory stage must fail (H1)."""
    cfg, root = make_corpus(tmp_path)
    (root / "convurl.test.lst").write_bytes(b"politics(3)\npolitics-1")
    with pytest.raises(ValueError, match="sanitize_id collision"):
        stage.build(cfg)


def test_data_root_outside_repo_stores_portable_paths(tmp_path):
    """L1: with the repo elsewhere, table paths are <data_root>/..., never absolute."""
    _, root = make_corpus(tmp_path)
    repo = tmp_path / "repo"
    repo.mkdir()
    cfg = load_config(DEFAULT_CONFIG, overrides={"data_root": str(root), "output_root": str(tmp_path / "out"),
                                                  "run_name": "main", "audio_qc": {"chunk_frames": 1000}},
                      repo_root=repo, use_local=False)
    rec, _, _, _ = stage.build(cfg)
    r = rec.set_index("recording_id")
    assert r.loc["politics(1)", "audio_path"] == "<data_root>/wav/wav/politics(1).wav"
    assert r.loc["politics(1)", "rttm_path"] == "<data_root>/convurl.train.rttm"
    assert r.loc["scholar(2)", "uem_path"] == "<data_root>/convurl.dev.uem"
    stored = rec[["audio_path", "rttm_path", "uem_path"]].stack().tolist()
    assert stored and all(s.startswith("<data_root>/") for s in stored)
    assert not any(tmp_path.as_posix() in s for s in stored)
    assert paths.resolve_stored(cfg, r.loc["politics(1)", "audio_path"]) == root / "wav" / "wav" / "politics(1).wav"
