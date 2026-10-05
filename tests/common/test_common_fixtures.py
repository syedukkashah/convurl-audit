"""The committed fixture corpus is what make_fixtures.py generates, and matches its documented quirks."""
import importlib.util
import wave
import zipfile

import pytest

from convurl_audit.common import io, paths, schemas as S
from convurl_audit.common.config import REPO_ROOT

FIX = REPO_ROOT / "tests" / "fixtures"


def _gen():
    spec = importlib.util.spec_from_file_location("_make_fixtures", FIX / "make_fixtures.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_generator_is_deterministic_and_matches_committed(tmp_path, monkeypatch):
    gen = _gen()
    hashes = []
    for i in range(2):
        out = tmp_path / f"run{i}"
        monkeypatch.setattr(gen, "DATA", out / "fixture data" / "CONVURL")
        monkeypatch.setattr(gen, "SAMPLE_TABLES", out / "sample_tables")
        files = gen.make_corpus() + gen.make_sample_tables()
        hashes.append({p.relative_to(out).as_posix(): io.file_sha256(p) for p in files})
    assert hashes[0] == hashes[1]
    committed = {rel: io.file_sha256(FIX / rel) for rel in hashes[0]}
    assert committed == hashes[0], "committed fixtures are stale: run python tests/fixtures/make_fixtures.py"


def test_line_ending_quirks(fixture_cfg):
    for split in S.SPLITS:
        for kind in ("lst", "rttm", "uem"):
            raw = paths.split_file(fixture_cfg, kind, split).read_bytes()
            assert not raw.endswith(b"\n")
    assert paths.split_file(fixture_cfg, "lst", "train").read_bytes() == b"\n\r\nsynth(1)"
    assert b"\r\n" in paths.split_file(fixture_cfg, "rttm", "dev").read_bytes()
    assert paths.split_file(fixture_cfg, "rttm", "test").stat().st_size == 0
    assert paths.split_file(fixture_cfg, "uem", "test").stat().st_size == 0


def test_rttm_rows(fixture_cfg, expected):
    for split, rec in (("train", "synth-1"), ("dev", "synth-2")):
        lines = paths.split_file(fixture_cfg, "rttm", split).read_text().splitlines()
        assert len(lines) == expected[rec]["segments"]["total"]
        assert all(len(ln.split()) == 10 and ln.startswith("SPEAKER ") for ln in lines)


def test_audio_properties(fixture_cfg):
    with zipfile.ZipFile(paths.wav_zip(fixture_cfg)) as z:
        names = z.namelist()
        assert names == ["wav/synth(1).wav", "wav/synth(2).wav", "wav/synth(3).wav"]
        for rid in ("synth(1)", "synth(2)", "synth(3)"):
            p = paths.audio_path(fixture_cfg, rid)
            with wave.open(str(p), "rb") as w:
                assert (w.getframerate(), w.getnchannels(), w.getsampwidth(), w.getnframes()) == (8000, 1, 2, 80000)
            info = z.getinfo(f"wav/{rid}.wav")
            assert info.date_time == (2020, 1, 1, 0, 0, 0) and info.compress_type == zipfile.ZIP_DEFLATED
            assert z.read(info) == p.read_bytes()


def test_expected_files_consistent(expected):
    assert set(expected) == {"synth-1", "synth-2", "synth-3", "corpus"}
    recs = [expected[k] for k in ("synth-1", "synth-2", "synth-3")]
    c = expected["corpus"]
    assert sum(r["segments"]["total"] for r in recs) == c["segments_total"] == 22
    assert sum(r["segments"]["valid"] for r in recs) == c["segments_valid"] == 17
    assert sum(r["annotation_flags"]["total"] for r in recs) == c["annotation_flags_total"]
    totals = {}
    for r in recs:
        for k, v in r["annotation_flags"]["counts"].items():
            totals[k] = totals.get(k, 0) + v
        assert set(r["annotation_flags"]["counts"]) <= set(S.FLAG_TYPES)
    assert totals == c["annotation_flag_counts"]
    assert sum(r["scopes"]["FULL"]["speech_union_cs"] for r in recs) == c["FULL"]["speech_union_cs"]
    assert sum(r["scopes"]["FULL"]["overlap_cs"] for r in recs) == c["FULL"]["overlap_cs"]
    assert sum(len(r["speaker_occurrences"]) for r in recs) == c["speaker_occurrence_rows"]
    assert sum(len(r["turns_merge_gap_0"]) for r in recs) == c["turns_merge_gap_0"]
    for r in recs:
        for spk, v in r["speaker_occurrences"].items():
            assert v["clean_speech_cs"] + v["overlap_speech_cs"] == v["total_speech_cs"]
        for item in r["annotation_flags"]["items"]:
            assert item["severity"] == S.DEFAULT_SEVERITY[item["flag_type"]]


@pytest.mark.real_data
def test_real_release_visible(real_cfg):
    ids = {}
    for split in S.SPLITS:
        p = paths.split_file(real_cfg, "lst", split)
        assert p.exists()
        ids[split] = p.read_text(encoding="utf-8").split()
    assert {k: len(v) for k, v in ids.items()} == {"train": 31, "dev": 3, "test": 4}
    all_ids = [i for v in ids.values() for i in v]
    assert len(set(all_ids)) == 38
    assert ids["dev"] == ["politics(17)", "politics(18)", "scholar(16)"]
    assert ids["test"] == ["politics(19)", "politics(20)", "scholar(17)", "scholar(18)"]
    assert all(paths.audio_path(real_cfg, i).exists() for i in all_ids)
    for kind in ("rttm", "uem"):
        for split in S.SPLITS:
            assert paths.split_file(real_cfg, kind, split).exists()
