import json
import os

import numpy as np
import pandas as pd
import pytest

from convurl_audit.common import io, schemas as S


def _events():
    def row(eid, rec, a, b, spk):
        return {"event_id": eid, "recording_id": rec, "scope": "FULL", "start_cs": a, "start_sec": a / 100,
                "end_cs": b, "end_sec": b / 100, "duration_cs": b - a, "duration_sec": (b - a) / 100,
                "active_speaker_count": len(spk), "min_active_speaker_count": 2, "num_atoms": 1,
                "speaker_ids": spk, "duration_bin": "0.50-1.00"}
    return pd.DataFrame([
        row("b__FULL__ov00001", "b(1)", 10, 70, ["speaker_1", "speaker_2"]),
        row("a__FULL__ov00002", "a(1)", 500, 560, ["speaker_1", "speaker_2", "speaker_10"]),
        row("a__FULL__ov00001", "a(1)", 100, 160, ["speaker_2", "speaker_3"]),
    ]).assign(zz_extra=[3, 2, 1], aa_extra=["x", "y", "z"])


def test_canonical_sort():
    out = io.canonical_sort(_events(), S.OVERLAP_EVENTS)
    assert list(out["event_id"]) == ["a__FULL__ov00001", "a__FULL__ov00002", "b__FULL__ov00001"]
    assert list(out.columns) == S.OVERLAP_EVENTS.names + ["aa_extra", "zz_extra"]
    assert list(out.index) == [0, 1, 2]


def test_write_read_roundtrip(tmp_path):
    df = _events()
    p = io.write_table(df, tmp_path / "sub dir" / "ev.parquet", S.OVERLAP_EVENTS)
    back = io.read_table(p, S.OVERLAP_EVENTS)
    exp = io.canonical_sort(df, S.OVERLAP_EVENTS)
    assert list(back.columns) == list(exp.columns)
    assert back["speaker_ids"].tolist() == exp["speaker_ids"].tolist()
    assert back["start_cs"].dtype == np.int64
    assert io.frame_content_hash(back) == io.frame_content_hash(exp)


def test_byte_identical_rewrites(tmp_path):
    df = _events()
    a = io.write_table(df, tmp_path / "a.parquet", S.OVERLAP_EVENTS)
    b = io.write_table(df.sample(frac=1, random_state=1), tmp_path / "b.parquet", S.OVERLAP_EVENTS)
    h1 = io.file_sha256(a)
    assert h1 == io.file_sha256(b)
    io.write_table(df, a, S.OVERLAP_EVENTS)  # overwrite in place
    assert io.file_sha256(a) == h1


def test_no_stray_tmp_files(tmp_path):
    io.write_table(_events(), tmp_path / "t.parquet", S.OVERLAP_EVENTS)
    io.write_csv(pd.DataFrame({"a": [1]}), tmp_path / "t.csv")
    io.write_json({"a": 1}, tmp_path / "t.json")
    io.write_lines(["x"], tmp_path / "t.txt")
    assert sorted(os.listdir(tmp_path)) == ["t.csv", "t.json", "t.parquet", "t.txt"]


def test_failed_write_leaves_target_untouched(tmp_path):
    p = io.write_table(_events(), tmp_path / "t.parquet", S.OVERLAP_EVENTS)
    before = io.file_sha256(p)
    bad = _events().assign(duration_bin="nope")
    with pytest.raises(S.SchemaError):
        io.write_table(bad, p, S.OVERLAP_EVENTS)
    assert io.file_sha256(p) == before
    assert os.listdir(tmp_path) == ["t.parquet"]


def test_strict_rejects_extras(tmp_path):
    with pytest.raises(S.SchemaError):
        io.write_table(_events(), tmp_path / "x.parquet", S.OVERLAP_EVENTS, strict=True)


def test_nullable_columns_roundtrip(tmp_path, sample_tables_dir):
    df = io.read_table(sample_tables_dir / "recordings.parquet", S.RECORDINGS)
    assert str(df["speaker_count"].dtype) == "Int64"
    assert df["transcript_path"].isna().all()
    p = io.write_table(df, tmp_path / "r.parquet", S.RECORDINGS)
    assert io.file_sha256(p) == io.file_sha256(sample_tables_dir / "recordings.parquet")


def test_empty_table_roundtrip(tmp_path):
    p = io.write_table(S.empty_frame("speaker_occurrences"), tmp_path / "e.parquet", S.SPEAKER_OCCURRENCES)
    back = io.read_table(p, S.SPEAKER_OCCURRENCES)
    assert len(back) == 0 and list(back.columns) == S.SPEAKER_OCCURRENCES.names


def test_frame_content_hash_normalisation():
    a = pd.DataFrame({"x": [1.0, np.nan], "l": [np.array(["a", "b"]), ["c"]]})
    b = pd.DataFrame({"x": [1.0, None], "l": [["a", "b"], ("c",)]})
    assert io.frame_content_hash(a) == io.frame_content_hash(b)
    assert io.frame_content_hash(a) != io.frame_content_hash(a.rename(columns={"x": "y"}))
    assert io.frame_content_hash(a) != io.frame_content_hash(a.iloc[::-1])


def test_file_sha256(tmp_path):
    p = tmp_path / "f.bin"
    p.write_bytes(b"abc")
    assert io.file_sha256(p) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"


def test_write_csv_lf_utf8(tmp_path):
    p = io.write_csv(pd.DataFrame({"id": ["politics(1)", "اردو"], "v": [1, 2]}), tmp_path / "q.csv")
    raw = p.read_bytes()
    assert b"\r\n" not in raw and raw.endswith(b"\n")
    assert raw.decode("utf-8").splitlines() == ["id,v", "politics(1),1", "اردو,2"]


def test_write_json_deterministic(tmp_path):
    p = io.write_json({"b": 1, "a": "اردو"}, tmp_path / "x.json")
    assert p.read_text(encoding="utf-8") == '{\n  "a": "اردو",\n  "b": 1\n}\n'


def test_write_lines(tmp_path):
    p = io.write_lines(["a", "b"], tmp_path / "l.txt")
    assert p.read_bytes() == b"a\nb\n"


def test_jsonl_append_and_read(tmp_path):
    p = tmp_path / "r" / "log.jsonl"
    assert io.read_jsonl(p) == ([], [])
    io.append_jsonl(p, {"b": 2, "a": 1})
    io.append_jsonl(p, {"a": "اردو"})
    assert p.read_bytes().count(b"\n") == 2
    assert p.read_text(encoding="utf-8").splitlines()[0] == '{"a": 1, "b": 2}'
    recs, bad = io.read_jsonl(p)
    assert recs == [{"a": 1, "b": 2}, {"a": "اردو"}] and bad == []
    with pytest.raises(TypeError):
        io.append_jsonl(p, ["not", "a", "dict"])


def test_jsonl_torn_last_line_and_recovery(tmp_path):
    p = tmp_path / "log.jsonl"
    io.append_jsonl(p, {"n": 1})
    with open(p, "ab") as fh:
        fh.write(b'{"n": 2, "trunc')  # writer died mid-record
    recs, bad = io.read_jsonl(p)
    assert recs == [{"n": 1}]
    assert bad == [(2, '{"n": 2, "trunc')]
    io.append_jsonl(p, {"n": 3})  # next append starts on a fresh line
    recs, bad = io.read_jsonl(p)
    assert recs == [{"n": 1}, {"n": 3}]
    assert [ln for ln, _ in bad] == [2]
    assert p.read_bytes().startswith(b'{"n": 1}\n{"n": 2, "trunc\n')  # prior bytes untouched


def test_jsonl_non_dict_lines(tmp_path):
    p = tmp_path / "log.jsonl"
    p.write_bytes(b'{"ok": 1}\r\n[1, 2]\n\n"str"\n{"ok": 2}')
    recs, bad = io.read_jsonl(p)
    assert recs == [{"ok": 1}, {"ok": 2}]
    assert bad == [(2, "[1, 2]"), (4, '"str"')]
    assert json.loads(bad[0][1]) == [1, 2]


# ------------------------------------------------------------------ L6: Windows replace retry


def test_atomic_replace_retries_then_succeeds(tmp_path, monkeypatch):
    real, calls = os.replace, []

    def flaky(src, dst):
        calls.append(dst)
        if len(calls) < 3:
            raise PermissionError(13, "in use")
        return real(src, dst)

    monkeypatch.setattr(io.os, "replace", flaky)
    monkeypatch.setattr(io.time, "sleep", lambda s: None)
    p = io.write_lines(["a"], tmp_path / "q.csv")
    assert p.read_text(encoding="utf-8") == "a\n" and len(calls) == 3
    assert sorted(x.name for x in tmp_path.iterdir()) == ["q.csv"]


def test_atomic_replace_gives_clear_error_and_no_temp(tmp_path, monkeypatch):
    target = tmp_path / "deep_audit_queue.csv"
    target.write_text("old", encoding="utf-8")

    def locked(src, dst):
        raise PermissionError(13, "in use")

    sleeps = []
    monkeypatch.setattr(io.os, "replace", locked)
    monkeypatch.setattr(io.time, "sleep", sleeps.append)
    with pytest.raises(PermissionError, match="deep_audit_queue.csv.*open in another program"):
        io.write_lines(["new"], target)
    assert len(sleeps) == io.REPLACE_RETRIES - 1
    assert target.read_text(encoding="utf-8") == "old"
    assert sorted(x.name for x in tmp_path.iterdir()) == ["deep_audit_queue.csv"]
