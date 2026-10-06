"""Deterministic, atomic table / file I/O shared by every stage.

* Parquet: zstd, no index, no statistics, explicit Arrow schema derived from ``schemas.py`` so the
  same DataFrame always produces byte-identical files.
* Every writer is atomic: write to a temp file in the destination directory, fsync, ``os.replace``.
* JSONL is append-only (review logs): ``append_jsonl`` never rewrites, ``read_jsonl`` tolerates a
  torn last line and reports undecodable lines instead of raising.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterable, Iterator

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from . import schemas as S
from .schemas import TableSchema

_CHUNK = 1 << 20  # 1 MiB

_ARROW_TYPES = {
    S.STR: pa.string(),
    S.I64: pa.int64(),
    S.F64: pa.float64(),
    S.BOOL: pa.bool_(),
    S.LIST_STR: pa.list_(pa.string()),
}


# --------------------------------------------------------------------------------------------
# atomic write helper
# --------------------------------------------------------------------------------------------


REPLACE_RETRIES = 5  # Windows: os.replace fails while the target is open elsewhere (e.g. Excel)
REPLACE_BACKOFF_SEC = 0.2  # waits 0.2, 0.4, 0.8, 1.6 s between attempts


def _replace_with_retry(src: Path, dst: Path) -> None:
    for attempt in range(REPLACE_RETRIES):
        try:
            os.replace(src, dst)
            return
        except PermissionError as e:
            if attempt == REPLACE_RETRIES - 1:
                raise PermissionError(
                    e.errno, f"cannot replace '{dst}' after {REPLACE_RETRIES} attempts; it may be open in "
                    "another program (e.g. Excel or the review app). Close it and re-run.") from e
            time.sleep(REPLACE_BACKOFF_SEC * 2 ** attempt)


@contextmanager
def _atomic_path(path: Path | str) -> Iterator[Path]:
    """Yield a temp path in the target dir; on success fsync + os.replace onto ``path``."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    os.close(fd)
    tmp_path = Path(tmp)
    try:
        yield tmp_path
        with open(tmp_path, "rb+") as fh:
            fh.flush()
            os.fsync(fh.fileno())
        _replace_with_retry(tmp_path, path)
    except BaseException:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def _write_bytes_atomic(data: bytes, path: Path | str) -> Path:
    path = Path(path)
    with _atomic_path(path) as tmp:
        tmp.write_bytes(data)
    return path


# --------------------------------------------------------------------------------------------
# tables
# --------------------------------------------------------------------------------------------


def canonical_sort(df: pd.DataFrame, schema: TableSchema) -> pd.DataFrame:
    """Stable mergesort by ``schema.order`` (columns present); schema columns first, extras by name."""
    order = [c for c in schema.order if c in df.columns]
    out = df
    if order and len(df):
        out = df.sort_values(order, kind="mergesort", na_position="last")
    schema_cols = [c for c in schema.names if c in out.columns]
    extras = sorted(c for c in out.columns if c not in schema.names)
    return out[schema_cols + extras].reset_index(drop=True)


def _to_list_of_str(v: Any) -> Any:
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return None
    return [str(x) for x in v]


def _arrow_table(df: pd.DataFrame, schema: TableSchema) -> pa.Table:
    types = {c.name: (_ARROW_TYPES[c.dtype], c.dtype) for c in schema.columns}
    arrays, fields = [], []
    for name in df.columns:
        col = df[name]
        if name in types:
            atype, kind = types[name]
            if kind == S.LIST_STR:
                values = [_to_list_of_str(v) for v in col.tolist()]
                arr = pa.array(values, type=atype)
            elif kind == S.STR:
                values = [None if _is_null(v) else str(v) for v in col.tolist()]
                arr = pa.array(values, type=atype)
            elif kind == S.BOOL:
                values = [None if _is_null(v) else bool(v) for v in col.tolist()]
                arr = pa.array(values, type=atype)
            elif kind == S.I64:
                values = [None if _is_null(v) else int(v) for v in col.tolist()]
                arr = pa.array(values, type=atype)
            else:  # F64
                values = [None if _is_null(v) else float(v) for v in col.tolist()]
                arr = pa.array(values, type=atype)
        else:
            arr = pa.Array.from_pandas(col)
            atype = arr.type
        arrays.append(arr)
        fields.append(pa.field(str(name), atype))
    # no pandas metadata -> no index / version strings embedded in the file
    return pa.Table.from_arrays(arrays, schema=pa.schema(fields))


def write_table(df: pd.DataFrame, path: Path | str, schema: TableSchema, strict: bool = False) -> Path:
    """Validate, canonically sort and atomically write ``df`` as deterministic Parquet."""
    S.validate(df, schema, strict=strict)
    table = _arrow_table(canonical_sort(df, schema), schema)
    path = Path(path)
    with _atomic_path(path) as tmp:
        pq.write_table(
            table,
            tmp,
            compression="zstd",
            write_statistics=False,
            use_dictionary=True,
            store_schema=False,
        )
    return path


def read_table(path: Path | str, schema: TableSchema | None = None) -> pd.DataFrame:
    """Read Parquet; nullable int64 schema columns come back as pandas ``Int64``. Validates if schema given."""
    df = pq.read_table(Path(path)).to_pandas()
    if schema is not None:
        for c in schema.columns:
            if c.name not in df.columns:
                continue
            if c.dtype == S.I64 and c.nullable:
                df[c.name] = df[c.name].astype("Int64")
            elif c.dtype == S.LIST_STR:
                df[c.name] = [None if v is None else list(v) for v in df[c.name].tolist()]
        S.validate(df, schema)
    return df


# --------------------------------------------------------------------------------------------
# hashing
# --------------------------------------------------------------------------------------------


def _is_null(v: Any) -> bool:
    if v is None or v is pd.NA or v is pd.NaT:
        return True
    if isinstance(v, (float, np.floating)):
        return bool(np.isnan(v))
    return False


def _norm(v: Any) -> Any:
    if isinstance(v, (list, tuple, np.ndarray)):
        return [_norm(x) for x in list(v)]
    if _is_null(v):
        return None
    if isinstance(v, np.generic):
        v = v.item()
    if isinstance(v, float) and math.isinf(v):
        return "inf" if v > 0 else "-inf"
    return v


def frame_content_hash(df: pd.DataFrame) -> str:
    """sha256 over column names + row values (numpy/list normalised, NaN -> None)."""
    h = hashlib.sha256()
    h.update(json.dumps([str(c) for c in df.columns], ensure_ascii=False).encode("utf-8"))
    h.update(b"\n")
    for row in df.itertuples(index=False, name=None):
        h.update(json.dumps([_norm(v) for v in row], ensure_ascii=False, default=str).encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()


def file_sha256(path: Path | str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while chunk := fh.read(_CHUNK):
            h.update(chunk)
    return h.hexdigest()


# --------------------------------------------------------------------------------------------
# text formats
# --------------------------------------------------------------------------------------------


def write_csv(df: pd.DataFrame, path: Path | str) -> Path:
    """UTF-8, LF line endings, no index, atomic."""
    text = df.to_csv(index=False, lineterminator="\n")
    return _write_bytes_atomic(text.encode("utf-8"), path)


def write_json(obj: Any, path: Path | str) -> Path:
    text = json.dumps(obj, indent=2, sort_keys=True, ensure_ascii=False, default=str) + "\n"
    return _write_bytes_atomic(text.encode("utf-8"), path)


def write_lines(lines: Iterable[str], path: Path | str) -> Path:
    text = "".join(f"{line}\n" for line in lines)
    return _write_bytes_atomic(text.encode("utf-8"), path)


def append_jsonl(path: Path | str, record: dict) -> None:
    """Append one JSON line (sort_keys). Never rewrites existing content."""
    if not isinstance(record, dict):
        raise TypeError("record must be a dict")
    line = json.dumps(record, sort_keys=True, ensure_ascii=False) + "\n"
    if "\n" in line[:-1]:
        raise ValueError("serialised record contains a newline")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "ab") as fh:
        # if a previous writer died mid-line, start on a fresh line so this record stays intact
        if fh.tell() > 0:
            with open(path, "rb") as rf:
                rf.seek(-1, os.SEEK_END)
                if rf.read(1) != b"\n":
                    fh.write(b"\n")
        fh.write(line.encode("utf-8"))
        fh.flush()
        os.fsync(fh.fileno())


def read_jsonl(path: Path | str) -> tuple[list[dict], list[tuple[int, str]]]:
    """Return (records, bad_lines). Missing file -> ([], []). Blank lines are skipped silently."""
    path = Path(path)
    if not path.exists():
        return [], []
    records: list[dict] = []
    bad: list[tuple[int, str]] = []
    with open(path, "rb") as fh:
        for i, raw in enumerate(fh, start=1):
            text = raw.decode("utf-8", errors="replace").rstrip("\r\n")
            if not text.strip():
                continue
            try:
                obj = json.loads(text)
            except json.JSONDecodeError:
                bad.append((i, text))
                continue
            if isinstance(obj, dict):
                records.append(obj)
            else:
                bad.append((i, text))
    return records, bad
