"""Parquet lake primitives: atomic writes, idempotent month-partition merges, audit.

Design notes:
  * one file per month partition (`month=YYYY-MM`) keeps file counts ~12/year and
    lets DuckDB prune by month without opening per-day fragments;
  * rows are sorted by (exchange, isin, trade_date) before writing so Parquet
    min/max statistics actually prune row groups for a single-ISIN time series;
  * every write is temp-file + os.replace, so a crashed run never leaves a
    half-written partition that readers can see.
"""

from __future__ import annotations

import hashlib
import os
import time
import uuid
from datetime import date, datetime, timezone
from pathlib import Path

import polars as pl

from . import schemas


def now_utc() -> datetime:
    return datetime.now(timezone.utc)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic_write_parquet(
    df: pl.DataFrame,
    dest: Path,
    sort_by: list[str] | None = None,
    row_group_size: int = 122_880,
    compression: str = "zstd",
    compression_level: int = 3,
) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if sort_by:
        df = df.sort(sort_by)
    tmp = dest.with_name(f".{dest.stem}.{uuid.uuid4().hex}.tmp.parquet")
    df.write_parquet(
        tmp,
        compression=compression,
        compression_level=compression_level,
        statistics=True,
        row_group_size=row_group_size,
    )
    os.replace(tmp, dest)
    return dest


def write_table(df: pl.DataFrame, dest: Path, schema: dict, sort_by: list[str] | None = None) -> Path:
    return atomic_write_parquet(schemas.conform(df, schema), dest, sort_by=sort_by)


def month_of(d: date) -> str:
    return f"{d.year:04d}-{d.month:02d}"


def append_parts(df: pl.DataFrame, directory: Path, prefix: str, schema: dict | None = None) -> Path:
    """Append-only output (audit, quarantine). One immutable file per batch."""
    if schema:
        df = schemas.conform(df, schema)
    directory.mkdir(parents=True, exist_ok=True)
    dest = directory / f"{prefix}-{uuid.uuid4().hex[:12]}.parquet"
    return atomic_write_parquet(df, dest)


class Audit:
    """Buffered ingest audit; flushed once per run as immutable Parquet parts."""

    def __init__(self, paths, run_id: str):
        self.dir = paths.lake_audit
        self.run_id = run_id
        self.rows: list[dict] = []

    def log(self, **kw) -> None:
        row = {
            "run_id": self.run_id,
            "stage": kw.get("stage", "ingest"),
            "source": kw.get("source", ""),
            "exchange": kw.get("exchange", ""),
            "trade_date": kw.get("trade_date"),
            "file_name": kw.get("file_name", ""),
            "file_sha256": kw.get("file_sha256", ""),
            "bytes_in": int(kw.get("bytes_in", 0)),
            "rows_in": int(kw.get("rows_in", 0)),
            "rows_accepted": int(kw.get("rows_accepted", 0)),
            "rows_rejected": int(kw.get("rows_rejected", 0)),
            "rows_duplicate": int(kw.get("rows_duplicate", 0)),
            "cutoff_date": kw.get("cutoff_date"),
            "duration_ms": float(kw.get("duration_ms", 0.0)),
            "status": kw.get("status", "ok"),
            "error": kw.get("error"),
            "ingested_at": kw.get("ingested_at") or now_utc(),
        }
        self.rows.append(row)

    def flush(self) -> int:
        if not self.rows:
            return 0
        df = pl.DataFrame(self.rows, schema=schemas.AUDIT)
        append_parts(df, self.dir / "ingest_log", prefix=self.run_id, schema=schemas.AUDIT)
        return len(self.rows)


def timer() -> float:
    return time.perf_counter()


def elapsed_ms(start: float) -> float:
    return round((time.perf_counter() - start) * 1000, 1)
