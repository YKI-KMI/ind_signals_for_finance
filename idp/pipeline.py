"""Orchestration: parallel ingest → T+1 gate → curated build → Parquet + DuckDB handoff.

Ingest is CPU-bound in Polars' Rust CSV reader and I/O-bound on the exchange
files, so it fans out across threads. Each file lands as an immutable part keyed
by its content hash; a per-month compaction then dedupes by (exchange, isin,
trade_date, series). No row is ever promoted past the T+1 cutoff.
"""

from __future__ import annotations

import os
import shutil
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import polars as pl

from . import curated, registry, schemas
from .calendar import TradingCalendar
from .config import EXCHANGES, PATHS, Paths
from .lake import (
    Audit,
    append_parts,
    atomic_write_parquet,
    now_utc,
    sha256_file,
    write_table,
)
from .sources import parse_bhavcopy


@dataclass
class IngestStats:
    files: int = 0
    rows_in: int = 0
    rows_accepted: int = 0
    rows_rejected: int = 0
    rows_duplicate: int = 0
    blocked_t1: int = 0
    pending_files: int = 0
    skipped_files: int = 0
    errors: int = 0
    months: int = 0
    duration_s: float = 0.0


@dataclass
class BuildStats:
    months: int = 0
    rows: int = 0
    dropped_t1: int = 0
    dropped_not_final: int = 0
    dropped_unlisted: int = 0
    dropped_non_session: int = 0
    duplicates: int = 0
    recon_breaks: int = 0
    duration_s: float = 0.0
    notes: list[str] = field(default_factory=list)


class Pipeline:
    def __init__(
        self,
        paths: Paths = PATHS,
        as_of: datetime | date | None = None,
        conservative: bool = False,
        workers: int | None = None,
    ):
        self.paths = paths
        hol = paths.reference / "holidays.csv"
        if not hol.exists():
            raise FileNotFoundError(f"{hol} missing — run `python -m idp seed` first")
        self.cal = TradingCalendar.from_csv(hol)
        self.as_of = as_of or datetime.now(timezone.utc)
        self.settlement = self.cal.resolve_cutoff(self.as_of, conservative=conservative)
        self.workers = workers or min(8, max(1, (os.cpu_count() or 4)))
        self.run_id = f"{now_utc():%Y%m%dT%H%M%SZ}-{uuid.uuid4().hex[:6]}"

    # ------------------------------------------------------------------ ingest
    def discover(self) -> list[tuple[Path, str]]:
        out: list[tuple[Path, str]] = []
        for ex in EXCHANGES:
            base = self.paths.raw / ex
            if not base.exists():
                continue
            for p in sorted(base.rglob("*")):
                if p.is_file() and p.suffix.lower() in (".csv", ".txt"):
                    out.append((p, ex))
        return out

    def _ledger_path(self) -> Path:
        return self.paths.lake_meta / "ingested_files.parquet"

    def _load_ledger(self) -> set[tuple[str, str]]:
        p = self._ledger_path()
        if not p.exists():
            return set()
        df = pl.read_parquet(p)
        return set(zip(df["file_sha256"].to_list(), df["file_name"].to_list()))

    def _append_ledger(self, rows: list[dict]) -> None:
        if not rows:
            return
        p = self._ledger_path()
        new = pl.DataFrame(rows)
        if p.exists():
            new = pl.concat([pl.read_parquet(p), new], how="vertical_relaxed")
        atomic_write_parquet(
            new.unique(subset=["file_sha256", "file_name"], keep="last"),
            p,
            sort_by=["file_name"],
        )

    def _ingest_file(
        self,
        path: Path,
        exchange: str,
        listings: pl.DataFrame,
        cutoff: date,
        ingested_at: datetime,
        known: set[tuple[str, str]] | None = None,
    ) -> dict:
        t0 = time.perf_counter()
        digest = sha256_file(path)
        size = path.stat().st_size
        base = {
            "exchange": exchange,
            "file_name": path.name,
            "file_sha256": digest,
            "bytes_in": size,
            "cutoff_date": cutoff,
        }
        if known and (digest, path.name) in known:
            base.update(
                stage="ingest",
                source="ledger",
                trade_date=None,
                rows_in=0,
                rows_accepted=0,
                rows_rejected=0,
                duration_ms=(time.perf_counter() - t0) * 1000,
                status="skipped",
            )
            return {"audit": base, "accepted": None, "rejected": None, "written": 0, "blocked": None, "months": set(), "skipped": True}
        try:
            res = parse_bhavcopy(path, exchange, listings=listings, run_id=self.run_id, ingested_at=ingested_at)
        except Exception as exc:  # a bad file must not kill the batch
            base.update(status="error", error=f"{type(exc).__name__}: {exc}", duration_ms=(time.perf_counter() - t0) * 1000)
            return {"audit": base, "accepted": None, "rejected": None, "written": 0, "blocked": None, "months": set()}

        if res.accepted.height == 0:
            base.update(
                stage="ingest",
                source=res.source_format,
                trade_date=None,
                rows_in=res.rows_in,
                rows_accepted=0,
                rows_rejected=res.rejected.height,
                duration_ms=(time.perf_counter() - t0) * 1000,
                status="empty",
            )
            return {"audit": base, "accepted": None, "rejected": res.rejected, "written": 0, "blocked": None, "months": set()}

        allowed = res.accepted.filter(pl.col("trade_date") <= pl.lit(cutoff, dtype=pl.Date))
        blocked = res.accepted.filter(pl.col("trade_date") > pl.lit(cutoff, dtype=pl.Date))
        written = 0
        months: set[str] = set()
        if allowed.height:
            allowed = allowed.with_columns(
                pl.col("trade_date").dt.strftime("%Y-%m").alias("_month")
            )
            for (month,), part in allowed.group_by(["_month"], maintain_order=True):
                dest = self.paths.lake_raw_eod / f"month={month}" / "_incoming" / f"{digest[:16]}.parquet"
                atomic_write_parquet(part.drop("_month"), dest)
                written += part.height
                months.add(month)

        audit = dict(base)
        audit.update(
            stage="ingest",
            source=res.source_format,
            trade_date=res.trade_dates[0] if res.trade_dates else None,
            rows_in=res.rows_in,
            rows_accepted=written,
            rows_rejected=res.rejected.height + blocked.height,
            rows_duplicate=0,
            duration_ms=(time.perf_counter() - t0) * 1000,
            status=(
                "blocked_t1"
                if written == 0 and blocked.height
                else ("pending" if res.pending else ("ok" if written else "empty"))
            ),
        )
        return {
            "audit": audit,
            "accepted": allowed if written else None,
            "rejected": res.rejected,
            "blocked": blocked,
            "pending": res.pending,
            "written": written,
            "months": months,
            "rows_in": res.rows_in,
        }

    def ingest(self) -> IngestStats:
        t0 = time.perf_counter()
        listings = registry.load_listings(self.paths)
        files = self.discover()
        audit = Audit(self.paths, self.run_id)
        ingested_at = now_utc()
        stats = IngestStats(files=len(files))
        quarantine: list[pl.DataFrame] = []
        touched: set[str] = set()
        known = self._load_ledger()
        ledger_rows: list[dict] = []

        # later files in a delivery batch get a slightly later ingested_at, so a
        # corrected re-delivery deterministically wins the keep-last merge
        with ThreadPoolExecutor(max_workers=self.workers) as ex:
            futures = [
                ex.submit(
                    self._ingest_file,
                    p,
                    e,
                    listings,
                    self.settlement.cutoff_date,
                    ingested_at + timedelta(microseconds=i),
                    known,
                )
                for i, (p, e) in enumerate(files)
            ]
            for fut in futures:
                r = fut.result()
                stats.skipped_files += 1 if r.get("skipped") else 0
                if r["written"] > 0:
                    ledger_rows.append(
                        {
                            "file_sha256": r["audit"]["file_sha256"],
                            "file_name": r["audit"]["file_name"],
                            "exchange": r["audit"]["exchange"],
                            "trade_date": r["audit"].get("trade_date"),
                            "first_ingested_at": ingested_at,
                            "rows_accepted": r["written"],
                            "run_id": self.run_id,
                        }
                    )
                audit.log(**r["audit"])
                stats.rows_in += r["audit"].get("rows_in") or 0
                stats.rows_accepted += r["written"]
                blk = r.get("blocked")
                stats.blocked_t1 += blk.height if hasattr(blk, "height") else 0
                stats.pending_files += 1 if r.get("pending") else 0
                stats.errors += 1 if r["audit"]["status"] == "error" else 0
                touched |= r["months"]
                if r.get("rejected") is not None and r["rejected"].height:
                    q = r["rejected"].with_columns(
                        pl.lit(self.run_id).alias("run_id"),
                        pl.lit(ingested_at).cast(pl.Datetime("us", "UTC")).alias("ingested_at"),
                        pl.concat_str(
                            [pl.col("symbol").fill_null("?"), pl.lit("|"), pl.col("isin").fill_null("?")]
                        ).alias("payload"),
                    ).select(list(schemas.QUARANTINE.keys()))
                    quarantine.append(q)
                if r.get("blocked") is not None and r["blocked"].height:
                    b = r["blocked"]
                    q = b.select(
                        pl.lit(self.run_id).alias("run_id"),
                        pl.lit("t1_violation").alias("reason"),
                        pl.col("exchange"),
                        pl.col("trade_date"),
                        pl.col("isin"),
                        pl.col("symbol"),
                        pl.concat_str(
                            [
                                pl.col("symbol"),
                                pl.lit("|"),
                                pl.col("source_file"),
                                pl.lit("|trade_date="),
                                pl.col("trade_date").cast(pl.String),
                            ]
                        ).alias("payload"),
                        pl.lit(ingested_at).cast(pl.Datetime("us", "UTC")).alias("ingested_at"),
                    )
                    quarantine.append(q)

        # one compaction per touched month: idempotent upsert, keep newest
        for month in sorted(touched):
            stats.rows_duplicate += self._compact_month(self.paths.lake_raw_eod / f"month={month}")
            stats.months += 1

        self._append_ledger(ledger_rows)
        qdf = pl.concat(quarantine, how="vertical_relaxed") if quarantine else schemas.empty(schemas.QUARANTINE)
        # a re-run must not duplicate the same rejected row in the exception queue
        qdir = self.paths.lake_quarantine / "parts"
        existing_parts = sorted(qdir.glob("*.parquet")) if qdir.exists() else []
        keys = ["reason", "exchange", "trade_date", "isin", "symbol"]

        def _qkey(df: pl.DataFrame) -> pl.DataFrame:
            return df.with_columns(
                pl.concat_str(
                    [
                        pl.col("reason"),
                        pl.col("exchange"),
                        pl.col("trade_date").cast(pl.String),
                        pl.col("isin").fill_null(""),
                        pl.col("symbol").fill_null(""),
                    ],
                    separator="|",
                ).alias("_k")
            )

        if existing_parts and qdf.height:
            seen = _qkey(pl.read_parquet(existing_parts)).select("_k").unique()
            qdf = _qkey(qdf).join(seen, on="_k", how="anti").drop("_k")
        if qdf.height or not existing_parts:
            append_parts(qdf, qdir, prefix=self.run_id, schema=schemas.QUARANTINE)

        audit.log(
            stage="ingest_run",
            source="batch",
            rows_in=stats.rows_in,
            rows_accepted=stats.rows_accepted,
            rows_rejected=stats.rows_rejected,
            cutoff_date=self.settlement.cutoff_date,
            duration_ms=(time.perf_counter() - t0) * 1000,
            status="ok",
        )
        audit.flush()
        self._write_meta()
        stats.rows_rejected += sum(q.height for q in quarantine)
        stats.duration_s = round(time.perf_counter() - t0, 3)
        return stats

    def _compact_month(self, pdir: Path) -> int:
        inc = pdir / "_incoming"
        incoming = sorted(inc.glob("*.parquet")) if inc.exists() else []
        part = pdir / "part-000.parquet"
        files = ([part] if part.exists() else []) + incoming
        if not files:
            return 0
        df = pl.read_parquet(files)
        before = df.height
        # final rows outrank non-final ones; among final rows the newest delivery wins
        df = df.sort(["is_final", "ingested_at", "source_file"]).unique(
            subset=schemas.EOD_KEYS, keep="last"
        )
        atomic_write_parquet(df, part, sort_by=schemas.EOD_SORT)
        for f in incoming:
            f.unlink(missing_ok=True)
        return before - df.height

    # ------------------------------------------------------------------ build
    def _sessions(self, start: date, end: date) -> pl.DataFrame:
        return self.cal.sessions_frame(start, end)

    def _action_prev_closes(self, isins: list[str], cutoff: date) -> pl.DataFrame:
        glob = self.paths.lake_raw_eod.as_posix()
        lf = (
            pl.scan_parquet(f"{glob}/month=*/part-000.parquet", hive_partitioning=True)
            .filter(
                pl.col("isin").is_in(isins)
                & (pl.col("trade_date") <= pl.lit(cutoff, dtype=pl.Date))
                & pl.col("is_final")
            )
            .select("isin", "trade_date", "close")
        )
        return lf.collect().sort(["isin", "trade_date"])

    def build(self, months: list[str] | None = None, include_dividends: bool = False) -> BuildStats:
        t0 = time.perf_counter()
        stats = BuildStats()
        cutoff = self.settlement.cutoff_date
        companies = registry.load_companies(self.paths)
        listings = registry.load_listings(self.paths)
        actions = registry.load_actions(self.paths)
        fundamentals = registry.load_fundamentals(self.paths)
        clean, rejects = registry.validate_registry(companies, listings, actions, fundamentals)

        reg_dir = self.paths.lake_curated / "registry"
        write_table(clean["companies"], reg_dir / "companies.parquet", schemas.COMPANIES, sort_by=["isin", "valid_from"])
        write_table(clean["listings"], reg_dir / "listings.parquet", schemas.LISTINGS, sort_by=["isin", "exchange", "valid_from"])
        write_table(clean["actions"], reg_dir / "corporate_actions.parquet", schemas.ACTIONS, sort_by=["isin", "ex_date"])
        write_table(clean["fundamentals"], reg_dir / "fundamentals.parquet", schemas.FUNDAMENTALS, sort_by=["isin", "period_end"])
        rejects_df = pl.DataFrame(
            rejects, schema={"table": pl.String, "key": pl.String, "reason": pl.String}
        )
        rejects_df.write_parquet(self.paths.lake_curated / "registry_rejects.parquet")
        stats.notes.append(f"registry_rejects={len(rejects)}")

        month_dirs = sorted(p for p in self.paths.lake_raw_eod.glob("month=*") if p.is_dir())
        if months:
            month_dirs = [p for p in month_dirs if p.name.split("=")[1] in months]
        if not month_dirs:
            stats.duration_s = round(time.perf_counter() - t0, 3)
            return stats

        all_dates = [p.name.split("=")[1] for p in month_dirs]
        start = date(int(all_dates[0][:4]), int(all_dates[0][5:7]), 1)
        last_y, last_m = int(all_dates[-1][:4]), int(all_dates[-1][5:7])
        end = date(last_y + (last_m == 12), (last_m % 12) + 1, 1)
        sessions = self._sessions(start, end)

        action_isins = clean["actions"]["isin"].unique().to_list()
        closes = self._action_prev_closes(action_isins, cutoff)
        steps = curated.action_steps(clean["actions"], closes, include_dividends=include_dividends)
        factors = curated.factor_segments(steps)

        results: list[dict] = []
        with ThreadPoolExecutor(max_workers=self.workers) as ex:
            futs = [ex.submit(self._build_month, p, clean["listings"], sessions, factors, cutoff) for p in month_dirs]
            for fut in futs:
                results.append(fut.result())

        recon = [r["recon"] for r in results if r["recon"].height]
        quality = [r["quality"] for r in results if r["quality"].height]
        recon_df = pl.concat(recon) if recon else schemas.empty(schemas.RECON)
        quality_df = pl.concat(quality) if quality else curated.quality_report(schemas.empty(schemas.EOD))

        # incremental rebuilds must not drop untouched history
        recon_path = self.paths.lake_curated / "recon" / "recon_breaks.parquet"
        quality_path = self.paths.lake_curated / "quality" / "eod_quality.parquet"
        if months and recon_path.exists():
            recon_df = pl.concat([pl.read_parquet(recon_path), recon_df]).unique(
                subset=["trade_date", "isin"], keep="last"
            )
        if months and quality_path.exists():
            quality_df = pl.concat([pl.read_parquet(quality_path), quality_df]).unique(
                subset=["trade_date", "exchange"], keep="last"
            )
        atomic_write_parquet(
            schemas.conform(recon_df, schemas.RECON),
            recon_path,
            sort_by=["trade_date", "severity", "isin"],
        )
        atomic_write_parquet(quality_df, quality_path, sort_by=["trade_date", "exchange"])
        atomic_write_parquet(
            schemas.conform(factors, schemas.FACTORS),
            self.paths.lake_curated / "factors" / "adjustment_factors.parquet",
            sort_by=["isin", "valid_from"],
        )

        for r in results:
            stats.months += 1
            stats.rows += r["rows_out"]
            stats.dropped_t1 += r["stats"].get("dropped_t1", 0)
            stats.dropped_not_final += r["stats"].get("dropped_not_final", 0)
            stats.dropped_unlisted += r["stats"].get("dropped_unlisted", 0)
            stats.dropped_non_session += r["stats"].get("dropped_non_session", 0)
            stats.duplicates += r["stats"].get("duplicates", 0)
        stats.recon_breaks = recon_df.height
        stats.duration_s = round(time.perf_counter() - t0, 3)

        self._write_meta(sessions=sessions)
        audit = Audit(self.paths, self.run_id)
        audit.log(
            stage="build",
            source="curated",
            rows_in=stats.rows + stats.dropped_t1 + stats.dropped_not_final,
            rows_accepted=stats.rows,
            rows_rejected=stats.dropped_t1 + stats.dropped_not_final + stats.dropped_unlisted,
            cutoff_date=cutoff,
            duration_ms=(time.perf_counter() - t0) * 1000,
            status="ok",
        )
        audit.flush()
        return stats

    def _build_month(
        self,
        pdir: Path,
        listings: pl.DataFrame,
        sessions: pl.DataFrame,
        factors: pl.DataFrame,
        cutoff: date,
    ) -> dict:
        part = pdir / "part-000.parquet"
        if not part.exists():
            return {"rows_out": 0, "stats": {}, "recon": schemas.empty(schemas.RECON), "quality": curated.quality_report(schemas.empty(schemas.EOD))}
        raw = pl.read_parquet(part)
        eod, stats = curated.build_eod(raw, listings, sessions, cutoff)
        eod = curated.add_adjusted_prices(eod, factors)
        eod = schemas.conform(eod, schemas.CURATED_EOD)
        atomic_write_parquet(eod, self.paths.lake_curated / "eod_equity" / pdir.name / "part-000.parquet", sort_by=schemas.EOD_SORT)
        return {
            "rows_out": eod.height,
            "stats": stats,
            "recon": curated.reconcile(eod, listings),
            "quality": curated.quality_report(eod),
        }

    # ------------------------------------------------------------------ meta
    def _write_meta(self, sessions: pl.DataFrame | None = None) -> None:
        meta = self.paths.lake_meta
        state = pl.DataFrame(
            [
                {
                    "as_of": self.settlement.as_of_utc,
                    "as_of_ist": self.settlement.as_of_ist.strftime("%Y-%m-%d %H:%M:%S"),
                    "cutoff_date": self.settlement.cutoff_date,
                    "lag_trading_days": self.settlement.lag_trading_days,
                    "conservative": self.settlement.conservative,
                    "run_id": self.run_id,
                    "built_at": now_utc(),
                }
            ],
            schema=schemas.SETTLEMENT,
        )
        atomic_write_parquet(state, meta / "settlement_state.parquet")
        if sessions is None:
            sessions = self._calendar_for_lake()
        if sessions is not None:
            atomic_write_parquet(sessions, meta / "trading_calendar.parquet", sort_by=["date", "exchange"])

    def _calendar_for_lake(self) -> pl.DataFrame | None:
        months = sorted(p.name.split("=")[1] for p in self.paths.lake_raw_eod.glob("month=*") if p.is_dir())
        if not months:
            return None
        start = date(int(months[0][:4]), int(months[0][5:7]), 1)
        ly, lm = int(months[-1][:4]), int(months[-1][5:7])
        end = date(ly + (lm == 12), (lm % 12) + 1, 1)
        return self._sessions(start, end)

    # ------------------------------------------------------------------ run
    def run(self, include_dividends: bool = False) -> tuple[IngestStats, BuildStats]:
        ing = self.ingest()
        bld = self.build(include_dividends=include_dividends)
        return ing, bld

    def reset(self) -> None:
        if self.paths.lake.exists():
            shutil.rmtree(self.paths.lake)
