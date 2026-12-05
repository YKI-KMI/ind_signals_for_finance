"""Command line entry point: seed → ingest → build → query/verify/bench."""

from __future__ import annotations

import argparse
import sys
from datetime import date, datetime, time, timedelta

import polars as pl

from .config import IST, PATHS


def _as_of(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        dt = datetime.fromisoformat(value)
    except ValueError:
        d = date.fromisoformat(value)
        dt = datetime.combine(d, time(19, 0))
    return dt.replace(tzinfo=IST) if dt.tzinfo is None else dt


def _fmt(v) -> str:
    if v is None:
        return ""
    if isinstance(v, float):
        if v != v:
            return "NaN"
        return f"{v:,.2f}".rstrip("0").rstrip(".") if abs(v) < 1e6 else f"{v:,.0f}"
    if isinstance(v, bool):
        return "true" if v else "false"
    return str(v)


def show(df: pl.DataFrame, limit: int = 25, title: str | None = None) -> None:
    if title:
        print(f"\n{title}")
    if df is None or df.height == 0:
        print("  (no rows)")
        return
    rows = [[_fmt(v) for v in r] for r in df.head(limit).iter_rows()]
    cols = list(df.columns)
    widths = [max(len(c), *(len(r[i]) for r in rows)) if rows else len(c) for i, c in enumerate(cols)]
    widths = [min(w, 32) for w in widths]
    print("  " + "  ".join(c[:w].ljust(w) for c, w in zip(cols, widths)))
    print("  " + "  ".join("-" * w for w in widths))
    for r in rows:
        print("  " + "  ".join(v[:w].ljust(w) for v, w in zip(r, widths)))
    if df.height > limit:
        print(f"  … {df.height - limit} more rows")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="idp", description="T+1 Indian equity market data pipeline")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("seed", help="write folder calendar + runnable exchange fixtures")
    s.add_argument("--start", default="2024-11-01")
    s.add_argument("--end", default="2025-02-03")
    s.add_argument("--synthetic", type=int, default=0, help="extra synthetic companies for volume tests")
    s.add_argument("--reset", action="store_true", help="delete data/raw and data/reference first")

    for name, help_ in (("ingest", "parse raw exchange files into the raw lake (T+1 gated)"),
                        ("build", "build curated Parquet tables from the raw lake")):
        sp = sub.add_parser(name, help=help_)
        sp.add_argument("--as-of", default=None, help="ISO date/datetime in IST (default: now)")
        sp.add_argument("--conservative", action="store_true", help="drop one extra trading day")
        sp.add_argument("--workers", type=int, default=None)
        if name == "build":
            sp.add_argument("--months", default=None, help="comma separated YYYY-MM to rebuild incrementally")
            sp.add_argument("--total-return", action="store_true", help="also adjust for cash dividends")

    r = sub.add_parser("run", help="seed (if needed) + ingest + build")
    r.add_argument("--as-of", default=None)
    r.add_argument("--conservative", action="store_true")
    r.add_argument("--workers", type=int, default=None)
    r.add_argument("--synthetic", type=int, default=0)
    r.add_argument("--total-return", action="store_true")

    q = sub.add_parser("query", help="run a named analytical query")
    q.add_argument("name", nargs="?", default=None)
    q.add_argument("--list", action="store_true")

    sq = sub.add_parser("sql", help="run arbitrary DuckDB SQL against the lake views")
    sq.add_argument("query", nargs="?", default=None)
    sq.add_argument("-f", "--file", default=None)

    v = sub.add_parser("verify", help="run pipeline invariants (T+1, OHLC, PIT, adjustments)")
    v.add_argument("--as-of", default=None)

    b = sub.add_parser("bench", help="throughput + latency benchmark; writes benchmarks/RESULTS.md")
    b.add_argument("--scale", type=int, default=3000, help="issuers in the synthetic scale test")
    b.add_argument("--no-write", action="store_true")

    c = sub.add_parser("calendar", help="show calendar sessions around a date")
    c.add_argument("--around", default="2025-02-03")

    args = p.parse_args(argv)

    if args.cmd == "seed":
        from .seed import seed

        if args.reset:
            import shutil

            for d in (PATHS.raw, PATHS.reference):
                if d.exists():
                    shutil.rmtree(d)
        info = seed(
            PATHS,
            start=date.fromisoformat(args.start),
            end=date.fromisoformat(args.end),
            synthetic=args.synthetic,
        )
        print("seeded " + ", ".join(f"{k}={v}" for k, v in info.items()))
        return 0

    if args.cmd == "calendar":
        from .calendar import TradingCalendar

        cal = TradingCalendar.from_csv(PATHS.reference / "holidays.csv")
        d = date.fromisoformat(args.around)
        days = pl.date_range(d - timedelta(days=6), d + timedelta(days=3), interval="1d", eager=True)
        frame = cal.sessions_frame(days.min(), days.max())
        show(frame.filter(pl.col("exchange") == "NSE"), limit=20, title="sessions (NSE)")
        st = cal.resolve_cutoff(datetime.combine(d, time(19, 0)))
        print(f"\n{st.describe()}")
        return 0

    if args.cmd in ("ingest", "build", "run"):
        from .pipeline import Pipeline

        if args.cmd == "run" and not (PATHS.raw / "NSE").exists():
            from .seed import seed

            print("no raw fixtures found — seeding first")
            seed(PATHS, synthetic=args.synthetic)
        pipe = Pipeline(PATHS, as_of=_as_of(args.as_of), conservative=args.conservative, workers=args.workers)
        print(pipe.settlement.describe())
        print(f"run_id={pipe.run_id}\n")
        if args.cmd in ("ingest", "run"):
            ing = pipe.ingest()
            print(
                f"ingest: {ing.files} files  {ing.rows_in:,} raw rows  {ing.rows_accepted:,} accepted  "
                f"{ing.rows_rejected:,} rejected  blocked_t1={ing.blocked_t1:,}  "
                f"dupes={ing.rows_duplicate:,}  skipped={ing.skipped_files:,}  {ing.duration_s}s  "
                f"({ing.rows_accepted / ing.duration_s:,.0f} rows/s)"
            )
        if args.cmd in ("build", "run"):
            months = [m.strip() for m in args.months.split(",")] if args.cmd == "build" and args.months else None
            bld = pipe.build(months=months, include_dividends=args.total_return)
            print(
                f"build:  {bld.months} months  {bld.rows:,} curated rows  "
                f"recon_breaks={bld.recon_breaks:,}  dropped_t1={bld.dropped_t1:,}  "
                f"not_final={bld.dropped_not_final:,}  unlisted={bld.dropped_unlisted:,}  "
                f"non_session={bld.dropped_non_session:,}  {bld.duration_s}s"
            )
        return 0

    if args.cmd == "query":
        from .serve import QUERIES, Warehouse

        if args.list or not args.name:
            print("queries:\n  " + "\n  ".join(QUERIES))
            return 0
        wh = Warehouse(PATHS)
        show(wh.query(args.name), title=args.name)
        return 0

    if args.cmd == "sql":
        from .serve import Warehouse

        q = args.query
        if args.file:
            q = open(args.file, encoding="utf-8").read()
        if not q:
            print("pass SQL as an argument or with -f file.sql", file=sys.stderr)
            return 2
        wh = Warehouse(PATHS)
        stmts = [s.strip() for s in q.split(";") if s.strip()]
        for stmt in stmts:
            show(wh.sql(stmt))
        return 0

    if args.cmd == "verify":
        from .verify import run_verify

        return run_verify(PATHS, as_of=_as_of(args.as_of))

    if args.cmd == "bench":
        from .bench import run_bench

        return run_bench(PATHS, scale_issuers=args.scale, write=not args.no_write)

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
