# isff — T+1 Indian equity & listed-company pipeline

A single-node, high-throughput lakehouse for NSE / BSE / MSEI cash-market data with
a hard **T+1** settlement gate. Runs on the fixtures in this repo with no external
services: `python -m idp run`.

```
raw bhavcopies (CSV)  ──►  Polars parse/normalize  ──►  Parquet lake  ──►  DuckDB views  ──►  SQL
   NSE legacy/UDiFF            threads, Arrow             monthly, zstd        zero-copy        CLI / BI
   BSE legacy, MSEI            row-level rejects          sorted by isin       vectorized
                                     │
                                     └──► quarantine/ (t1_violation, invalid_isin, bad_ohlc, …)
```

## Quickstart

```bash
python -m idp seed                        # 16 issuers, 64 sessions, real file formats
python -m idp run --as-of 2025-02-03T19:00
python -m idp verify                      # 15 invariants, exits non-zero on failure
python -m idp query breadth
python -m idp bench                       # writes benchmarks/RESULTS.md
```

Actual output on this machine (Windows, 18 logical cores):

```
as_of=2025-02-03 19:00 IST  cutoff(trade_date<=)=2025-01-31  lag=1 trading day(s)
ingest: 195 files  1,913 raw rows  1,882 accepted  31 rejected  blocked_t1=29  dupes=14  skipped=0  1.36s
build:  3 months  1,852 curated rows  recon_breaks=3  dropped_t1=0  not_final=2  ...  0.19s
```

Requirements: Python ≥ 3.10, `duckdb`, `polars`, `pyarrow`, `numpy`. Put the repo
root on `PYTHONPATH` or `pip install -e .` for the `idp` console script.

## Layout (deliberately flat)

```
idp/
  calendar.py     trading calendar, muhurat sessions, T+1 cutoff resolver
  seed.py         fixtures in NSE legacy / NSE UDiFF / BSE legacy / MSEI formats
  sources/parsers.py  one vectorized parser, alias-driven for all four feeds
  registry.py     SCD2 companies + listings, validation
  curated.py      T+1 gate, listing lifecycle, recon, adjustment factors, quality
  pipeline.py     threaded ingest, content-addressed parts, monthly compaction, build
  lake.py         atomic Parquet writes, merge, audit
  serve.py        DuckDB connection + named analytical queries
  verify.py       invariants
  bench.py        throughput / storage / latency benchmark
sql/views.sql     serving views + point-in-time macros
```

No `bronze/silver/gold` ceremony: there are exactly three useful states — **raw**
(as received, immutable parts), **curated** (typed, T+1-safe, conformed), and
**serving views** (SQL over Parquet). Anything else is a folder that costs a
`cp` and a maintenance burden.

---

## 1. Stack and why it wins

| Layer | Choice | Beat by | Why it is faster |
|---|---|---|---|
| CSV parse + normalize | **Polars 1.x** (`read_csv`, expression engine) | pandas, `csv` loops | Rust multi-threaded parser, Arrow buffers, no per-cell Python objects. Measured **1.3–1.6M rows/s vs 0.15–0.32M rows/s** for a `csv.DictReader` loop (5–9× across runs) on a 200k-row, 21.8 MB NSE file. |
| Intermediate representation | **Apache Arrow** (Polars native, Parquet handoff) | pickled DataFrames, JSON | Columnar, zero-copy between Polars and DuckDB; 2–4 bytes/value with dictionary encoding instead of object pointers. |
| Storage | **Parquet + zstd-3**, monthly `month=YYYY-MM` partitions | CSV / JSON / row-store | Predicate + row-group min/max pruning, 3.9× smaller than CSV even on incompressible synthetic random floats (real price panels do far better), column projection so a 12-column query never touches 25. |
| Serving | **DuckDB embedded** (vectorized, in-process) | Postgres/MySQL, Spark | No server or JVM, scans Parquet directly (**28–57M rows/s** measured), low-millisecond warm point lookups. Spark's 1–5 s job startup alone exceeds most query budgets here. |
| Orchestration | one **idempotent CLI**, driven by cron / systemd timer / Airflow / Dagster | bundled scheduler | A daily batch has one dependency edge; a scheduler framework adds a metadata DB, webserver and upgrade treadmill for no throughput. `run` is safe to retry because it is content-addressed and T+1-gated. |
| Registry / PIT | **DuckDB SCD2 tables + as-of macros** | bitemporal graph DB | Thousands of rows; joins are microseconds; no extra engine. |

**Scale math.** ~2,500 NSE + ~5,000 BSE + MSEI names × 250 sessions × 25 years ≈
50M EOD rows. At ~55–90 bytes/row compressed that is **3–5 GB of Parquet** — one
node, one process, sub-second scans. A cluster is not the bottleneck; parsing and
correctness are.

**When to change the stack**

- **Many concurrent readers / an API with >100 rps** → ClickHouse
  (`ReplacingMergeTree(ingested_at)` keyed by `(exchange, isin, trade_date)`
  preserves the same upsert semantics) or DuckDB behind a read pool.
- **Multiple writers or time-travel consumers** → Apache Iceberg with hidden
  partitioning by `trade_date`; the Parquet files here are already the Iceberg
  data-file layout.
- **Hundreds of GB of intraday ticks** → keep this EOD layer and add a separate
  tick store; do not stretch the T+1 design to cover real-time.

**Bottlenecks eliminated**

| Bottleneck | Removed by |
|---|---|
| Python row loops over 5k securities × 250 days | columnar expressions; only per-security reductions (like factor segments) touch Python |
| Rewriting a whole history when an action arrives | immutable factor *segments*; prices never change, only the factor table appends |
| Duplicate re-deliveries | content-addressed incoming parts + `keep="last"` merge ordered by `(is_final, ingested_at)` |
| Full-partition rewrite on daily increments | compaction touches only months with new files; `--months` rebuilds curated slices |
| Row-store scans for "top delivery% yesterday" | Parquet + DuckDB column pruning, no indexes to maintain |
| Reading a 20-year partition for one symbol | files sorted by `(exchange, isin, trade_date)` so row-group statistics prune |

---

## 2. Data model, partitioning, compression

```
data/lake/
  raw/eod/month=YYYY-MM/part-000.parquet          # as-received, typed, t1-gated
  curated/eod_equity/month=YYYY-MM/part-000.parquet
  curated/registry/{companies,listings,corporate_actions,fundamentals}.parquet
  curated/factors/adjustment_factors.parquet
  curated/recon/recon_breaks.parquet
  curated/quality/eod_quality.parquet
  quarantine/parts/*.parquet
  audit/ingest_log/*.parquet
  meta/{settlement_state,trading_calendar,ingested_files}.parquet
```

| Table | Grain / key | Partition | Sort | Notes |
|---|---|---|---|---|
| `eod` | `(exchange, isin, trade_date, series)` | month | `exchange, isin, trade_date` | OHLCV, turnover ₹, trades, delivery qty/%, `is_final`, `close_adj` |
| `companies` | `(isin, valid_from)` | none | `isin, valid_from` | SCD2 legal entity, sector, face value; `valid_to` exclusive |
| `listings` | `(isin, exchange, valid_from)` | none | `isin, exchange, valid_from` | symbol, BSE scrip code, series, lifecycle, index tags |
| `corporate_actions` | `action_id` | none | `isin, ex_date` | ex/record/announced dates, ratio, dividend, rights price |
| `adjustment_factors` | `(isin, valid_from)` | none | `isin, valid_from` | piecewise-constant cumulative multiplier |
| `fundamentals` | `(isin, period_end, filed_at)` | none | `isin, period_end` | `filed_at` is the only legal as-of key |
| `recon_breaks` | `(trade_date, isin)` | none | `trade_date, severity` | cross-venue mismatches only |
| `ingest_log` | append-only | none | — | sha256, rows in/accepted/rejected, cutoff, latency |

**Partitioning trade-off.** Day partitions maximise pruning but a 25-year backfill
creates ~19k directories and small files per exchange; monthly partitions keep
file count at ~300 and still prune a 20-year scan to the months you ask for. For a
"last 90 days" hot path, add a second day-partitioned table written by the same
job — do not switch the whole lake.

**Compression.** zstd level 3 (write-speed sweet spot), row groups of 122,880
rows, dictionary encoding for `exchange/series/instrument_type`, stats on every
column. Sorted-by-`isin` row groups make `WHERE isin = ?` prune instead of scan.
Prices are `Float64` (exact for 2-dp values in this range and vectorizes fastest);
if you need accounting-grade money, move `turnover_inr` to `Decimal128(18,2)` and
accept the ~2× slowdown on that column only.

**Point-in-time joins.** `valid_to` is exclusive (`9999-12-31` = open). Every
registry read goes through `company_asof(d)`, `listing_asof(d)` or
`fundamentals_asof(d)`, so a rename, delisting or late filing cannot leak into an
earlier as-of query.

---

## 3. T+1 guardrails, reconciliation, adjustments

### Cutoff

```
latest_settled_trading_date = most recent session whose settlement has completed
cutoff(trade_date <=)       = prev_trading_day(as_of)        # 1 trading day lag
```

The cutoff uses the exchange calendar (weekday closure, per-exchange holidays,
muhurat sessions), not calendar-day arithmetic. `--conservative` drops one more
session for days when the exchange file has not landed by run time. The state is
persisted to `meta/settlement_state.parquet` and is the single source of truth for
every view.

**Four gates, so a bad file cannot leak even if one is bypassed:**

1. **Ingest** — rows with `trade_date > cutoff` are written to `quarantine` as
   `t1_violation` and never enter the raw lake. (Fixture: the 2025-02-03
   same-day file is blocked; 29 rows.)
2. **Finality** — a file whose delivery columns exist but are empty (`DELIV_QTY`
   blank) is `is_final=false`; it stays in raw for a later re-delivery but is
   excluded from curation. (Fixture: MSEI 2025-01-31, 2 rows.)
3. **Curation** — `build_eod` re-applies the cutoff, drops non-final rows, requires
   the trade date to be a real session for that venue, and enforces the listing
   lifecycle (`valid_from <= trade_date < valid_to`) before writing curated.
4. **Serving** — every `eod` view filters `trade_date <= (SELECT cutoff_date FROM
   settlement_state)`. A stale or hand-edited curated file still cannot be served
   past the cutoff.

`verify` asserts gates 1–4 plus OHLC envelopes, delivery bounds, duplicate keys,
ISIN Luhn checksums, PIT filing order and adjustment continuity.

### Reconciliation across NSE / BSE

ISIN is the identity; `symbol` and BSE scrip code are per-venue attributes. The
join is restricted to pairs that are **listed on both venues on that date** —
otherwise every BSE-only small cap raises a false `MISSING_NSE`.

| break_type | rule | severity |
|---|---|---|
| `CLOSE_MISMATCH` | \|close_NSE/close_BSE − 1\| × 10⁴ > 50 bps | HIGH if > 100 bps |
| `MISSING_NSE` / `MISSING_BSE` | expected dual listing absent from one venue | HIGH |
| `VOLUME_OUTLIER` | volume ratio > 25× or < 1/25× | LOW (venue mix differs legitimately) |

Fixture injections produce exactly one of each. Volume is a weak signal by design:
the same security genuinely trades different volumes on two venues; it is a
plumbing check, not a price check.

### Corporate actions

```
SPLIT  1 old : 2 new     price step = 1/2
BONUS  1 new : 1 held    price step = 1/(1+1)
RIGHTS 1 new : 4 held    step = TERP / prev_close,
                         TERP = (4·P + 1·subscription) / 5
DIVIDEND                 step = (P − D)/P   (only with --total-return)
```

`close_adj(t) = close(t) × Π{step_j : ex_date_j > t}`. Factors are written as
**segments** `[valid_from, valid_to) → cum_factor`, computed once per security in
a per-security loop (registry-sized, not row-sized), then applied with an ASOF
join. A new action appends one segment; no historical price is rewritten. The
first segment starts at 1900-01-01 and the last ends at 9999-12-31, so a lookup
can never miss.

Verified end-to-end: the unadjusted ARJNPET series gaps **49.9%** on the split
ex-date while the adjusted max daily move is **3.8%** — and `verify` checks both
directions so a silently mis-signed ratio fails the build.

---

## 4. Running and operating

```bash
python -m idp seed --synthetic 500          # bigger fixture universe
python -m idp ingest --as-of 2025-02-03T19:00 --workers 8
python -m idp build  --months 2025-01        # incremental curated slice
python -m idp run --as-of 2025-01-31T10:00   # cutoff moves to 2025-01-30
python -m idp query --list
python -m idp query recon_summary
python -m idp sql "SELECT * FROM settlement_state"
```

Recommended production schedule: run at **18:45 IST** (after the exchange
bhavcopy and delivery files publish), with retries at 19:15/21:00. The command is
idempotent: the content hash ledger skips files already ingested, and a corrected
re-delivery (new hash) wins the `keep="last"` merge. A backfill is just a loop over
`--as-of` dates or a single run with a later as-of (the lake holds everything up
to the cutoff).

Operational signals worth alerting on: per-date row count vs its 5-day median,
`delivery_coverage_pct` per exchange, `recon_breaks` by severity, quarantine
growth by reason, and ingest wall time vs the 18:45→09:15 window.

---

## 5. Benchmarks (this machine)

`python -m idp bench` regenerates `benchmarks/RESULTS.md`.

| measurement | value |
|---|---|
| Polars parse+normalize, 200k rows / 21.8 MB | 0.149 s (1.34M rows/s) |
| Python `csv.DictReader` baseline, same file | 1.35 s (148k rows/s) — **9.1× slower** |
| Parquet write, 1.57M rows | 1.24 s (1.26M rows/s) |
| Parquet size vs CSV | 89.5 MB vs 348 MB (**3.9×** on random synthetic floats) |
| Point lookup (ISIN + full history) | 12 ms warm / 58 ms cold |
| Full monthly aggregation, 1.57M rows | 28 ms (~57M rows/s) |
| Latest cross-section top-20 | 57 ms |
| Fixture pipeline (195 files) | ingest 1.46 s, build 0.18 s |

Run-to-run variance is real (this is a laptop, not a tuned server), so treat the
rows/s figures as order-of-magnitude. Caveats: fixture throughput is dominated by
per-file fixed cost (195 tiny files), so read the synthetic rows/s; cold timings
still benefit from the OS page cache; the compression ratio is pessimistic because
synthetic prices are uniform random — sorting by ISIN plus real, autocorrelated
prices typically reach 8–15×.

A 56-issuer run (`seed --synthetic 40`) parses 7,113 rows across the same 195 files
in 1.5 s and builds 6,892 curated rows in 0.19 s, i.e. fixed per-file cost amortises
as the universe grows.

To push further: raise `--workers` until CPU saturates; write day partitions for
the last quarter; precompute `ret_1d` and liquidity buckets into curated; enable
Parquet bloom filters on `isin` if you ever query it without the sort prefix;
move to ClickHouse when reader concurrency, not scan speed, becomes the limit.

---

## Limitations

- Fixtures are **synthetic**; ISINs pass Luhn but the issuers are fictional. The
  holiday list is a seed to be replaced from the official NSE/BSE circulars.
- Corporate actions and fundamentals arrive as registry CSVs. Real ingestion needs
  the NSE/BSE corporate-action feeds and XBRL filing extraction; the PIT model
  (`filed_at`) is already in place for them.
- Cash equities only; no derivatives, no intraday, no index constituents beyond
  the `index_memberships` tags on listings.
- MSEI is modelled with a UDiFF-shaped file and delivery columns; adjust the alias
  map if your MSEI extract differs.
- No auth/multi-tenancy; DuckDB is embedded and single-writer by design.
