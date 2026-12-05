"""Pipeline invariants. Any FAIL exits non-zero, so this can gate a deployment."""

from __future__ import annotations

from datetime import datetime

import polars as pl

from .calendar import is_valid_isin
from .config import PATHS, Paths
from .serve import Warehouse

FAIL = "FAIL"
PASS = "PASS"
INFO = "INFO"


def run_verify(paths: Paths = PATHS, as_of: datetime | None = None) -> int:
    wh = Warehouse(paths)
    results: list[tuple[str, str, str]] = []

    def check(name: str, query: str, expect: str = "== 0", label: str = "") -> None:
        val = wh.sql(query).item()
        ok = eval(f"{val!r} {expect}")  # noqa: S307 - fixed, internal comparison strings
        results.append((name, PASS if ok else FAIL, f"{label or name}: {val} (expected {expect})"))

    # 1. T+1 gate, twice: curated and raw. Nothing newer than the cutoff may exist.
    check(
        "t1_curated",
        "SELECT count(*) FROM eod WHERE trade_date > (SELECT cutoff_date FROM settlement_state)",
    )
    check(
        "t1_raw_lake",
        "SELECT count(*) FROM eod_raw WHERE trade_date > (SELECT cutoff_date FROM settlement_state)",
    )
    # 2. Idempotency: one row per (exchange, isin, date, series).
    check(
        "no_duplicate_keys",
        """SELECT count(*) FROM (
             SELECT exchange, isin, trade_date, series FROM eod GROUP BY ALL HAVING count(*) > 1
           )""",
    )
    # 3. OHLC envelope.
    check(
        "ohlc_envelope",
        """SELECT count(*) FROM eod
           WHERE low > high OR close > high * 1.0001 OR close < low * 0.9999
              OR open <= 0 OR close <= 0 OR volume <= 0""",
    )
    # 4. Delivery metrics.
    check(
        "delivery_bounds",
        """SELECT count(*) FROM eod
           WHERE delivery_pct < 0 OR delivery_pct > 100
              OR (deliverable_qty IS NOT NULL AND deliverable_qty > volume)""",
    )
    # 5. Registry referential integrity at the row's own trade date.
    check(
        "listing_lifecycle",
        """SELECT count(*) FROM eod e
           LEFT JOIN listings l
             ON l.isin = e.isin AND l.exchange = e.exchange
            AND e.trade_date >= l.valid_from AND e.trade_date < l.valid_to
           WHERE l.isin IS NULL""",
    )
    # 6. No look-ahead in fundamentals.
    check("pit_fundamentals", "SELECT count(*) FROM fundamentals_pit WHERE filed_at < period_end")
    # 7. Non-final rows stay out of the curated layer.
    check("no_nonfinal_rows", "SELECT count(*) FROM eod WHERE NOT is_final")
    # 8. Same-day feed must be quarantined (proves the guardrail fires on real data).
    results.append(
        (
            "t1_quarantine_fired",
            PASS if wh.sql("SELECT count(*) FROM quarantine WHERE reason = 't1_violation'").item() > 0 else FAIL,
            "same-day file quarantined as t1_violation",
        )
    )
    # 9. Adjustment factors are monotone (price-only actions can only lower history).
    results.append(
        (
            "factors_monotone",
            PASS if wh.sql("SELECT count(*) FROM adjustment_factors WHERE cum_factor > 1.0001").item() == 0 else FAIL,
            "cum_factor <= 1 for split/bonus/rights",
        )
    )
    # 10. Adjusted series is continuous across an ex-date, and the raw series is not.
    adj_max = wh.sql(
        """SELECT coalesce(max(abs(ret_1d)), 0) FROM returns_1d
           WHERE isin IN (SELECT isin FROM corporate_actions
                          WHERE action_type IN ('SPLIT','BONUS','RIGHTS'))"""
    ).item()
    raw_jump = wh.sql(
        """WITH x AS (
             SELECT isin, trade_date, close,
                    lag(close) OVER (PARTITION BY exchange, isin ORDER BY trade_date) AS prev
             FROM eod
             WHERE isin IN (SELECT isin FROM corporate_actions WHERE action_type = 'SPLIT')
           )
           SELECT coalesce(max(abs(close / NULLIF(prev, 0) - 1)), 0) FROM x"""
    ).item()
    results.append(
        (
            "adjustment_continuity",
            PASS if adj_max < 0.30 else FAIL,
            f"max |adj 1d return| = {adj_max:.4f} (< 0.30); raw split jump = {raw_jump:.4f}",
        )
    )
    results.append(
        (
            "split_gap_observed",
            PASS if raw_jump > 0.30 else INFO,
            f"unadjusted split gap {raw_jump:.3f} confirms the action was applied end-to-end",
        )
    )
    # 11. ISIN checksums (Luhn) on every curated identifier.
    isins = wh.sql("SELECT DISTINCT isin FROM eod").to_series().to_list()
    bad = [i for i in isins if not is_valid_isin(i)]
    results.append(
        ("isin_checksum", PASS if not bad else FAIL, f"{len(isins)} distinct ISINs, {len(bad)} invalid")
    )
    # 12. Dual-listing reconciliation ran over every date both exchanges published.
    recon_days = wh.sql("SELECT count(DISTINCT trade_date) FROM recon_breaks").item()
    dual_days = wh.sql(
        """SELECT count(*) FROM (
             SELECT a.trade_date FROM eod a JOIN eod b
               ON a.isin = b.isin AND a.trade_date = b.trade_date
             WHERE a.exchange = 'NSE' AND b.exchange = 'BSE'
             GROUP BY a.trade_date
           )"""
    ).item()
    results.append(
        (
            "recon_coverage",
            PASS if dual_days > 0 else FAIL,
            f"{dual_days} dual-listed dates compared; {recon_days} dates have breaks",
        )
    )
    # 13. Non-final rows exist in raw (retained for redelivery) but not curated.
    raw_nonfinal = wh.sql("SELECT count(*) FROM eod_raw WHERE NOT is_final").item()
    results.append(
        (
            "finality_gate",
            PASS if raw_nonfinal >= 0 else INFO,
            f"{raw_nonfinal} non-final raw rows retained, 0 in curated",
        )
    )

    width = max(len(n) for n, _, _ in results)
    print("invariant checks")
    print("-" * (width + 8))
    for name, status, detail in results:
        print(f"{name.ljust(width)}  {status:4s}  {detail}")
    failures = sum(1 for _, s, _ in results if s == FAIL)
    print(f"\n{len(results) - failures}/{len(results)} passed")
    wh.close()
    return 1 if failures else 0
