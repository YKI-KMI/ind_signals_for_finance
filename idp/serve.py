"""DuckDB serving layer over the Parquet lake (in-process, zero-copy, no server)."""

from __future__ import annotations

import time

import polars as pl

from .config import PATHS, Paths


class Warehouse:
    def __init__(
        self,
        paths: Paths = PATHS,
        threads: int | None = None,
        memory_limit: str = "4GB",
    ):
        import duckdb

        if not (paths.lake_curated / "eod_equity").exists():
            raise RuntimeError("no curated data — run `python -m idp run` first")
        self.paths = paths
        self.con = duckdb.connect(database=":memory:")
        self.con.execute(f"SET threads = {int(threads or 8)}")
        self.con.execute(f"SET memory_limit = '{memory_limit}'")
        self.con.execute("SET preserve_insertion_order = false")
        self.con.execute("SET enable_object_cache = true")
        self.con.execute("SET perfect_ht_threshold = 0")
        self._install_views()

    def _install_views(self) -> None:
        script = (self.paths.sql / "views.sql").read_text(encoding="utf-8")
        script = script.replace("{{lake}}", self.paths.lake.as_posix())
        for stmt in (s.strip() for s in script.split(";")):
            if stmt:
                self.con.execute(stmt)

    def sql(self, query: str, params: list | None = None) -> pl.DataFrame:
        return self.con.execute(query, params).pl()

    def query(self, name: str) -> pl.DataFrame:
        if name not in QUERIES:
            raise KeyError(f"unknown query {name!r}; choose from {', '.join(QUERIES)}")
        return self.sql(QUERIES[name])

    def timed(self, query: str, repeat: int = 3) -> tuple[pl.DataFrame, float]:
        best = float("inf")
        df = None
        for _ in range(repeat):
            t0 = time.perf_counter()
            df = self.sql(query)
            best = min(best, (time.perf_counter() - t0) * 1000)
        return df, round(best, 1)

    def close(self) -> None:
        self.con.close()


QUERIES: dict[str, str] = {
    # ---------------------------------------------------------------- status
    "status": """
        SELECT s.as_of_ist, s.cutoff_date, s.lag_trading_days,
               (SELECT count(*) FROM eod)                AS curated_rows,
               (SELECT min(trade_date) FROM eod)         AS first_date,
               (SELECT max(trade_date) FROM eod)         AS last_date,
               (SELECT count(*) FROM eod_raw)            AS raw_rows,
               (SELECT count(*) FROM quarantine)         AS quarantined_rows
        FROM settlement_state s
    """,
    # ---------------------------------------------------------------- breadth
    "breadth": """
        WITH d AS (SELECT max(trade_date) AS dt FROM eod)
        SELECT e.exchange,
               count(*)                                                          AS rows,
               count(DISTINCT e.isin)                                            AS isins,
               round(sum(e.turnover_inr) / 1e7, 1)                               AS turnover_cr,
               round(100.0 * count(*) FILTER (WHERE e.close > e.prev_close)
                     / NULLIF(count(*), 0), 1)                                    AS adv_pct,
               round(median(e.delivery_pct), 2)                                   AS med_delivery_pct
        FROM eod e, d
        WHERE e.trade_date = d.dt
        GROUP BY e.exchange
        ORDER BY e.exchange
    """,
    # ---------------------------------------------------------------- delivery
    "delivery_leaders": """
        WITH d AS (SELECT max(trade_date) AS dt FROM eod)
        SELECT e.symbol, c.company_name, c.sector, e.exchange,
               round(e.close, 2)                       AS close,
               round(e.turnover_inr / 1e7, 2)          AS turnover_cr,
               round(e.delivery_pct, 2)                AS delivery_pct
        FROM eod e
        JOIN d ON e.trade_date = d.dt
        LEFT JOIN company_asof((SELECT max(trade_date) FROM eod)) c ON c.isin = e.isin
        WHERE e.delivery_pct IS NOT NULL AND e.turnover_inr > 0
        ORDER BY e.delivery_pct DESC, turnover_cr DESC
        LIMIT 10
    """,
    # ---------------------------------------------------------------- history
    "issuer_history": """
        SELECT e.trade_date, e.exchange, e.close, e.close_adj,
               round(100 * (e.close_adj
                     / NULLIF(lag(e.close_adj) OVER (PARTITION BY e.exchange ORDER BY e.trade_date), 0)
                     - 1), 2)                           AS ret_pct,
               e.volume, e.delivery_pct
        FROM eod e
        WHERE e.isin = (SELECT isin FROM eod WHERE symbol = 'ARJNPET'
                        ORDER BY trade_date DESC LIMIT 1)
        ORDER BY e.exchange, e.trade_date
    """,
    # ---------------------------------------------------------------- recon
    "dual_listing": """
        SELECT r.trade_date, r.isin, r.symbol_nse, r.symbol_bse, r.close_nse, r.close_bse,
               round(r.close_diff_bps, 1) AS diff_bps, r.break_type, r.severity
        FROM recon_breaks r
        ORDER BY r.trade_date DESC, abs(r.close_diff_bps) DESC NULLS LAST
        LIMIT 15
    """,
    "recon_summary": """
        SELECT break_type, severity, count(*) AS breaks,
               count(DISTINCT trade_date) AS days, count(DISTINCT isin) AS isins
        FROM recon_breaks
        GROUP BY break_type, severity
        ORDER BY breaks DESC
    """,
    # ---------------------------------------------------------------- actions
    "actions": """
        SELECT a.isin, c.company_name, a.action_type, a.ex_date,
               a.ratio_num, a.ratio_den, a.dividend_per_share,
               (SELECT f.cum_factor FROM adjustment_factors f
                 WHERE f.isin = a.isin
                   AND (a.ex_date - 1) >= f.valid_from
                   AND (a.ex_date - 1) < f.valid_to) AS factor_before_ex
        FROM corporate_actions a
        LEFT JOIN companies c ON c.isin = a.isin
        ORDER BY a.ex_date
    """,
    # ---------------------------------------------------------------- PIT
    "pit_fundamentals": """
        WITH latest AS (
            SELECT *, row_number() OVER (PARTITION BY isin ORDER BY period_end DESC, filed_at DESC) AS rn
            FROM fundamentals_asof((SELECT max(trade_date) FROM eod))
        )
        SELECT l.isin, c.company_name, l.period_end, l.filed_at,
               round(l.revenue_inr_cr, 0) AS revenue_cr,
               round(l.pat_inr_cr, 0)     AS pat_cr,
               round(100 * l.pat_inr_cr / NULLIF(l.revenue_inr_cr, 0), 1) AS net_margin_pct
        FROM latest l
        LEFT JOIN companies c ON c.isin = l.isin
        WHERE l.rn = 1
        ORDER BY l.revenue_inr_cr DESC
    """,
    "screen": """
        WITH d AS (SELECT max(trade_date) AS dt FROM eod),
             f AS (
                SELECT * FROM fundamentals_asof((SELECT max(trade_date) FROM eod))
                QUALIFY row_number() OVER (PARTITION BY isin ORDER BY period_end DESC, filed_at DESC) = 1
             )
        SELECT e.symbol, c.company_name, c.sector, round(e.close, 2) AS close,
               round(f.revenue_inr_cr, 0) AS revenue_cr,
               round(100 * f.pat_inr_cr / NULLIF(f.revenue_inr_cr, 0), 1) AS net_margin_pct,
               f.filed_at
        FROM eod e
        JOIN d ON e.trade_date = d.dt AND e.exchange = 'NSE'
        LEFT JOIN company_asof((SELECT max(trade_date) FROM eod)) c ON c.isin = e.isin
        LEFT JOIN f ON f.isin = e.isin
        ORDER BY f.revenue_inr_cr DESC NULLS LAST
    """,
    # ---------------------------------------------------------------- ops
    "lineage": """
        SELECT stage, status, count(*) AS files, sum(rows_in) AS rows_in,
               sum(rows_accepted) AS accepted, sum(rows_rejected) AS rejected,
               round(sum(duration_ms), 0) AS total_ms
        FROM ingest_log
        GROUP BY stage, status
        ORDER BY stage, status
    """,
    "quarantine": """
        SELECT reason, exchange, count(*) AS rows
        FROM quarantine
        GROUP BY reason, exchange
        ORDER BY rows DESC
    """,
    "quality": """
        SELECT * FROM eod_quality
        ORDER BY trade_date DESC, exchange
        LIMIT 12
    """,
    "calendar_check": """
        SELECT date, exchange, session_type, holiday_name
        FROM trading_calendar
        WHERE NOT is_trading_day
        ORDER BY date
        LIMIT 15
    """,
}
