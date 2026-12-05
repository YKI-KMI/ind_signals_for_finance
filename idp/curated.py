"""Curated transforms: T+1 gate, registry joins, reconciliation, adjustments, quality."""

from __future__ import annotations

from datetime import date

import polars as pl

from . import schemas

OPEN_END = date(9999, 12, 31)
FACTOR_EPOCH = date(1900, 1, 1)


# ------------------------------------------------------------------ EOD curation
def build_eod(
    raw: pl.DataFrame,
    listings: pl.DataFrame,
    sessions: pl.DataFrame,
    cutoff: date,
) -> tuple[pl.DataFrame, dict]:
    """Apply the T+1 gate + finality + listing lifecycle, then conform."""
    stats = {"rows_in": raw.height}
    if raw.height == 0:
        return schemas.empty(schemas.EOD), stats

    df = raw.filter(pl.col("trade_date") <= pl.lit(cutoff, dtype=pl.Date))
    stats["dropped_t1"] = raw.height - df.height
    before_final = df.height
    df = df.filter(pl.col("is_final").fill_null(False))
    stats["dropped_not_final"] = before_final - df.height
    final_rows = df.height
    df = df.unique(subset=schemas.EOD_KEYS, keep="last", maintain_order=False)
    stats["duplicates"] = final_rows - df.height

    # a trade date must be a real session for that exchange
    sess = sessions.filter(pl.col("is_trading_day")).select(
        pl.col("date").alias("trade_date"),
        "exchange",
        pl.col("session_type"),
    )
    before = df.height
    df = df.join(sess, on=["trade_date", "exchange"], how="inner")
    stats["dropped_non_session"] = before - df.height
    df = df.with_columns(
        (pl.col("session_type") == "MUHURAT").alias("is_special_session")
    ).drop("session_type")

    # listing lifecycle: the ISIN must be listed on that exchange on that date
    live = listings.select(
        "isin",
        "exchange",
        "symbol",
        "scrip_code",
        "series",
        "instrument_type",
        pl.col("valid_from").alias("_lf"),
        pl.col("valid_to").alias("_lt"),
    )
    before = df.height
    df = df.join(live, on=["isin", "exchange"], how="left", suffix="_reg").with_columns(
        pl.coalesce([pl.col("symbol"), pl.col("symbol_reg")]).alias("symbol"),
        pl.coalesce([pl.col("scrip_code"), pl.col("scrip_code_reg")]).alias("scrip_code"),
        pl.coalesce([pl.col("series"), pl.col("series_reg")]).alias("series"),
        pl.coalesce([pl.col("instrument_type"), pl.col("instrument_type_reg")]).alias("instrument_type"),
    )
    df = df.filter(
        pl.col("_lf").is_not_null()
        & (pl.col("_lf") <= pl.col("trade_date"))
        & (pl.col("trade_date") < pl.col("_lt"))
    ).drop(["_lf", "_lt", "symbol_reg", "scrip_code_reg", "series_reg", "instrument_type_reg"])
    stats["dropped_unlisted"] = before - df.height

    df = df.select(list(schemas.EOD.keys()))
    stats["rows_out"] = df.height
    return schemas.conform(df, schemas.EOD), stats


# ------------------------------------------------------------------ recon
def dual_listed_pairs(listings: pl.DataFrame, dates: pl.DataFrame) -> pl.DataFrame:
    """(isin, date) pairs that are listed on BOTH NSE and BSE on that date."""
    if listings.height == 0 or dates.height == 0:
        return pl.DataFrame(schema={"isin": pl.String, "trade_date": pl.Date})
    per = listings.filter(pl.col("exchange").is_in(["NSE", "BSE"])).join(
        dates.unique(), how="cross"
    )
    per = per.filter(
        (pl.col("valid_from") <= pl.col("trade_date")) & (pl.col("trade_date") < pl.col("valid_to"))
    )
    return (
        per.group_by(["isin", "trade_date"])
        .agg(pl.col("exchange").n_unique().alias("n"))
        .filter(pl.col("n") == 2)
        .select("isin", "trade_date")
    )


def reconcile(
    eod: pl.DataFrame,
    listings: pl.DataFrame | None = None,
    close_tolerance_bps: float = 50.0,
) -> pl.DataFrame:
    """ISIN-keyed NSE vs BSE cross-check, restricted to genuinely dual-listed names.

    Single-venue listings (BSE-only small caps, MSEI SME names) must never raise a
    MISSING_* break, otherwise the exception list drowns in false positives.
    """
    if eod.height == 0:
        return schemas.empty(schemas.RECON)
    cols = ["isin", "trade_date", "symbol", "close", "volume"]
    nse = eod.filter(pl.col("exchange") == "NSE").select(cols)
    bse = eod.filter(pl.col("exchange") == "BSE").select(cols)
    if nse.height == 0 or bse.height == 0:
        return schemas.empty(schemas.RECON)
    if listings is not None and listings.height:
        expected = dual_listed_pairs(listings, eod.select("trade_date"))
        j = (
            expected.join(nse, on=["isin", "trade_date"], how="left")
            .join(bse, on=["isin", "trade_date"], how="left", suffix="_bse")
        )
    else:
        j = nse.join(bse, on=["isin", "trade_date"], how="full", coalesce=True, suffix="_bse")
    j = j.rename({"symbol": "symbol_nse", "close": "close_nse", "volume": "volume_nse"})
    j = j.with_columns(
        ((pl.col("close_bse") / pl.col("close_nse") - 1.0) * 10_000).alias("close_diff_bps"),
        (pl.col("volume_bse") / pl.col("volume_nse")).alias("volume_ratio"),
    )
    j = j.with_columns(
        pl.col("close_bse").is_null().alias("_miss_bse"),
        pl.col("close_nse").is_null().alias("_miss_nse"),
    )
    j = j.with_columns(
        pl.when(pl.col("_miss_bse"))
        .then(pl.lit("MISSING_BSE"))
        .when(pl.col("_miss_nse"))
        .then(pl.lit("MISSING_NSE"))
        .when(pl.col("close_diff_bps").abs() > close_tolerance_bps)
        .then(pl.lit("CLOSE_MISMATCH"))
        .when(
            (pl.col("volume_ratio") > 25.0)
            | (pl.col("volume_ratio") < 1 / 25.0)
        )
        .then(pl.lit("VOLUME_OUTLIER"))
        .otherwise(pl.lit(None, dtype=pl.String))
        .alias("break_type")
    )
    breaks = j.filter(pl.col("break_type").is_not_null())
    breaks = breaks.with_columns(
        pl.when(pl.col("break_type").is_in(["MISSING_BSE", "MISSING_NSE"]))
        .then(pl.lit("HIGH"))
        .when(pl.col("close_diff_bps").abs() > 100)
        .then(pl.lit("HIGH"))
        .when(pl.col("break_type") == "CLOSE_MISMATCH")
        .then(pl.lit("MEDIUM"))
        .otherwise(pl.lit("LOW"))
        .alias("severity")
    )
    out = breaks.select(
        "trade_date",
        "isin",
        "symbol_nse",
        "symbol_bse",
        "close_nse",
        "close_bse",
        "close_diff_bps",
        "volume_nse",
        "volume_bse",
        "volume_ratio",
        "break_type",
        "severity",
    ).sort(["trade_date", "severity", "isin"])
    return schemas.conform(out, schemas.RECON)


# ------------------------------------------------------------------ adjustments
def action_steps(
    actions: pl.DataFrame,
    curated_eod: pl.DataFrame,
    include_dividends: bool = False,
) -> pl.DataFrame:
    """Convert corporate actions into a price multiplier per action.

    SPLIT 1:2  -> 0.5        (1 share becomes 2)
    BONUS 1:1  -> 0.5        (1 new share for every 1 held)
    RIGHTS 1:4 -> TERP/P     (theoretical ex-rights factor)
    DIVIDEND   -> (P-D)/P    (only when total-return adjustment is requested)
    """
    if actions.height == 0:
        return pl.DataFrame(schema={"isin": pl.String, "ex_date": pl.Date, "step": pl.Float64})

    a = actions.sort(["isin", "ex_date"]).with_columns(
        (pl.col("ex_date") - pl.duration(days=1)).alias("_lookup")
    )
    closes = (
        curated_eod.select("isin", "trade_date", pl.col("close").alias("_prev_close"))
        .sort(["isin", "trade_date"])
    )
    a = a.join_asof(
        closes,
        left_on="_lookup",
        right_on="trade_date",
        by="isin",
        strategy="backward",
        check_sortedness=False,
    ).drop(["_lookup", "trade_date"], strict=False)

    split = pl.col("ratio_num") / pl.col("ratio_den")  # 1 old : 2 new -> 0.5
    bonus = pl.col("ratio_den") / (pl.col("ratio_num") + pl.col("ratio_den"))
    rights = (
        (
            pl.col("ratio_den") * pl.col("_prev_close")
            + pl.col("ratio_num") * pl.col("rights_price")
        )
        / (pl.col("ratio_den") + pl.col("ratio_num"))
    ) / pl.col("_prev_close")
    dividend = (pl.col("_prev_close") - pl.col("dividend_per_share")) / pl.col("_prev_close")

    a = a.with_columns(
        pl.when(pl.col("action_type") == "SPLIT")
        .then(split)
        .when(pl.col("action_type") == "BONUS")
        .then(bonus)
        .when(pl.col("action_type") == "RIGHTS")
        .then(rights)
        .when(pl.col("action_type") == "DIVIDEND")
        .then(dividend if include_dividends else pl.lit(1.0))
        .otherwise(pl.lit(1.0))
        .alias("step")
    )
    # a step that cannot be computed falls back to 1.0 (flagged in the action row)
    return a.select("isin", "ex_date", "action_type", "step").with_columns(
        pl.col("step").fill_null(1.0).clip(0.0001, 1_000_000.0)
    )


def factor_segments(steps: pl.DataFrame) -> pl.DataFrame:
    """Piecewise-constant cumulative factors, valid_to exclusive.

    For a trade date t, close_adj = close * cum_factor(t), where cum_factor is the
    product of every action step whose ex_date is after t. Rows are immutable
    history: a new action appends one segment instead of rewriting prices.
    """
    if steps.height == 0:
        return schemas.empty(schemas.FACTORS)
    rows: list[dict] = []
    for (isin,), g in steps.group_by(["isin"], maintain_order=True):
        g = g.sort("ex_date")
        exs = g["ex_date"].to_list()
        vals = g["step"].to_list()
        k = len(vals)
        suffix = [1.0] * (k + 1)
        for i in range(k - 1, -1, -1):
            suffix[i] = suffix[i + 1] * vals[i]
        rows.append(
            {
                "isin": isin,
                "valid_from": FACTOR_EPOCH,
                "valid_to": exs[0],
                "cum_factor": round(suffix[0], 10),
                "actions_applied": k,
            }
        )
        for i, ex in enumerate(exs):
            rows.append(
                {
                    "isin": isin,
                    "valid_from": ex,
                    "valid_to": exs[i + 1] if i + 1 < k else OPEN_END,
                    "cum_factor": round(suffix[i + 1], 10),
                    "actions_applied": k - i - 1,
                }
            )
    return schemas.conform(pl.DataFrame(rows), schemas.FACTORS).sort(["isin", "valid_from"])


def add_adjusted_prices(eod: pl.DataFrame, factors: pl.DataFrame) -> pl.DataFrame:
    """Materialized adjusted close for a month partition (serve layer slices it)."""
    if eod.height == 0:
        return eod.with_columns(
            pl.lit(None, dtype=pl.Float64).alias("close_adj"),
            pl.lit(None, dtype=pl.Float64).alias("prev_close_adj"),
        )
    f = factors.select("isin", pl.col("valid_from").alias("_vf"), pl.col("cum_factor"))
    out = (
        eod.sort(["isin", "trade_date"])
        .join_asof(
            f, left_on="trade_date", right_on="_vf", by="isin", strategy="backward", check_sortedness=False
        )
        .with_columns(
            (pl.col("close") * pl.col("cum_factor").fill_null(1.0)).round(4).alias("close_adj"),
            (pl.col("prev_close") * pl.col("cum_factor").fill_null(1.0)).round(4).alias("prev_close_adj"),
        )
        .drop(["_vf", "cum_factor"], strict=False)
    )
    return out


# ------------------------------------------------------------------ quality
def quality_report(eod: pl.DataFrame) -> pl.DataFrame:
    if eod.height == 0:
        return pl.DataFrame(
            schema={
                "trade_date": pl.Date,
                "exchange": pl.String,
                "rows": pl.Int64,
                "isins": pl.Int64,
                "turnover_inr": pl.Float64,
                "delivery_coverage_pct": pl.Float64,
                "zero_turnover_rows": pl.Int64,
            }
        )
    return (
        eod.group_by(["trade_date", "exchange"])
        .agg(
            pl.len().alias("rows"),
            pl.col("isin").n_unique().alias("isins"),
            pl.col("turnover_inr").sum().alias("turnover_inr"),
            (pl.col("delivery_pct").is_not_null().sum() * 100.0 / pl.len()).alias("delivery_coverage_pct"),
            (pl.col("turnover_inr") <= 0).sum().alias("zero_turnover_rows"),
        )
        .sort(["trade_date", "exchange"])
    )
