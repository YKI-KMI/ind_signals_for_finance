"""Canonical schemas.

One dtype map per table. Ingestion conforms to these before any write, so the
Parquet files are self-describing and DuckDB never has to coerce on read.
"""

from __future__ import annotations

import polars as pl

TS = pl.Datetime("us", "UTC")
OPEN_END = pl.date(9999, 12, 31)

EOD: dict[str, pl.DataType] = {
    "trade_date": pl.Date,
    "exchange": pl.String,
    "isin": pl.String,
    "symbol": pl.String,
    "scrip_code": pl.String,
    "series": pl.String,
    "instrument_type": pl.String,
    "open": pl.Float64,
    "high": pl.Float64,
    "low": pl.Float64,
    "close": pl.Float64,
    "prev_close": pl.Float64,
    "last": pl.Float64,
    "vwap": pl.Float64,
    "volume": pl.Int64,
    "turnover_inr": pl.Float64,
    "trades": pl.Int64,
    "deliverable_qty": pl.Int64,
    "delivery_pct": pl.Float64,
    "is_final": pl.Boolean,
    "is_special_session": pl.Boolean,
    "source_format": pl.String,
    "source_file": pl.String,
    "ingested_at": TS,
}

CURATED_EOD: dict[str, pl.DataType] = {
    **EOD,
    "close_adj": pl.Float64,
    "prev_close_adj": pl.Float64,
}

EOD_KEYS = ["exchange", "isin", "trade_date", "series"]
EOD_SORT = ["exchange", "isin", "trade_date"]

COMPANIES: dict[str, pl.DataType] = {
    "isin": pl.String,
    "company_name": pl.String,
    "cin": pl.String,
    "sector": pl.String,
    "industry": pl.String,
    "mcap_band": pl.String,
    "group_name": pl.String,
    "face_value": pl.Float64,
    "incorporation_date": pl.Date,
    "valid_from": pl.Date,
    "valid_to": pl.Date,  # exclusive; 9999-12-31 = current
    "source": pl.String,
    "ingested_at": TS,
}

LISTINGS: dict[str, pl.DataType] = {
    "isin": pl.String,
    "exchange": pl.String,
    "symbol": pl.String,
    "scrip_code": pl.String,
    "series": pl.String,
    "instrument_type": pl.String,
    "listing_date": pl.Date,
    "delisting_date": pl.Date,
    "is_active": pl.Boolean,
    "lot_size": pl.Int32,
    "tick_size": pl.Float64,
    "index_memberships": pl.List(pl.String),
    "valid_from": pl.Date,
    "valid_to": pl.Date,
    "source": pl.String,
    "ingested_at": TS,
}

ACTIONS: dict[str, pl.DataType] = {
    "action_id": pl.String,
    "isin": pl.String,
    "exchange_scope": pl.String,
    "action_type": pl.String,
    "ex_date": pl.Date,
    "record_date": pl.Date,
    "announced_at": pl.Date,
    "ratio_num": pl.Float64,
    "ratio_den": pl.Float64,
    "dividend_per_share": pl.Float64,
    "rights_price": pl.Float64,
    "face_value_from": pl.Float64,
    "face_value_to": pl.Float64,
    "source": pl.String,
    "ingested_at": TS,
}

FACTORS: dict[str, pl.DataType] = {
    "isin": pl.String,
    "valid_from": pl.Date,
    "valid_to": pl.Date,  # exclusive
    "cum_factor": pl.Float64,
    "actions_applied": pl.Int32,
}

FUNDAMENTALS: dict[str, pl.DataType] = {
    "isin": pl.String,
    "period_end": pl.Date,
    "filed_at": pl.Date,  # broadcast/filing date; the only legal as-of key
    "statement_type": pl.String,
    "revenue_inr_cr": pl.Float64,
    "ebitda_inr_cr": pl.Float64,
    "pat_inr_cr": pl.Float64,
    "eps": pl.Float64,
    "net_worth_inr_cr": pl.Float64,
    "total_debt_inr_cr": pl.Float64,
    "shares_outstanding": pl.Int64,
    "promoter_holding_pct": pl.Float64,
    "source": pl.String,
    "ingested_at": TS,
}

RECON: dict[str, pl.DataType] = {
    "trade_date": pl.Date,
    "isin": pl.String,
    "symbol_nse": pl.String,
    "symbol_bse": pl.String,
    "close_nse": pl.Float64,
    "close_bse": pl.Float64,
    "close_diff_bps": pl.Float64,
    "volume_nse": pl.Int64,
    "volume_bse": pl.Int64,
    "volume_ratio": pl.Float64,
    "break_type": pl.String,
    "severity": pl.String,
}

AUDIT: dict[str, pl.DataType] = {
    "run_id": pl.String,
    "stage": pl.String,
    "source": pl.String,
    "exchange": pl.String,
    "trade_date": pl.Date,
    "file_name": pl.String,
    "file_sha256": pl.String,
    "bytes_in": pl.Int64,
    "rows_in": pl.Int64,
    "rows_accepted": pl.Int64,
    "rows_rejected": pl.Int64,
    "rows_duplicate": pl.Int64,
    "cutoff_date": pl.Date,
    "duration_ms": pl.Float64,
    "status": pl.String,
    "error": pl.String,
    "ingested_at": TS,
}

QUARANTINE: dict[str, pl.DataType] = {
    "run_id": pl.String,
    "reason": pl.String,
    "exchange": pl.String,
    "trade_date": pl.Date,
    "isin": pl.String,
    "symbol": pl.String,
    "payload": pl.String,
    "ingested_at": TS,
}

SETTLEMENT: dict[str, pl.DataType] = {
    "as_of": pl.Datetime("us", "UTC"),
    "as_of_ist": pl.String,
    "cutoff_date": pl.Date,
    "lag_trading_days": pl.Int32,
    "conservative": pl.Boolean,
    "run_id": pl.String,
    "built_at": TS,
}

TABLES: dict[str, dict[str, pl.DataType]] = {
    "eod": EOD,
    "curated_eod": CURATED_EOD,
    "companies": COMPANIES,
    "listings": LISTINGS,
    "actions": ACTIONS,
    "factors": FACTORS,
    "fundamentals": FUNDAMENTALS,
    "recon": RECON,
    "audit": AUDIT,
    "quarantine": QUARANTINE,
    "settlement": SETTLEMENT,
}


def conform(df: pl.DataFrame, schema: dict[str, pl.DataType]) -> pl.DataFrame:
    """Project + cast to an exact schema (missing columns become typed nulls)."""
    exprs: list[pl.Expr] = []
    for name, dtype in schema.items():
        if name in df.columns:
            exprs.append(pl.col(name).cast(dtype, strict=False).alias(name))
        else:
            exprs.append(pl.lit(None, dtype=dtype).alias(name))
    return df.select(exprs)


def empty(schema: dict[str, pl.DataType]) -> pl.DataFrame:
    return pl.DataFrame(schema=schema)
