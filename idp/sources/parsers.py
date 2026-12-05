"""Vectorized bhavcopy parsing for the formats Indian exchanges actually publish.

Formats handled (alias-driven, so minor header drift does not need code):
  * NSE UDiFF  `BhavCopy_NSE_CM_...`            (TradDt/TckrSymb/ClsPric/...)
  * NSE legacy `sec_bhavdata_full_DDMMYYYY.csv`  (SYMBOL/SERIES/DELIV_QTY/...)
  * BSE legacy `BhavCopy_BSE_CM_...`             (SC_CODE/SC_GROUP/NET_TURNOV, date in filename)
  * BSE/MSEI UDiFF variants                      (incl. DelivQty/DelivPer)

Everything is read as Utf8 by Polars' Rust CSV reader, normalized with column
expressions (no Python row loop), then split into accepted / rejected frames.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

import polars as pl

from ..calendar import is_valid_isin
from ..config import EQUITY_INSTRUMENT_TYPES, EQUITY_SERIES

DATE_FORMATS = ("%Y-%m-%d", "%d-%b-%Y", "%d-%m-%Y", "%Y%m%d", "%d/%m/%Y")

TRADE_DATE = ("TRADDT", "DATE1", "DATE", "TRADE_DATE", "DT", "BIZDT")
SYMBOL = ("TCKRSYMB", "SYMBOL", "SYMB", "TICKER")
ISIN = ("ISIN", "ISIN_CODE", "ISINCODE")
SERIES = ("SCTYSRS", "SERIES", "SC_GROUP", "SCGROUP")
SCRIP_CODE = ("FININSTRMID", "SC_CODE", "SCCODE", "SECURITY_CODE")
INSTRUMENT = ("FININSTRMTP", "INSTRUMENT_TYPE", "SC_TYPE", "SCTYPE")
OPEN = ("OPNPRIC", "OPEN_PRICE", "OPEN")
HIGH = ("HGHPRIC", "HGHPRI", "HIGH_PRICE", "HIGH")
LOW = ("LWPRIC", "LOW_PRICE", "LOW")
CLOSE = ("CLSPRIC", "CLOSE_PRICE", "CLOSE")
PREV_CLOSE = ("PRVSCLGPRIC", "PREV_CLOSE", "PREVCLOSE", "PREV_CLOSING_PRICE")
LAST = ("LASTPRIC", "LAST_PRICE", "LAST")
VWAP = ("AVG_PRICE", "AVGPRICE", "VWAP")
VOLUME = ("TTLTRADGVOL", "TTL_TRD_QNTY", "NO_OF_SHRS", "VOLUME", "TOTAL_TRADED_QUANTITY")
TURNOVER = ("TTLTRFVAL", "TURNOVER_LTRS", "NET_TURNOV", "TURNOVER")
TRADES = ("TTLNBOTXSEXCTD", "NO_OF_TRADES", "NO_TRADES", "TRADES")
DELIV_QTY = ("DELIV_QTY", "DELIVQTY", "DELIVERY_QTY")
DELIV_PCT = ("DELIV_PER", "DELIVPER", "DELIVERY_PCT")
NAME = ("FININSTRMNM", "SC_NAME", "SCNAME", "COMPANY_NAME")

_UNIT_MULTIPLIER = {"TURNOVER_LTRS": 1e5}  # NSE legacy reports turnover in lakhs


@dataclass
class ParseResult:
    accepted: pl.DataFrame
    rejected: pl.DataFrame
    rows_in: int
    source_format: str
    pending: bool = False
    trade_dates: list[date] = field(default_factory=list)


def detect_format(columns: list[str]) -> str:
    cols = {c.strip().upper().replace(" ", "_").lstrip("\ufeff") for c in columns}
    if {"TCKRSYMB", "SGMT"} & cols or "FININSTRMTP" in cols:
        if "SRC" in cols and "MSEI" in cols:
            return "msei_udiff"
        return "nse_udiff"
    if "SC_CODE" in cols:
        return "bse_legacy"
    if "SYMBOL" in cols and ({"SERIES"} & cols):
        return "nse_legacy"
    return "generic"


def _rename_columns(df: pl.DataFrame) -> pl.DataFrame:
    rename = {}
    seen: set[str] = set()
    for c in df.columns:
        n = c.strip().lstrip("\ufeff").upper().replace(" ", "_").replace("-", "_")
        if n in seen:
            n = f"{n}_{len(seen)}"
        seen.add(n)
        rename[c] = n
    return df.rename(rename)


def _txt(df: pl.DataFrame, names: tuple[str, ...]) -> pl.Expr:
    exprs = [pl.col(n) for n in names if n in df.columns]
    if not exprs:
        return pl.lit(None, dtype=pl.String)
    return pl.coalesce(exprs).cast(pl.String).str.strip_chars()


def _num(df: pl.DataFrame, names: tuple[str, ...]) -> pl.Expr:
    return (
        _txt(df, names)
        .str.replace_all(",", "")
        .str.replace_all(" ", "")
        .cast(pl.Float64, strict=False)
    )


def _date_from_filename(path: Path) -> date | None:
    m = re.search(r"(20\d{2})[-_]?(\d{2})[-_]?(\d{2})", path.stem)
    if not m:
        return None
    y, mo, d = (int(x) for x in m.groups())
    try:
        return date(y, mo, d)
    except ValueError:
        return None


def _trade_date_expr(df: pl.DataFrame) -> pl.Expr:
    raw = _txt(df, TRADE_DATE)
    coerced = pl.coalesce(
        [raw.str.strptime(pl.Date, fmt, strict=False) for fmt in DATE_FORMATS]
    )
    return coerced


def parse_bhavcopy(
    path: Path,
    exchange: str,
    listings: pl.DataFrame | None = None,
    run_id: str = "manual",
    ingested_at=None,
) -> ParseResult:
    from ..lake import now_utc

    ingested_at = ingested_at or now_utc()
    raw = pl.read_csv(
        path,
        infer_schema_length=0,
        has_header=True,
        truncate_ragged_lines=True,
        ignore_errors=True,
        null_values=["", " ", "NA", "N/A", "-"],
    )
    if raw.height == 0:
        return ParseResult(pl.DataFrame(), pl.DataFrame(), 0, "empty")
    raw = _rename_columns(raw)
    fmt = detect_format(raw.columns)
    if exchange == "BSE" and fmt == "nse_udiff":
        fmt = "bse_udiff"
    if exchange == "MSEI":
        fmt = "msei_udiff"

    date_expr = _trade_date_expr(raw)
    if date_expr is None or all(c not in raw.columns for c in TRADE_DATE):
        fallback = _date_from_filename(path)
        date_expr = pl.lit(fallback, dtype=pl.Date)

    turnover = _num(raw, TURNOVER)
    mult = 1.0
    for alias, factor in _UNIT_MULTIPLIER.items():
        if alias in raw.columns:
            mult = factor
    if mult != 1.0:
        turnover = turnover * mult

    has_delivery_cols = any(c in raw.columns for c in DELIV_QTY + DELIV_PCT)
    delivery_qty = _num(raw, DELIV_QTY)
    delivery_pct = _num(raw, DELIV_PCT)

    norm = raw.select(
        [
            date_expr.alias("trade_date"),
            pl.lit(exchange, dtype=pl.String).alias("exchange"),
            _txt(raw, ISIN).str.to_uppercase().alias("isin"),
            _txt(raw, SYMBOL).str.to_uppercase().alias("symbol"),
            _txt(raw, SCRIP_CODE).alias("scrip_code"),
            _txt(raw, SERIES).str.to_uppercase().alias("series"),
            _txt(raw, INSTRUMENT).alias("instrument_type"),
            _num(raw, OPEN).alias("open"),
            _num(raw, HIGH).alias("high"),
            _num(raw, LOW).alias("low"),
            _num(raw, CLOSE).alias("close"),
            _num(raw, PREV_CLOSE).alias("prev_close"),
            _num(raw, LAST).alias("last"),
            _num(raw, VWAP).alias("vwap"),
            _num(raw, VOLUME).cast(pl.Int64, strict=False).alias("volume"),
            turnover.alias("turnover_inr"),
            _num(raw, TRADES).cast(pl.Int64, strict=False).alias("trades"),
            delivery_qty.cast(pl.Int64, strict=False).alias("deliverable_qty"),
            delivery_pct.alias("delivery_pct"),
        ]
    )

    pending = bool(has_delivery_cols) and delivery_ptr_all_null(raw)
    norm = norm.with_columns(
        pl.lit(pending).alias("_pending"),
    )

    # Enrich from the registry in both directions: BSE legacy has no symbol,
    # NSE legacy sec_bhavdata_full has no ISIN — the master closes both gaps.
    if listings is not None and listings.height:
        ref = listings.filter(pl.col("exchange") == exchange).select(
            "isin", "symbol", "scrip_code", "series"
        )
        by_isin = ref.unique(subset=["isin"], keep="last")
        norm = norm.join(by_isin, on="isin", how="left", suffix="_ref").with_columns(
            pl.coalesce([pl.col("symbol"), pl.col("symbol_ref")]).alias("symbol"),
            pl.coalesce([pl.col("scrip_code"), pl.col("scrip_code_ref")]).alias("scrip_code"),
            pl.coalesce([pl.col("series"), pl.col("series_ref")]).alias("series"),
        ).drop(["symbol_ref", "scrip_code_ref", "series_ref"])
        by_symbol = ref.unique(subset=["symbol"], keep="last").select(
            "symbol", pl.col("isin").alias("isin_ref")
        )
        norm = norm.join(by_symbol, on="symbol", how="left").with_columns(
            pl.coalesce([pl.col("isin"), pl.col("isin_ref")]).alias("isin")
        ).drop("isin_ref")
        mapped = norm["isin"].is_not_null() & norm["symbol"].is_not_null()
    else:
        mapped = norm["isin"].is_not_null() & norm["symbol"].is_not_null()

    # derived delivery metrics (some feeds give qty only, some pct only)
    norm = norm.with_columns(
        pl.when(pl.col("delivery_pct").is_null() & pl.col("deliverable_qty").is_not_null() & (pl.col("volume") > 0))
        .then(pl.col("deliverable_qty") * 100.0 / pl.col("volume"))
        .otherwise(pl.col("delivery_pct"))
        .alias("delivery_pct")
    )
    norm = norm.with_columns(
        pl.when(pl.col("deliverable_qty").is_null() & pl.col("delivery_pct").is_not_null())
        .then((pl.col("volume") * pl.col("delivery_pct") / 100).cast(pl.Int64))
        .otherwise(pl.col("deliverable_qty"))
        .alias("deliverable_qty"),
        pl.when(pl.col("vwap").is_null() & (pl.col("volume") > 0))
        .then(pl.col("turnover_inr") / pl.col("volume"))
        .otherwise(pl.col("vwap"))
        .alias("vwap"),
        pl.when(pl.col("instrument_type").is_null())
        .then(pl.lit("EQUITY"))
        .otherwise(pl.col("instrument_type").str.to_uppercase())
        .alias("instrument_type"),
    )
    if fmt in ("nse_legacy", "bse_legacy", "generic"):
        # legacy feeds use exchange group codes (BSE SC_TYPE=C), not instrument types
        norm = norm.with_columns(
            pl.when(pl.col("symbol").str.to_uppercase().str.contains("ETF"))
            .then(pl.lit("ETF"))
            .otherwise(pl.lit("EQUITY"))
            .alias("instrument_type")
        )
    else:
        norm = norm.with_columns(
            pl.when(pl.col("instrument_type").is_in(["STK", "EQ", "EQTY"]))
            .then(pl.lit("EQUITY"))
            .otherwise(pl.col("instrument_type"))
            .alias("instrument_type")
        )

    allowed_series = EQUITY_SERIES.get(exchange, set())
    valid_isin_set = {i for i in norm["isin"].unique().to_list() if i and is_valid_isin(i)}

    reason = (
        pl.when(pl.col("trade_date").is_null())
        .then(pl.lit("missing_trade_date"))
        .when(pl.col("isin").is_null() | ~pl.col("isin").is_in(sorted(valid_isin_set)))
        .then(pl.lit("invalid_isin"))
        .when(~pl.col("series").fill_null("").is_in(sorted(allowed_series)))
        .then(pl.lit("series_not_equity"))
        .when(~pl.col("instrument_type").is_in(sorted(EQUITY_INSTRUMENT_TYPES)))
        .then(pl.lit("not_equity_instrument"))
        .when(pl.col("close").is_null() | (pl.col("close") <= 0))
        .then(pl.lit("bad_close"))
        .when(pl.col("volume").is_null() | (pl.col("volume") <= 0))
        .then(pl.lit("non_positive_volume"))
        .when(
            pl.col("low").is_null()
            | pl.col("high").is_null()
            | (pl.col("low") > pl.col("high"))
            | (pl.col("close") > pl.col("high") * 1.0001)
            | (pl.col("close") < pl.col("low") * 0.9999)
        )
        .then(pl.lit("bad_ohlc"))
        .when(~mapped)
        .then(pl.lit("unmapped_listing"))
        .otherwise(pl.lit(None, dtype=pl.String))
    )

    scored = norm.with_columns(reason.alias("_reason"))
    accepted = scored.filter(pl.col("_reason").is_null()).drop("_pending", "_reason")
    rejected = scored.filter(pl.col("_reason").is_not_null()).select(
        pl.col("_reason").alias("reason"),
        pl.col("exchange"),
        pl.col("trade_date"),
        pl.col("isin"),
        pl.col("symbol"),
    )
    accepted = accepted.with_columns(
        pl.lit(fmt).alias("source_format"),
        pl.lit(path.name).alias("source_file"),
        pl.lit(ingested_at).cast(pl.Datetime("us", "UTC")).alias("ingested_at"),
        pl.lit(not pending).alias("is_final"),
        pl.lit(False).alias("is_special_session"),
    )
    return ParseResult(
        accepted=accepted,
        rejected=rejected,
        rows_in=raw.height,
        source_format=fmt,
        pending=pending,
        trade_dates=sorted({d for d in accepted["trade_date"].unique().to_list() if d}),
    )


def delivery_ptr_all_null(raw: pl.DataFrame) -> bool:
    """True when the file carries delivery columns but none are populated."""
    for c in DELIV_QTY + DELIV_PCT:
        if c in raw.columns and raw[c].is_not_null().any():
            return False
    return True
