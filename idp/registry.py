"""Point-in-time company + listing registry.

Two SCD2 tables:
  companies  (isin, valid_from, valid_to)   legal entity, sector, face value
  listings   (isin, exchange, valid_from, valid_to) symbol / scrip code / lifecycle

`valid_to` is exclusive; the open end is 9999-12-31. Every downstream join
filters on the as-of date, so a rename or delisting never rewrites history.
"""

from __future__ import annotations

from datetime import date
from pathlib import Path

import polars as pl

from . import schemas
from .calendar import is_valid_isin
from .lake import now_utc

OPEN_END = date(9999, 12, 31)
KNOWN_ACTIONS = {"SPLIT", "BONUS", "DIVIDEND", "RIGHTS", "MERGER", "DEMERGER", "BUYBACK"}


def _read(path: Path) -> pl.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"missing registry file: {path} — run `python -m idp seed`")
    return pl.read_csv(path, try_parse_dates=True, infer_schema_length=2000)


def load_companies(paths) -> pl.DataFrame:
    df = _read(paths.reference / "companies.csv")
    return schemas.conform(
        df.with_columns(pl.col("ingested_at").cast(pl.Datetime("us", "UTC"), strict=False))
        if "ingested_at" in df.columns
        else df.with_columns(pl.lit(now_utc()).alias("ingested_at")),
        schemas.COMPANIES,
    )


def load_listings(paths) -> pl.DataFrame:
    df = _read(paths.reference / "listings.csv")
    if "index_memberships" in df.columns:
        df = df.with_columns(
            pl.col("index_memberships")
            .cast(pl.String)
            .str.split("|")
            .list.eval(pl.element().filter(pl.element() != ""))
        )
    if "ingested_at" not in df.columns:
        df = df.with_columns(pl.lit(now_utc()).alias("ingested_at"))
    df = df.with_columns(pl.col("ingested_at").cast(pl.Datetime("us", "UTC"), strict=False))
    return schemas.conform(df, schemas.LISTINGS)


def load_actions(paths) -> pl.DataFrame:
    df = _read(paths.reference / "corporate_actions.csv")
    if "ingested_at" not in df.columns:
        df = df.with_columns(pl.lit(now_utc()).alias("ingested_at"))
    df = df.with_columns(
        pl.col("ingested_at").cast(pl.Datetime("us", "UTC"), strict=False),
        pl.col("action_type").str.to_uppercase(),
    )
    return schemas.conform(df, schemas.ACTIONS)


def load_fundamentals(paths) -> pl.DataFrame:
    df = _read(paths.reference / "fundamentals.csv")
    if "ingested_at" not in df.columns:
        df = df.with_columns(pl.lit(now_utc()).alias("ingested_at"))
    return schemas.conform(
        df.with_columns(pl.col("ingested_at").cast(pl.Datetime("us", "UTC"), strict=False)),
        schemas.FUNDAMENTALS,
    )


def validate_registry(
    companies: pl.DataFrame,
    listings: pl.DataFrame,
    actions: pl.DataFrame,
    fundamentals: pl.DataFrame,
) -> tuple[dict[str, pl.DataFrame], list[dict]]:
    """Cheap, vectorized integrity checks; returns clean frames + reject rows."""
    rejects: list[dict] = []

    bad_isin = companies.filter(~pl.col("isin").map_elements(is_valid_isin, return_dtype=pl.Boolean))
    for r in bad_isin.iter_rows(named=True):
        rejects.append({"table": "companies", "key": r["isin"], "reason": "invalid_isin"})

    # SCD2 overlap: a later version must start where the previous one ends
    comp_sorted = companies.sort(["isin", "valid_from"])
    overlap = comp_sorted.with_columns(
        pl.col("valid_from").shift(-1).over("isin").alias("_next_from")
    ).filter(pl.col("_next_from").is_not_null() & (pl.col("valid_to") > pl.col("_next_from")))
    for r in overlap.iter_rows(named=True):
        rejects.append({"table": "companies", "key": r["isin"], "reason": "scd2_overlap"})
    companies = companies.join(
        overlap.select("isin", "valid_from").unique(), on=["isin", "valid_from"], how="anti"
    )

    missing_isin = listings.join(companies.select("isin").unique(), on="isin", how="anti")
    for r in missing_isin.iter_rows(named=True):
        rejects.append({"table": "listings", "key": r["isin"], "reason": "company_missing"})
    listings = listings.join(missing_isin.select("isin", "exchange").unique(), on=["isin", "exchange"], how="anti")

    list_sorted = listings.sort(["isin", "exchange", "valid_from"])
    l_overlap = list_sorted.with_columns(
        pl.col("valid_from").shift(-1).over(["isin", "exchange"]).alias("_next_from")
    ).filter(pl.col("_next_from").is_not_null() & (pl.col("valid_to") > pl.col("_next_from")))
    for r in l_overlap.iter_rows(named=True):
        rejects.append({"table": "listings", "key": r["isin"], "reason": "scd2_overlap"})
    listings = listings.join(
        l_overlap.select("isin", "exchange", "valid_from").unique(),
        on=["isin", "exchange", "valid_from"],
        how="anti",
    )

    bad_action = actions.filter(
        pl.col("ex_date").is_null()
        | ~pl.col("action_type").is_in(sorted(KNOWN_ACTIONS))
        | ((pl.col("action_type") == "SPLIT") & (pl.col("ratio_num").is_null() | (pl.col("ratio_num") <= 0)))
        | ((pl.col("action_type") == "BONUS") & (pl.col("ratio_den").is_null() | (pl.col("ratio_den") <= 0)))
    )
    for r in bad_action.iter_rows(named=True):
        rejects.append({"table": "actions", "key": r["action_id"], "reason": "invalid_action"})
    actions = actions.join(
        bad_action.select("action_id"), on="action_id", how="anti"
    ).join(companies.select("isin").unique(), on="isin", how="semi")

    bad_fund = fundamentals.filter(
        pl.col("filed_at").is_null() | (pl.col("filed_at") < pl.col("period_end"))
    )
    for r in bad_fund.iter_rows(named=True):
        rejects.append(
            {"table": "fundamentals", "key": f"{r['isin']}:{r['period_end']}", "reason": "filed_before_period_end"}
        )
    fundamentals = fundamentals.join(
        bad_fund.select("isin", "period_end").unique(), on=["isin", "period_end"], how="anti"
    ).join(companies.select("isin").unique(), on="isin", how="semi")

    return (
        {
            "companies": companies,
            "listings": listings,
            "actions": actions,
            "fundamentals": fundamentals,
        },
        rejects,
    )
