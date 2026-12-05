"""Deterministic, runnable fixtures in real exchange file formats.

Produces:
  data/reference/holidays.csv            exchange calendar (seed list, refresh from circulars)
  data/reference/companies.csv           SCD2 company registry
  data/reference/listings.csv            SCD2 listing lifecycle per exchange
  data/reference/corporate_actions.csv   splits / bonus / dividends / rights
  data/reference/fundamentals.csv        filing-date-stamped quarterly results
  data/raw/<EXCH>/<date>/*.csv           NSE legacy, NSE UDiFF, BSE legacy, MSEI UDiFF

Deliberate edge cases: an unfinalised same-day bhavcopy, a duplicate delivery of
an already-ingested day (idempotency), two malformed rows (quarantine), one
delisting, one new listing, one company rename, and three NSE/BSE recon breaks.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, timedelta

import numpy as np
import polars as pl

from .calendar import TradingCalendar, isin_check_digit
from .config import PATHS, Paths

OPEN_END = date(9999, 12, 31)

# Seed holiday list (NSE/BSE). Refresh from the official annual circulars before
# using this for settlement; it is deliberately a single editable CSV.
HOLIDAYS: list[tuple[date, str, str, bool, str]] = [
    (date(2024, 1, 22), "Special holiday", "NSE,BSE,MSEI", False, "CLOSED"),
    (date(2024, 1, 26), "Republic Day", "NSE,BSE,MSEI", False, "CLOSED"),
    (date(2024, 3, 8), "Mahashivratri", "NSE,BSE,MSEI", False, "CLOSED"),
    (date(2024, 3, 25), "Holi", "NSE,BSE,MSEI", False, "CLOSED"),
    (date(2024, 3, 29), "Good Friday", "NSE,BSE,MSEI", False, "CLOSED"),
    (date(2024, 4, 11), "Id-Ul-Fitr", "NSE,BSE,MSEI", False, "CLOSED"),
    (date(2024, 4, 17), "Ram Navami", "NSE,BSE,MSEI", False, "CLOSED"),
    (date(2024, 5, 1), "Maharashtra Day", "NSE,BSE,MSEI", False, "CLOSED"),
    (date(2024, 5, 20), "General elections", "NSE,BSE,MSEI", False, "CLOSED"),
    (date(2024, 6, 17), "Bakri Id", "NSE,BSE,MSEI", False, "CLOSED"),
    (date(2024, 7, 17), "Muharram", "NSE,BSE,MSEI", False, "CLOSED"),
    (date(2024, 8, 15), "Independence Day", "NSE,BSE,MSEI", False, "CLOSED"),
    (date(2024, 10, 2), "Gandhi Jayanti", "NSE,BSE,MSEI", False, "CLOSED"),
    (date(2024, 11, 1), "Diwali Laxmi Pujan (Muhurat)", "NSE,BSE,MSEI", True, "MUHURAT"),
    (date(2024, 11, 15), "Gurunanak Jayanti", "NSE,BSE,MSEI", False, "CLOSED"),
    (date(2024, 11, 20), "Maharashtra assembly elections", "NSE,BSE,MSEI", False, "CLOSED"),
    (date(2024, 12, 25), "Christmas", "NSE,BSE,MSEI", False, "CLOSED"),
    (date(2025, 2, 26), "Mahashivratri", "NSE,BSE,MSEI", False, "CLOSED"),
    (date(2025, 3, 14), "Holi", "NSE,BSE,MSEI", False, "CLOSED"),
    (date(2025, 3, 31), "Id-Ul-Fitr", "NSE,BSE,MSEI", False, "CLOSED"),
    (date(2025, 4, 10), "Mahavir Jayanti", "NSE,BSE,MSEI", False, "CLOSED"),
    (date(2025, 4, 14), "Dr. Ambedkar Jayanti", "NSE,BSE,MSEI", False, "CLOSED"),
    (date(2025, 4, 18), "Good Friday", "NSE,BSE,MSEI", False, "CLOSED"),
    (date(2025, 5, 1), "Maharashtra Day", "NSE,BSE,MSEI", False, "CLOSED"),
    (date(2025, 8, 15), "Independence Day", "NSE,BSE,MSEI", False, "CLOSED"),
    (date(2025, 8, 27), "Ganesh Chaturthi", "NSE,BSE,MSEI", False, "CLOSED"),
    (date(2025, 10, 2), "Gandhi Jayanti / Dussehra", "NSE,BSE,MSEI", False, "CLOSED"),
    (date(2025, 10, 21), "Diwali Laxmi Pujan (Muhurat)", "NSE,BSE,MSEI", True, "MUHURAT"),
    (date(2025, 10, 22), "Balipratipada", "NSE,BSE,MSEI", False, "CLOSED"),
    (date(2025, 11, 5), "Prakash Gurpurb", "NSE,BSE,MSEI", False, "CLOSED"),
    (date(2025, 12, 25), "Christmas", "NSE,BSE,MSEI", False, "CLOSED"),
    (date(2026, 1, 26), "Republic Day", "NSE,BSE,MSEI", False, "CLOSED"),
    (date(2026, 3, 4), "Holi", "NSE,BSE,MSEI", False, "CLOSED"),
    (date(2026, 4, 3), "Good Friday", "NSE,BSE,MSEI", False, "CLOSED"),
    (date(2026, 5, 1), "Maharashtra Day", "NSE,BSE,MSEI", False, "CLOSED"),
    (date(2026, 10, 2), "Gandhi Jayanti", "NSE,BSE,MSEI", False, "CLOSED"),
    (date(2026, 12, 25), "Christmas", "NSE,BSE,MSEI", False, "CLOSED"),
]


@dataclass
class Company:
    name: str
    sector: str
    industry: str
    mcap: str
    face_value: float
    nse: str | None
    bse: str | None
    msei: str | None
    base_price: float
    isin: str = ""
    listing_date: date = date(2015, 1, 1)
    delisting_date: date | None = None
    index_memberships: str = ""
    rename_to: str | None = None
    rename_from: date | None = None
    shares: int = field(default=0)


BASE: list[Company] = [
    Company("Arjun Petrochem Ltd", "Energy", "Oil & Gas Refining", "Large", 10, "ARJNPET", "500325", None, 2450, index_memberships="NIFTY50|NIFTYENERGY"),
    Company("Nimbus Technologies Ltd", "Information Technology", "IT Services", "Large", 1, "NIMBTECH", "532540", "NIMBTECH", 3800, index_memberships="NIFTY50|NIFTYIT"),
    Company("Sahyadri Bank Ltd", "Financials", "Private Bank", "Large", 2, "SAHYBANK", "500180", None, 1680, index_memberships="NIFTY50|BANKNIFTY"),
    Company("Ganga Consumer Ltd", "Consumer Staples", "Personal Products", "Large", 1, "GANGACON", "500875", None, 1420, index_memberships="NIFTY50|NIFTYFMCG"),
    Company("Vindhya Motors Ltd", "Consumer Discretionary", "Auto OEM", "Large", 2, "VINDMOT", "500570", None, 980, index_memberships="NIFTY50|NIFTYAUTO"),
    Company("Kaveri Pharma Ltd", "Health Care", "Pharmaceuticals", "Mid", 5, "KAVPHARM", "500087", None, 640, index_memberships="NIFTYMIDCAP150"),
    Company("Deccan Cement Ltd", "Materials", "Cement", "Mid", 10, "DECCEM", "500425", None, 1120, index_memberships="NIFTYMIDCAP150"),
    Company("Coromandel Infra Ltd", "Industrials", "Construction", "Mid", 2, "CORINFRA", "500295", None, 285, index_memberships="NIFTYMIDCAP150"),
    Company("Himalaya Power Ltd", "Utilities", "Power Generation", "Large", 10, "HIMPOWER", "532555", None, 410, index_memberships="NIFTY50"),
    Company("Bharat Telecom Ltd", "Communication Services", "Telecom", "Large", 10, "BHATEL", "500483", None, 1720, index_memberships="NIFTY50"),
    Company("Meghna Retail Ltd", "Consumer Discretionary", "Retail", "Mid", 2, "MEGRETAIL", "500209", None, 760, index_memberships="NIFTYMIDCAP150"),
    Company("Tapti Chemicals Ltd", "Materials", "Specialty Chemicals", "Small", 10, None, "506401", None, 340, index_memberships="BSE500"),
    Company("Nilgiri Foods Ltd", "Consumer Staples", "Packaged Foods", "Small", 10, None, None, "NILFOOD", 210),
    Company("Kalinga Steel Ltd", "Materials", "Steel", "Small", 10, "KALSTEEL", "500113", None, 155, listing_date=date(2016, 6, 1), delisting_date=date(2024, 12, 19), index_memberships="BSE500"),
    Company("Punjab Agro Ltd", "Consumer Staples", "Agri Products", "Small", 10, "PUNJAGRO", "539090", None, 128, listing_date=date(2024, 12, 2)),
    Company("Sundarbans Textiles Ltd", "Consumer Discretionary", "Textiles", "Small", 5, "SUNDTEX", "503816", None, 96, rename_to="Sundarbans Textiles & Apparel Ltd", rename_from=date(2025, 1, 6)),
]


def synthetic_universe(n: int) -> list[Company]:
    """Extra valid-ISIN companies so throughput tests can scale row counts."""
    out: list[Company] = []
    for i in range(n):
        body = f"INE{9000 + i:04d}A010"
        isin = body + isin_check_digit(body)
        sym = f"SYN{i:04d}"
        out.append(
            Company(
                f"Synthetic Industries {i:04d} Ltd",
                "Industrials",
                "Diversified",
                "Small",
                10,
                sym,
                f"{500000 + i:06d}"[:6],
                None,
                40.0 + (i % 300) * 2.5,
                isin=isin,
                index_memberships="",
            )
        )
    return out


def _assign_isins(companies: list[Company]) -> None:
    for i, c in enumerate(companies):
        if c.isin:
            continue
        body = f"IN{i % 100:02d}{1000 + i:04d}A01"[:11]
        c.isin = body + isin_check_digit(body)


def _shares(c: Company) -> int:
    target = {"Large": 1.4e12, "Mid": 2.6e11, "Small": 4.0e10}[c.mcap]
    return int(max(1e6, target / c.base_price))


# --------------------------------------------------------------------- company meta
def company_rows(companies: list[Company], ingested_at) -> pl.DataFrame:
    rows = []
    for c in companies:
        cin = f"L{10000 + len(c.name)}{c.name[:2].upper()}1995PLC{100000 + abs(hash(c.isin)) % 899999}"
        first = {
            "isin": c.isin,
            "company_name": c.name,
            "cin": cin[:21],
            "sector": c.sector,
            "industry": c.industry,
            "mcap_band": c.mcap,
            "group_name": "Promoter Group" if hash(c.isin) % 3 else "Institutional",
            "face_value": c.face_value,
            "incorporation_date": date(1985 + (abs(hash(c.isin)) % 25), 4, 12),
            "valid_from": date(2015, 1, 1),
            "valid_to": OPEN_END,
            "source": "seed_registry",
            "ingested_at": ingested_at,
        }
        if c.rename_to and c.rename_from:
            first["valid_to"] = c.rename_from
            rows.append(first)
            renamed = dict(first)
            renamed.update(
                company_name=c.rename_to,
                valid_from=c.rename_from,
                valid_to=OPEN_END,
                source="seed_registry_rename",
            )
            rows.append(renamed)
        else:
            rows.append(first)
    return pl.DataFrame(rows)


def bse_symbol(c: Company) -> str:
    """BSE legacy bhavcopy carries only SC_CODE/SC_NAME; keep a stable symbol."""
    return c.nse or "".join(ch for ch in c.name.upper() if ch.isalnum())[:10]


def listing_rows(companies: list[Company], ingested_at) -> pl.DataFrame:
    rows = []
    for c in companies:
        for ex, sym, code in (
            ("NSE", c.nse, c.nse),
            ("BSE", bse_symbol(c), c.bse),
            ("MSEI", c.msei, c.msei),
        ):
            if sym is None or code is None:
                continue
            rows.append(
                {
                    "isin": c.isin,
                    "exchange": ex,
                    "symbol": sym,
                    "scrip_code": code if ex == "BSE" else sym,
                    "series": "EQ" if ex != "BSE" else "A",
                    "instrument_type": "EQUITY",
                    "listing_date": c.listing_date,
                    "delisting_date": c.delisting_date,
                    "is_active": c.delisting_date is None,
                    "lot_size": 1,
                    "tick_size": 0.05,
                    "index_memberships": [x for x in c.index_memberships.split("|") if x],
                    "valid_from": c.listing_date,
                    "valid_to": (c.delisting_date + timedelta(days=1)) if c.delisting_date else OPEN_END,
                    "source": "seed_registry",
                    "ingested_at": ingested_at,
                }
            )
    return pl.DataFrame(rows)


# --------------------------------------------------------------------- actions
def action_rows(companies: list[Company], ingested_at) -> pl.DataFrame:
    by_name = {c.name: c for c in companies}
    specs = [
        ("Arjun Petrochem Ltd", "SPLIT", date(2024, 12, 12), 1.0, 2.0, None, None, 10.0, 5.0),
        ("Nimbus Technologies Ltd", "BONUS", date(2024, 12, 26), 1.0, 1.0, None, None, 1.0, 1.0),
        ("Sahyadri Bank Ltd", "DIVIDEND", date(2025, 1, 9), None, None, 11.0, None, 2.0, 2.0),
        ("Ganga Consumer Ltd", "DIVIDEND", date(2024, 11, 21), None, None, 8.5, None, 1.0, 1.0),
        ("Vindhya Motors Ltd", "RIGHTS", date(2024, 12, 19), 1.0, 4.0, None, 450.0, 2.0, 2.0),
        (
            "Kaveri Pharma Ltd",
            "DIVIDEND",
            date(2024, 12, 5),
            None,
            None,
            4.0,
            None,
            5.0,
            5.0,
        ),
    ]
    rows = []
    for name, typ, ex, num, den, div, rights, fv_from, fv_to in specs:
        c = by_name[name]
        rows.append(
            {
                "action_id": f"{c.isin}:{typ}:{ex}",
                "isin": c.isin,
                "exchange_scope": "NSE,BSE",
                "action_type": typ,
                "ex_date": ex,
                "record_date": ex - timedelta(days=1),
                "announced_at": ex - timedelta(days=21),
                "ratio_num": num,
                "ratio_den": den,
                "dividend_per_share": div,
                "rights_price": rights,
                "face_value_from": fv_from,
                "face_value_to": fv_to,
                "source": "seed_actions",
                "ingested_at": ingested_at,
            }
        )
    return pl.DataFrame(rows)


def fundamentals_rows(companies: list[Company], ingested_at, rng: np.random.Generator) -> pl.DataFrame:
    rows = []
    for c in companies[:12]:
        shares = _shares(c)
        rev = float(rng.uniform(800, 90000))
        for period_end, filed_at, growth in (
            (date(2024, 9, 30), date(2024, 11, 8), 1.0),
            (date(2024, 12, 31), date(2025, 2, 6), 1.09),
        ):
            r = rev * growth
            rows.append(
                {
                    "isin": c.isin,
                    "period_end": period_end,
                    "filed_at": filed_at,
                    "statement_type": "CONSOLIDATED",
                    "revenue_inr_cr": round(r, 2),
                    "ebitda_inr_cr": round(r * 0.24, 2),
                    "pat_inr_cr": round(r * 0.11, 2),
                    "eps": round(r * 0.11 * 1e7 / shares, 2),
                    "net_worth_inr_cr": round(r * 1.8, 2),
                    "total_debt_inr_cr": round(r * 0.35, 2),
                    "shares_outstanding": shares,
                    "promoter_holding_pct": round(float(rng.uniform(35, 74)), 2),
                    "source": "seed_results",
                    "ingested_at": ingested_at,
                }
            )
    # One early filer: Q3 available before the T+1 as-of, proving PIT filtering.
    early = rows[0].copy()
    early.update(
        isin=companies[0].isin,
        period_end=date(2024, 12, 31),
        filed_at=date(2025, 1, 30),
        revenue_inr_cr=rows[0]["revenue_inr_cr"] * 1.12,
    )
    rows.append(early)
    return pl.DataFrame(rows)


# --------------------------------------------------------------------- prices
def price_paths(
    companies: list[Company],
    days: list[date],
    actions: pl.DataFrame,
    rng: np.random.Generator,
) -> dict[str, pl.DataFrame]:
    """Generate a plausible OHLCV path per company, with real ex-date gaps."""
    acts = actions.group_by("isin").agg(
        pl.struct("action_type", "ex_date", "ratio_num", "ratio_den", "rights_price").alias("acts")
    )
    act_map = {r["isin"]: r["acts"] for r in acts.iter_rows(named=True)}
    out: dict[str, pl.DataFrame] = {}
    n = len(days)
    for idx, c in enumerate(companies):
        r = np.random.default_rng(10_000 + idx)
        rets = r.normal(0.00035, 0.011 + (idx % 4) * 0.004, n)
        close = c.base_price * np.exp(np.cumsum(rets))
        # apply action steps so the *unadjusted* series gaps on the ex-date
        for a in act_map.get(c.isin) or []:
            if a["action_type"] not in ("SPLIT", "BONUS", "RIGHTS"):
                continue
            step = _action_step(a, float(c.base_price))
            if step is None:
                continue
            mask = np.array([d >= a["ex_date"] for d in days])
            close = np.where(mask, close * step, close)
        close = np.round(close / 0.05) * 0.05
        prev = np.concatenate([[c.base_price], close[:-1]])
        gap = r.normal(0, 0.004, n)
        open_ = np.round((prev * (1 + gap)) / 0.05) * 0.05
        spread = np.abs(r.normal(0, 0.006, n))
        high = np.round((np.maximum(open_, close) * (1 + spread)) / 0.05) * 0.05
        low = np.round((np.minimum(open_, close) * (1 - spread)) / 0.05) * 0.05
        base_vol = {"Large": 4.0e6, "Mid": 7.0e5, "Small": 1.6e5}[c.mcap]
        vol = (base_vol * r.lognormal(0, 0.45, n)).astype(np.int64)
        trades = np.maximum(50, (vol / r.uniform(180, 900, n)).astype(np.int64))
        deliv_pct = np.clip(r.normal(47, 13, n), 5, 95)
        deliv_qty = (vol * deliv_pct / 100).astype(np.int64)
        lp = np.round((close + high + low + open_) / 4, 2)
        vwap = np.round((close * 0.4 + lp * 0.6), 2)
        df = pl.DataFrame(
            {
                "trade_date": days,
                "close": close.round(2),
                "prev_close": prev.round(2),
                "open": open_,
                "high": high,
                "low": low,
                "last": close.round(2),
                "vwap": vwap,
                "volume": vol,
                "turnover_inr": (vol * vwap).round(2),
                "trades": trades,
                "deliverable_qty": deliv_qty,
                "delivery_pct": deliv_pct.round(2),
            }
        )
        df = df.filter(pl.col("volume") > 0)
        out[c.isin] = df
    return out


def _action_step(a: dict, prev_close: float) -> float | None:
    """Price step applied to post-ex-date prices (also the historical adj factor)."""
    if a["action_type"] == "SPLIT" and a["ratio_num"]:
        return float(a["ratio_num"]) / float(a["ratio_den"])  # 1 old : 2 new -> 0.5
    if a["action_type"] == "BONUS" and a["ratio_num"] is not None:
        num, den = float(a["ratio_num"]), float(a["ratio_den"])
        return den / (num + den)
    if a["action_type"] == "RIGHTS" and a["ratio_num"] and a["rights_price"]:
        num, den, px = float(a["ratio_num"]), float(a["ratio_den"]), float(a["rights_price"])
        terp = (den * prev_close + num * px) / (den + num)
        return terp / prev_close
    return None


# --------------------------------------------------------------------- raw writers
def _nse_legacy(rows: list[dict], pending: bool = False) -> pl.DataFrame:
    out = []
    for r in rows:
        out.append(
            {
                "SYMBOL": r["symbol"],
                "SERIES": "EQ",
                "DATE1": r["trade_date"].strftime("%d-%b-%Y"),
                "PREV_CLOSE": f" {r['prev_close']:.2f}",
                "OPEN_PRICE": f" {r['open']:.2f}",
                "HIGH_PRICE": f" {r['high']:.2f}",
                "LOW_PRICE": f" {r['low']:.2f}",
                "LAST_PRICE": f" {r['last']:.2f}",
                "CLOSE_PRICE": f" {r['close']:.2f}",
                "AVG_PRICE": f" {r['vwap']:.2f}",
                "TTL_TRD_QNTY": f" {r['volume']}",
                "TURNOVER_LTRS": f" {r['turnover_inr'] / 1e5:.2f}",
                "NO_OF_TRADES": f" {r['trades']}",
                "DELIV_QTY": "" if pending else f" {r['deliverable_qty']}",
                "DELIV_PER": "" if pending else f" {r['delivery_pct']:.2f}",
            }
        )
    return pl.DataFrame(out)


def _nse_udiff(rows: list[dict]) -> pl.DataFrame:
    out = []
    for r in rows:
        out.append(
            {
                "TradDt": r["trade_date"].isoformat(),
                "BizDt": r["trade_date"].isoformat(),
                "Sgmt": "CM",
                "Src": "NSE",
                "FinInstrmTp": "STK",
                "FinInstrmId": r["symbol"],
                "ISIN": r["isin"],
                "TckrSymb": r["symbol"],
                "SctySrs": "EQ",
                "FinInstrmNm": r["symbol"],
                "OpnPric": r["open"],
                "HghPric": r["high"],
                "LwPric": r["low"],
                "ClsPric": r["close"],
                "LastPric": r["last"],
                "PrvsClsgPric": r["prev_close"],
                "TtlTradgVol": r["volume"],
                "TtlTrfVal": r["turnover_inr"],
                "TtlNbOfTxsExctd": r["trades"],
                "SsnId": "F1",
                "NewBrdLotQty": 1,
            }
        )
    return pl.DataFrame(out)


def _bse_legacy(rows: list[dict]) -> pl.DataFrame:
    out = []
    for r in rows:
        out.append(
            {
                "SC_CODE": r["scrip_code"],
                "SC_NAME": r["sc_name"],
                "SC_GROUP": "A",
                "SC_TYPE": "C",
                "OPEN": r["open"],
                "HIGH": r["high"],
                "LOW": r["low"],
                "CLOSE": r["close"],
                "LAST": r["last"],
                "PREVCLOSE": r["prev_close"],
                "NO_TRADES": r["trades"],
                "NO_OF_SHRS": r["volume"],
                "NET_TURNOV": round(r["turnover_inr"], 2),
                "TDCLOINDI": "1",
                "ISIN_CODE": r["isin"],
            }
        )
    return pl.DataFrame(out)


def _msei(rows: list[dict]) -> pl.DataFrame:
    out = []
    for r in rows:
        out.append(
            {
                "TradDt": r["trade_date"].isoformat(),
                "TckrSymb": r["symbol"],
                "ISIN": r["isin"],
                "SctySrs": "EQ",
                "FinInstrmId": r["symbol"],
                "OpnPric": r["open"],
                "HghPric": r["high"],
                "LwPric": r["low"],
                "ClsPric": r["close"],
                "LastPric": r["last"],
                "PrvsClsgPric": r["prev_close"],
                "TtlTradgVol": r["volume"],
                "TtlTrfVal": r["turnover_inr"],
                "TtlNbOfTxsExctd": r["trades"],
                "DelivQty": r["deliverable_qty"],
                "DelivPer": r["delivery_pct"],
            }
        )
    return pl.DataFrame(out)


def seed(
    paths: Paths = PATHS,
    start: date = date(2024, 11, 1),
    end: date = date(2025, 2, 3),
    synthetic: int = 0,
    pending_date: date | None = None,
) -> dict:
    ingested_at = None  # filled with a tz-aware timestamp by the caller? keep simple:
    from datetime import datetime, timezone

    ingested_at = datetime.now(timezone.utc)
    paths.raw.mkdir(parents=True, exist_ok=True)
    paths.reference.mkdir(parents=True, exist_ok=True)

    hol = pl.DataFrame(
        [
            {
                "date": d,
                "name": n,
                "exchanges": ex,
                "is_trading": t,
                "session_type": st,
            }
            for d, n, ex, t, st in HOLIDAYS
        ],
        schema={
            "date": pl.Date,
            "name": pl.String,
            "exchanges": pl.String,
            "is_trading": pl.Boolean,
            "session_type": pl.String,
        },
    )
    hol.write_csv(paths.reference / "holidays.csv")
    cal = TradingCalendar(hol)

    companies = BASE + synthetic_universe(synthetic)
    _assign_isins(companies)
    for c in companies:
        c.shares = _shares(c)

    rng = np.random.default_rng(20250101)
    actions = action_rows(companies, ingested_at)
    days = cal.trading_days(start, end)
    paths_by_isin = price_paths(companies, days, actions, rng)

    company_rows(companies, ingested_at).write_csv(paths.reference / "companies.csv")
    listing_rows(companies, ingested_at).with_columns(
        pl.col("index_memberships").list.join("|")
    ).write_csv(paths.reference / "listings.csv")
    actions.write_csv(paths.reference / "corporate_actions.csv")
    fundamentals_rows(companies, ingested_at, rng).write_csv(paths.reference / "fundamentals.csv")

    pend = pending_date or end
    # deliberate NSE/BSE breaks, injected only on the BSE side
    t = days
    price_break = (companies[0].isin, t[len(t) // 2])
    vol_break = (companies[2].isin, t[len(t) // 2 + 6])
    missing_bse = (companies[4].isin, t[len(t) // 2 + 11])

    listing_by_isin = {(c.isin, ex) for c in companies for ex, s in (("NSE", c.nse), ("BSE", c.bse), ("MSEI", c.msei)) if s}
    files = 0
    rows_written = 0
    for i, d in enumerate(days):
        exch_rows: dict[str, list[dict]] = {"NSE": [], "BSE": [], "MSEI": []}
        for c in companies:
            if d < c.listing_date or (c.delisting_date and d > c.delisting_date):
                continue
            pdf = paths_by_isin[c.isin]
            row = pdf.filter(pl.col("trade_date") == d)
            if row.height == 0:
                continue
            rec = row.row(0, named=True)
            for ex, sym in (("NSE", c.nse), ("BSE", bse_symbol(c) if c.bse else None), ("MSEI", c.msei)):
                if not sym:
                    continue
                r = dict(rec)
                r["isin"] = c.isin
                r["trade_date"] = d
                r["symbol"] = sym
                r["scrip_code"] = c.bse if ex == "BSE" else sym
                r["sc_name"] = c.name.upper()[:30]
                if ex == "BSE":
                    if (c.isin, d) == price_break:
                        r["close"] = round(r["close"] * 1.012, 2)
                        r["last"] = r["close"]
                        # keep the OHLC envelope valid so this surfaces as a
                        # cross-venue price break, not as a malformed row
                        r["high"] = round(max(r["high"], r["close"] * 1.001), 2)
                        r["low"] = round(min(r["low"], r["close"] * 0.999), 2)
                    if (c.isin, d) == vol_break:
                        r["volume"] = int(r["volume"] * 41.0)
                        r["turnover_inr"] = round(r["volume"] * r["vwap"], 2)
                    if (c.isin, d) == missing_bse:
                        continue
                exch_rows[ex].append(r)

        day_dir_nse = paths.raw / "NSE" / d.isoformat()
        day_dir_bse = paths.raw / "BSE" / d.isoformat()
        day_dir_msei = paths.raw / "MSEI" / d.isoformat()
        for p in (day_dir_nse, day_dir_bse, day_dir_msei):
            p.mkdir(parents=True, exist_ok=True)

        # NSE: legacy delivery file every day, except one UDiFF day to prove
        # multi-format parsing (UDiFF has no delivery columns). The as-of day is
        # left to the unfinalised file written below, so it is not overwritten.
        if d == pend:
            pass
        elif d == date(2024, 12, 3):
            _nse_udiff(exch_rows["NSE"]).write_csv(day_dir_nse / f"BhavCopy_NSE_CM_0_0_0_{d:%Y%m%d}_F_0000.csv")
        else:
            _nse_legacy(exch_rows["NSE"]).write_csv(day_dir_nse / f"sec_bhavdata_full_{d:%Y%m%d}.csv")
        _bse_legacy(exch_rows["BSE"]).write_csv(
            day_dir_bse / f"BhavCopy_BSE_CM_0_0_0_{d:%Y%m%d}_F_0000.CSV"
        )
        msei_df = _msei(exch_rows["MSEI"])
        if d == date(2025, 1, 31):
            # delivery not yet published for this venue on the cutoff date:
            # rows are valid but non-final, so they must stay out of curation
            msei_df = msei_df.with_columns(
                pl.lit(None).alias("DelivQty"), pl.lit(None).alias("DelivPer")
            )
        msei_df.write_csv(day_dir_msei / f"BhavCopy_MSEI_CM_0_0_0_{d:%Y%m%d}_F_0000.csv")
        files += 2 if d == pend else 3
        rows_written += sum(len(v) for v in exch_rows.values())

        # identical duplicate delivery: content-addressed, collapses to one part
        if i == len(days) // 3:
            _nse_legacy(exch_rows["NSE"]).write_csv(day_dir_nse / f"sec_bhavdata_full_{d:%Y%m%d}_dup.csv")
            files += 1
        # corrected re-delivery of one day: same keys, one price revised
        if i == len(days) // 3 + 1:
            revised = [dict(r) for r in exch_rows["NSE"]]
            for r in revised:
                if r["isin"] == companies[0].isin:
                    r["close"] = round(r["close"] + 0.75, 2)
                    r["last"] = r["close"]
                    r["turnover_inr"] = round(r["volume"] * r["close"], 2)
            _nse_legacy(revised).write_csv(day_dir_nse / f"sec_bhavdata_full_{d:%Y%m%d}_rev2.csv")
            files += 1
        # malformed rows in their own file (quarantine test)
        if i == len(days) // 2:
            bad = pl.DataFrame(
                {
                    "SYMBOL": ["BADISIN", "NEGVOL"],
                    "SERIES": ["EQ", "EQ"],
                    "DATE1": [d.strftime("%d-%b-%Y")] * 2,
                    "PREV_CLOSE": [" 100.00", " 200.00"],
                    "OPEN_PRICE": [" 100.00", " 200.00"],
                    "HIGH_PRICE": [" 101.00", " 201.00"],
                    "LOW_PRICE": [" 99.00", " 199.00"],
                    "LAST_PRICE": [" 100.00", " 200.00"],
                    "CLOSE_PRICE": [" 100.00", " 200.00"],
                    "AVG_PRICE": [" 100.00", " 200.00"],
                    "TTL_TRD_QNTY": [" 1000", " -5"],
                    "TURNOVER_LTRS": [" 1.00", " -0.01"],
                    "NO_OF_TRADES": [" 10", " 1"],
                    "DELIV_QTY": [" 500", " 0"],
                    "DELIV_PER": [" 50.00", " 0.00"],
                }
            )
            bad.write_csv(day_dir_nse / f"sec_bhavdata_full_{d:%Y%m%d}_errors.csv")
            files += 1

    # unfinalised same-day file at the as-of date (T+1 + finality guard)
    if cal.is_trading_day(pend):
        pdir = paths.raw / "NSE" / pend.isoformat()
        pdir.mkdir(parents=True, exist_ok=True)
        rows = []
        for c in companies:
            if c.nse and (not c.delisting_date or pend <= c.delisting_date):
                rows.append(
                    {
                        "symbol": c.nse,
                        "trade_date": pend,
                        "prev_close": c.base_price,
                        "open": c.base_price,
                        "high": c.base_price * 1.01,
                        "low": c.base_price * 0.99,
                        "last": c.base_price,
                        "close": c.base_price,
                        "vwap": c.base_price,
                        "volume": 1_000_000,
                        "turnover_inr": c.base_price * 1_000_000,
                        "trades": 5000,
                        "deliverable_qty": 0,
                        "delivery_pct": 0.0,
                    }
                )
        _nse_legacy(rows, pending=True).write_csv(pdir / f"sec_bhavdata_full_{pend:%Y%m%d}.csv")
        files += 1

    files = sum(1 for p in paths.raw.rglob("*") if p.is_file())
    return {
        "companies": len(companies),
        "trading_days": len(days),
        "raw_files": files,
        "raw_rows": rows_written,
        "start": min(days),
        "end": max(days),
    }


if __name__ == "__main__":  # pragma: no cover
    print(seed())
