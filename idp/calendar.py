"""Exchange trading calendar and the T+1 settlement cutoff.

The cutoff is the only place a trade date becomes publishable. Everything
downstream (curated build, DuckDB views) re-checks it, so a bug here can never
silently leak same-day data.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone

import polars as pl

from .config import EQUITY_SERIES, EXCHANGES, IST

HOLIDAY_COLUMNS = {
    "date": pl.Date,
    "name": pl.String,
    "exchanges": pl.String,
    "is_trading": pl.Boolean,
    "session_type": pl.String,
}


@dataclass(frozen=True)
class SettlementState:
    as_of_utc: datetime
    as_of_ist: datetime
    cutoff_date: date
    lag_trading_days: int
    conservative: bool

    def describe(self) -> str:
        return (
            f"as_of={self.as_of_ist:%Y-%m-%d %H:%M} IST  "
            f"cutoff(trade_date<=)={self.cutoff_date}  lag={self.lag_trading_days} trading day(s)"
        )


class TradingCalendar:
    """Holiday-driven calendar. Special sessions (muhurat) override holidays."""

    def __init__(self, holidays: pl.DataFrame):
        df = holidays.select(
            pl.col("date").cast(pl.Date),
            pl.col("name").cast(pl.String).fill_null(""),
            pl.col("exchanges").cast(pl.String),
            pl.col("is_trading").cast(pl.Boolean).fill_null(False),
            pl.col("session_type").cast(pl.String).fill_null("NORMAL"),
        )
        # A closure per exchange: (exchange -> set of closed dates)
        self._closed: dict[str, set[date]] = {ex: set() for ex in EXCHANGES}
        self._special: dict[tuple[date, str], str] = {}
        self._names: dict[date, str] = {}
        for row in df.iter_rows(named=True):
            exs = [e.strip().upper() for e in (row["exchanges"] or "").split(",") if e.strip()]
            exs = exs or list(EXCHANGES)
            self._names[row["date"]] = row["name"]
            if row["is_trading"]:
                for ex in exs:
                    # special session overrides a same-date closure (muhurat trading)
                    self._special[(row["date"], ex)] = row["session_type"]
                    self._closed[ex].discard(row["date"])
            else:
                for ex in exs:
                    self._closed[ex].add(row["date"])

    # ---------------------------------------------------------------- loading
    @classmethod
    def from_csv(cls, path) -> "TradingCalendar":
        return cls(pl.read_csv(path, try_parse_dates=True, schema_overrides={"exchanges": pl.String}))

    # ---------------------------------------------------------------- queries
    def is_trading_day(self, d: date, exchange: str = "NSE") -> bool:
        return self.session_type(d, exchange) is not None

    def session_type(self, d: date, exchange: str = "NSE") -> str | None:
        if (d, exchange) in self._special:
            return self._special[(d, exchange)]
        if d.weekday() >= 5:
            return None
        if d in self._closed.get(exchange, set()):
            return None
        return "NORMAL"

    def prev_trading_day(self, d: date, exchange: str = "NSE", inclusive: bool = False) -> date:
        cur = d if inclusive else d - timedelta(days=1)
        for _ in range(30):
            if self.is_trading_day(cur, exchange):
                return cur
            cur -= timedelta(days=1)
        raise ValueError(f"no trading day found before {d} for {exchange}")

    def next_trading_day(self, d: date, exchange: str = "NSE") -> date:
        cur = d + timedelta(days=1)
        for _ in range(30):
            if self.is_trading_day(cur, exchange):
                return cur
            cur += timedelta(days=1)
        raise ValueError(f"no trading day found after {d} for {exchange}")

    def trading_days(self, start: date, end: date, exchange: str = "NSE") -> list[date]:
        out, cur = [], start
        while cur <= end:
            if self.is_trading_day(cur, exchange):
                out.append(cur)
            cur += timedelta(days=1)
        return out

    # ---------------------------------------------------------------- T+1 gate
    def resolve_cutoff(
        self,
        as_of: datetime | date,
        exchange: str = "NSE",
        conservative: bool = False,
    ) -> SettlementState:
        """Newest trade_date that may be published for a run at ``as_of``.

        T+1 rule: ``trade_date <= latest_settled_trading_date - 1 trading day``.
        With ``latest_settled_trading_date`` = the most recent session whose
        settlement is complete, the cutoff is the session strictly before the
        run's calendar date. ``conservative=True`` drops one more day, for days
        when the exchange file has not landed yet.
        """
        if isinstance(as_of, datetime):
            as_of_ist = as_of.astimezone(IST) if as_of.tzinfo else as_of.replace(tzinfo=IST)
        else:
            as_of_ist = datetime.combine(as_of, datetime.min.time()).replace(tzinfo=IST)
        cutoff = self.prev_trading_day(as_of_ist.date(), exchange)
        lag = 1
        if conservative:
            cutoff = self.prev_trading_day(cutoff, exchange)
            lag = 2
        return SettlementState(
            as_of_utc=as_of_ist.astimezone(timezone.utc),
            as_of_ist=as_of_ist,
            cutoff_date=cutoff,
            lag_trading_days=lag,
            conservative=conservative,
        )

    # ---------------------------------------------------------------- frames
    def sessions_frame(self, start: date, end: date) -> pl.DataFrame:
        dates = pl.date_range(start, end, interval="1d", eager=True).cast(pl.Date)
        rows: list[dict] = []
        for d in dates.to_list():
            for ex in EXCHANGES:
                st = self.session_type(d, ex)
                rows.append(
                    {
                        "date": d,
                        "exchange": ex,
                        "is_trading_day": st is not None,
                        "session_type": st or "CLOSED",
                        "holiday_name": self._names.get(d, "") if st is None else "",
                    }
                )
        return pl.DataFrame(rows).with_columns(
            pl.col("session_type").cast(pl.String),
            pl.col("date").cast(pl.Date),
        )

    def universe_series(self, exchange: str) -> set[str]:
        return set(EQUITY_SERIES.get(exchange, set()))


def isin_check_digit(isin11: str) -> str:
    """Luhn check digit over the ISIN's expanded alphanumeric body."""
    if len(isin11) != 11:
        raise ValueError("need 11 characters before the check digit")
    expanded = "".join(str(ord(c) - 55) if c.isalpha() else c for c in isin11.upper())
    total = 0
    for i, ch in enumerate(reversed(expanded)):
        d = int(ch)
        if i % 2 == 0:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return str((10 - total % 10) % 10)


def is_valid_isin(isin: str) -> bool:
    if not isin or len(isin) != 12 or not isin[:2].isalpha():
        return False
    try:
        return isin_check_digit(isin[:11]) == isin[11]
    except ValueError:
        return False
