"""Single source of truth for paths, exchanges and settlement defaults."""

from __future__ import annotations

import os
from dataclasses import dataclass
from datetime import time, timedelta, timezone
from pathlib import Path

# IST without a tzdata dependency (Windows zoneinfo often lacks the tz database).
IST = timezone(timedelta(hours=5, minutes=30), name="IST")

EXCHANGES: tuple[str, ...] = ("NSE", "BSE", "MSEI")

# NSE/BSE publish the day's bhavcopy by ~18:30 IST; delivery data is final by then too.
EOD_PUBLISH_TIME = time(18, 30)

# Equity-relevant series per exchange (debt/derivatives are excluded at ingest).
EQUITY_SERIES: dict[str, set[str]] = {
    "NSE": {"EQ", "BE", "BZ", "SM", "ST", "T2T"},
    "BSE": {"A", "B", "T", "X", "XT", "M", "MT", "Z", "ZP", "P", "TS"},
    "MSEI": {"EQ", "BE"},
}

# Instrument types kept in the equity table (ETFs kept but flagged).
EQUITY_INSTRUMENT_TYPES = {"EQUITY", "EQ", "STK", "ETF", "EQTY"}


@dataclass(frozen=True)
class Paths:
    root: Path
    data: Path
    raw: Path
    reference: Path
    lake: Path
    sql: Path

    @classmethod
    def build(cls, root: Path | None = None) -> "Paths":
        root = Path(root or os.environ.get("IDP_HOME") or Path(__file__).resolve().parents[1])
        data = Path(os.environ.get("IDP_DATA") or root / "data")
        return cls(
            root=root,
            data=data,
            raw=data / "raw",
            reference=data / "reference",
            lake=data / "lake",
            sql=root / "sql",
        )

    # Lake layout: only the hot path is partitioned; everything else is a single file.
    @property
    def lake_raw_eod(self) -> Path:
        return self.lake / "raw" / "eod"

    @property
    def lake_curated(self) -> Path:
        return self.lake / "curated"

    @property
    def lake_quarantine(self) -> Path:
        return self.lake / "quarantine"

    @property
    def lake_audit(self) -> Path:
        return self.lake / "audit"

    @property
    def lake_meta(self) -> Path:
        return self.lake / "meta"


PATHS = Paths.build()
