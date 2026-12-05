"""Raw feed parsers (NSE / BSE / MSEI bhavcopy formats)."""

from .parsers import ParseResult, detect_format, parse_bhavcopy

__all__ = ["ParseResult", "parse_bhavcopy", "detect_format"]
