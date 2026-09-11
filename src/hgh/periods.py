"""Shared period-range filtering/parsing, used by every CLI/pipeline entry
point that accepts --period-start/--period-end (or a compact "YYYY-YYYY"
range string) -- one place for the inclusive string-comparison semantics
instead of each call site reimplementing it against a matrix, a long-format
DataFrame, or a range string.
"""

from __future__ import annotations

from typing import Optional, Tuple

import pandas as pd


def _in_period_range(value, period_start: Optional[str], period_end: Optional[str]) -> bool:
    v = str(value)
    if period_start is not None and v < str(period_start):
        return False
    if period_end is not None and v > str(period_end):
        return False
    return True


def trim_periods(
    mat: pd.DataFrame,
    period_start: Optional[str],
    period_end: Optional[str],
) -> pd.DataFrame:
    """Slice ``mat``'s columns to [period_start, period_end] (inclusive,
    string comparison) -- for a topic x period evolution matrix."""
    if period_start is None and period_end is None:
        return mat
    cols = [c for c in mat.columns if _in_period_range(c, period_start, period_end)]
    return mat[cols]


def filter_period_rows(
    df: pd.DataFrame,
    period_start: Optional[str],
    period_end: Optional[str],
    period_col: str = "period",
) -> pd.DataFrame:
    """Keep only rows of ``df`` whose ``period_col`` falls within
    [period_start, period_end] (inclusive, string comparison) -- for a
    long-format DataFrame with one row per period."""
    if period_start is None and period_end is None:
        return df
    mask = df[period_col].map(lambda v: _in_period_range(v, period_start, period_end))
    return df[mask]


def parse_period_range(period: str) -> Tuple[int, int]:
    """Parse a compact ``"start_year-end_year"`` range string, e.g. from
    ``hgh wos indicators --period``/``hgh wos build-wb --period``."""
    parts = period.split("-")
    if len(parts) != 2:
        raise ValueError(f'period must be "start_year-end_year", got: {period!r}')
    return int(parts[0]), int(parts[1])
