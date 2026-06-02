"""Build an EvolutionWorkbook-compatible Excel file from indicators output."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Union

import pandas as pd


def indicators_to_workbook(
    output_xlsx: Union[str, Path],
    *,
    production_stats_dir: Union[str, Path, None] = None,
    impact_stats_dir: Union[str, Path, None] = None,
    period: Union[str, None] = None,
) -> Path:
    """
    Build an Excel workbook from ``df_stats_{year}.csv`` files produced by
    :func:`hghm.io.wos.indicators.compute_indicators`.

    The resulting ``.xlsx`` is directly loadable by :class:`hghm.io.workbook.EvolutionWorkbook`.

    Sheet naming convention:
        ``YYYY``    -> production (one sheet per year from *production_stats_dir*)
        ``YYYY_c``  -> impact     (one sheet per year from *impact_stats_dir*)

    Each sheet has three columns: ``topic``, ``count``, ``percent``.

    Parameters
    ----------
    output_xlsx:
        Path to write the Excel file.
    production_stats_dir:
        Directory containing ``df_stats_{year}.csv`` files for production.
    impact_stats_dir:
        Directory containing ``df_stats_{year}.csv`` files for impact (citations).
    period:
        Optional ``"start_year-end_year"`` filter.  When given only years within
        the range are included.  When None all CSV files found are included.

    Returns
    -------
    Path to the written Excel file.
    """
    if not production_stats_dir and not impact_stats_dir:
        raise ValueError('At least one of production_stats_dir or impact_stats_dir must be provided.')

    output_xlsx = Path(output_xlsx)
    start_year, end_year = _parse_period(period) if period else (None, None)

    with pd.ExcelWriter(output_xlsx, engine='openpyxl') as writer:
        if production_stats_dir:
            for year, df in _load_stats(production_stats_dir, start_year, end_year):
                df.to_excel(writer, sheet_name=str(year), index=False)

        if impact_stats_dir:
            for year, df in _load_stats(impact_stats_dir, start_year, end_year):
                df.to_excel(writer, sheet_name=f'{year}_c', index=False)

    return output_xlsx


def _parse_period(period: str) -> tuple[int, int]:
    parts = period.split('-')
    if len(parts) != 2:
        raise ValueError(f'period must be "start_year-end_year", got: {period!r}')
    return int(parts[0]), int(parts[1])


_WB_COLUMNS = ['topic', 'count', 'percent']
_EMPTY_SHEET = pd.DataFrame(columns=_WB_COLUMNS)


def _load_stats(
    stats_dir: Union[str, Path],
    start_year: int | None,
    end_year: int | None,
) -> list[tuple[int, pd.DataFrame]]:
    """
    Read ``df_stats_{year}.csv`` files from *stats_dir* and return
    ``(year, workbook_df)`` pairs sorted by year.

    When *start_year* and *end_year* are given every year in the range gets an
    entry  -  years without a CSV file produce an empty sheet (headers only).
    """
    stats_dir = Path(stats_dir)

    # Index available CSVs by year
    available: dict[int, Path] = {}
    for csv_path in stats_dir.glob('df_stats_*.csv'):
        m = re.search(r'df_stats_(\d{4})\.csv$', csv_path.name)
        if m:
            available[int(m.group(1))] = csv_path

    # Determine the set of years to emit
    if start_year is not None and end_year is not None:
        years = list(range(start_year, end_year + 1))
    else:
        years = sorted(
            y for y in available
            if (start_year is None or y >= start_year)
            and (end_year is None or y <= end_year)
        )

    results: list[tuple[int, pd.DataFrame]] = []
    for year in years:
        if year in available:
            df_raw = pd.read_csv(available[year])
            if df_raw.empty:
                results.append((year, _EMPTY_SHEET.copy()))
            else:
                wb_df = pd.DataFrame({
                    'topic':   df_raw['label'],
                    'count':   df_raw['n_documents'],
                    'percent': df_raw['p_documents'],
                })
                results.append((year, wb_df))
        else:
            results.append((year, _EMPTY_SHEET.copy()))

    return results
