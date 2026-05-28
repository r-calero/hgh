from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

import pandas as pd

from hghm.io.workbook import EvolutionWorkbook, Kind


class CSVEvolutionWorkbook(EvolutionWorkbook):
    """
    EvolutionWorkbook loaded from a long-format CSV instead of an Excel file.

    The CSV must contain at minimum the columns specified by year_col,
    event_type_col, topic_col, count_col, and percent_col.  This matches
    the output produced by EvolutionWorkbook.to_long_csv(), so a round-trip
    Excel -> CSV -> CSVEvolutionWorkbook is lossless.

    All normalization, analytics, and visualization methods are inherited
    unchanged from EvolutionWorkbook.

    Parameters
    ----------
    long_csv:
        Path to the long-format CSV file.
    focal_unit:
        When provided, only rows whose focal_unit_col matches this value are
        loaded.  Use this to extract a single institution from a multi-unit CSV.
    focal_unit_col:
        Column name that identifies the focal unit (default "focal_unit").
    impact_suffix:
        Suffix used when exporting back to Excel via to_excel().
    topic_col, count_col, percent_col:
        Column names for topic identifier, raw count, and relative weight.
    year_col, event_type_col:
        Columns that identify the period and event type.
    production_value, impact_value:
        Values in event_type_col that identify production and impact rows.
    """

    def __init__(
        self,
        long_csv: Union[str, Path],
        *,
        focal_unit: Optional[str] = None,
        focal_unit_col: str = "focal_unit",
        impact_suffix: str = "_c",
        topic_col: str = "topic",
        count_col: str = "count",
        percent_col: str = "percent",
        year_col: str = "year",
        event_type_col: str = "event_type",
        production_value: str = "production",
        impact_value: str = "impact",
    ) -> None:
        # Set base-class attributes directly  -  EvolutionWorkbook.__init__ is
        # intentionally bypassed because it requires an excel_path and calls
        # the Excel-specific _load() path.
        self.excel_path = None
        self.impact_suffix = impact_suffix
        self.topic_col = topic_col
        self.count_col = count_col
        self.percent_col = percent_col
        self.production: Dict[str, pd.DataFrame] = {}
        self.impact: Dict[str, pd.DataFrame] = {}

        self._long_csv = Path(long_csv)
        self._focal_unit = focal_unit
        self._focal_unit_col = focal_unit_col
        self._year_col = year_col
        self._event_type_col = event_type_col
        self._production_value = production_value
        self._impact_value = impact_value

        self._load()

    @classmethod
    def from_dataframe(
        cls,
        df: pd.DataFrame,
        *,
        focal_unit: Optional[str] = None,
        focal_unit_col: str = "focal_unit",
        impact_suffix: str = "_c",
        topic_col: str = "topic",
        count_col: str = "count",
        percent_col: str = "percent",
        year_col: str = "year",
        event_type_col: str = "event_type",
        production_value: str = "production",
        impact_value: str = "impact",
    ) -> "CSVEvolutionWorkbook":
        """
        Build a CSVEvolutionWorkbook from an already-loaded DataFrame.

        Avoids disk I/O  -  used by MultipleCSVEvolutionWorkbook to share a
        single CSV read across all focal units.
        """
        instance = object.__new__(cls)
        instance.excel_path = None
        instance.impact_suffix = impact_suffix
        instance.topic_col = topic_col
        instance.count_col = count_col
        instance.percent_col = percent_col
        instance.production = {}
        instance.impact = {}
        instance._long_csv = None
        instance._focal_unit = focal_unit
        instance._focal_unit_col = focal_unit_col
        instance._year_col = year_col
        instance._event_type_col = event_type_col
        instance._production_value = production_value
        instance._impact_value = impact_value
        instance._populate(df)
        return instance

    def _load(self) -> None:
        df = pd.read_csv(self._long_csv)
        self._populate(df)

    def _populate(self, df: pd.DataFrame) -> None:
        required = {
            self._year_col,
            self._event_type_col,
            self.topic_col,
            self.count_col,
            self.percent_col,
        }
        missing = required - set(df.columns)
        if missing:
            raise ValueError(f"CSV is missing required columns: {missing}")

        if self._focal_unit is not None:
            if self._focal_unit_col not in df.columns:
                raise ValueError(
                    f"focal_unit_col '{self._focal_unit_col}' not found in CSV columns"
                )
            df = df[df[self._focal_unit_col] == self._focal_unit]
            if df.empty:
                raise ValueError(
                    f"No rows found for focal_unit='{self._focal_unit}' "
                    f"in column '{self._focal_unit_col}'"
                )

        df = df.copy()
        df[self._year_col] = df[self._year_col].astype(str)

        for (year, event_type), grp in df.groupby(
            [self._year_col, self._event_type_col], sort=False
        ):
            period_df = (
                grp[[self.topic_col, self.count_col, self.percent_col]]
                .copy()
                .reset_index(drop=True)
            )
            if event_type == self._production_value:
                self.production[str(year)] = period_df
            elif event_type == self._impact_value:
                self.impact[str(year)] = period_df


class MultipleCSVEvolutionWorkbook:
    """
    Loads a multi-unit long-format CSV once and exposes per-focal-unit
    EvolutionWorkbook views without additional disk I/O.

    Designed for comparing N institutions from a single CSV file.
    The CSV must contain at minimum: focal_unit_col, year_col, event_type_col,
    topic_col, count_col, percent_col.

    Parameters
    ----------
    long_csv:
        Path to the long-format CSV with data for multiple focal units.
    focal_unit_col:
        Column that identifies the focal unit (default "focal_unit").
    topic_col, count_col, percent_col, year_col, event_type_col:
        Column name overrides (must match the CSV).
    production_value, impact_value:
        Values in event_type_col that identify each event type.
    """

    def __init__(
        self,
        long_csv: Union[str, Path],
        *,
        focal_unit_col: str = "focal_unit",
        impact_suffix: str = "_c",
        topic_col: str = "topic",
        count_col: str = "count",
        percent_col: str = "percent",
        year_col: str = "year",
        event_type_col: str = "event_type",
        production_value: str = "production",
        impact_value: str = "impact",
    ) -> None:
        self._focal_unit_col = focal_unit_col
        self._year_col = year_col
        self._event_type_col = event_type_col
        self._topic_col = topic_col
        self._count_col = count_col
        self._percent_col = percent_col
        self._production_value = production_value
        self._impact_value = impact_value
        self._impact_suffix = impact_suffix

        self._df = pd.read_csv(long_csv)

        required = {focal_unit_col, year_col, event_type_col, topic_col, count_col, percent_col}
        missing = required - set(self._df.columns)
        if missing:
            raise ValueError(f"CSV is missing required columns: {missing}")

        self._df[year_col] = self._df[year_col].astype(str)
        self._units: List[str] = list(self._df[focal_unit_col].unique())

    def focal_units(self) -> List[str]:
        """Return all focal unit names found in the CSV."""
        return list(self._units)

    def get(self, focal_unit: str) -> CSVEvolutionWorkbook:
        """
        Return a CSVEvolutionWorkbook for a single focal unit.

        The returned instance is built from the already-loaded DataFrame  - 
        no additional disk I/O.
        """
        if focal_unit not in self._units:
            raise ValueError(
                f"focal_unit '{focal_unit}' not found. "
                f"Available: {self._units}"
            )
        return CSVEvolutionWorkbook.from_dataframe(
            self._df,
            focal_unit=focal_unit,
            focal_unit_col=self._focal_unit_col,
            impact_suffix=self._impact_suffix,
            topic_col=self._topic_col,
            count_col=self._count_col,
            percent_col=self._percent_col,
            year_col=self._year_col,
            event_type_col=self._event_type_col,
            production_value=self._production_value,
            impact_value=self._impact_value,
        )

    def common_periods(self, kind: Kind = "production") -> List[str]:
        """
        Return the intersection of periods across all focal units for a given
        event type, sorted chronologically.
        """
        common: Optional[set] = None
        for unit in self._units:
            ewb = self.get(unit)
            unit_periods = set(ewb.periods(kind))
            common = unit_periods if common is None else common & unit_periods
        if not common:
            return []
        return sorted(common, key=EvolutionWorkbook._period_sort_key)

    def evolution_matrices(
        self,
        hierarchy,
        *,
        focal_units: Optional[Sequence[str]] = None,
        kind: Kind = "impact",
        normalization_mode: str = "coverage",
        leaf_level_in_data: str = "micro",
        target_level: str = "meso",
        **kwargs,
    ) -> Dict[str, pd.DataFrame]:
        """
        Compute one evolution matrix per focal unit in a single call.

        Parameters
        ----------
        hierarchy:
            HierarchyIndex shared across all focal units.
        focal_units:
            Subset to compute.  None (default) = all units in the CSV.
        kind:
            "production" or "impact".
        normalization_mode, leaf_level_in_data, target_level, **kwargs:
            Forwarded to EvolutionWorkbook.evolution_matrix().

        Returns
        -------
        Dict mapping focal_unit -> normalized evolution DataFrame,
        in the order given by focal_units (or CSV insertion order when None).
        """
        units = list(focal_units) if focal_units is not None else self._units
        results: Dict[str, pd.DataFrame] = {}
        for unit in units:
            ewb = self.get(unit)
            results[unit] = ewb.evolution_matrix(
                hierarchy=hierarchy,
                leaf_level_in_data=leaf_level_in_data,
                target_level=target_level,
                kind=kind,
                normalization_mode=normalization_mode,
                **kwargs,
            )
        return results
