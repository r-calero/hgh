from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterator, List, Literal, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

Kind = Literal["production", "impact"]

# Preserves empty years in CSV round-trips without contributing to the matrix.
_EMPTY_PERIOD_TOPIC = "__empty__"
ValueField = Literal["count", "percent"]

# Supported normalization modes
NormMode = Literal[
    "auto",
    "max_row",           # N2: each term divided by its max across periods
    "max_observed_row",  # N2b: divided by max number of observed micro-topics
    "period_max",        # N2 alt: each period divided by its max
    "coverage",          # N1: impacted/possible (requires depth>=3, target != leaf)
    "hill",              # N3: normalized Hill number (requires depth>=3, target != leaf)
    "impacted_max_row",  # N4: (#impacted in period) / (max #impacted in span) per term
    "raw",               # N5: pass the aggregated value through unscaled (already-normalized indicators, e.g. CNCI)
    "relative_log",      # N6: log(value / relative_baseline) / log(relative_log_base), NaN where no data
    "period_share",      # N7: each term divided by the sum over all terms in its period (portfolio share)
    "baseline",          # N8: each period divided by a reference value for that period (e.g. world level)
]


def normalize_period_share(matrix: pd.DataFrame) -> pd.DataFrame:
    """
    Divide every column (period) of a matrix by its sum over all rows, so
    each value becomes the row's share (0-1) of that period's total.
    Periods whose total is 0 stay at 0.
    """
    denom = matrix.sum(axis=0).replace(0, np.nan)
    return matrix.div(denom, axis=1).fillna(0.0)


def normalize_to_baseline(matrix: pd.DataFrame, baseline: pd.Series) -> pd.DataFrame:
    """
    Divide every column (period) of a matrix by that period's reference
    value, so 1.0 means "equal to the reference" in every period.

    ``baseline`` is indexed by period; labels are compared as strings.
    Raises if a period has no reference value or a zero/NaN one.
    """
    cols = [str(c) for c in matrix.columns]
    base = baseline.copy()
    base.index = base.index.astype(str)

    missing = [c for c in cols if c not in base.index]
    if missing:
        raise ValueError(f"baseline has no value for period(s): {missing}")
    values = base.loc[cols].astype(float)
    bad = values.index[(values == 0) | values.isna()].tolist()
    if bad:
        raise ValueError(f"baseline is zero or missing for period(s): {bad}")

    return matrix.div(values.values, axis=1)


@dataclass(frozen=True)
class SheetBlock:
    period: str
    kind: Kind
    df: pd.DataFrame


class EvolutionWorkbook:
    """
    Reads an Excel file with period-based sheets:
      - 'YYYY'   -> production
      - 'YYYY_c' -> impact

    Each sheet must have columns: topic, count, percent.

    Backward-compatible attributes:
      - wb.production: dict[period -> DataFrame]
      - wb.impact:     dict[period -> DataFrame]
    """

    def __init__(
        self,
        excel_path: Union[str, Path],
        *,
        impact_suffix: str = "_c",
        topic_col: str = "topic",
        count_col: str = "count",
        percent_col: str = "percent",
    ) -> None:
        self.excel_path = Path(excel_path)
        self.impact_suffix = impact_suffix
        self.topic_col = topic_col
        self.count_col = count_col
        self.percent_col = percent_col

        self.production: Dict[str, pd.DataFrame] = {}
        self.impact: Dict[str, pd.DataFrame] = {}

        self._load()

    # ---- load / parse ----

    @staticmethod
    def _period_sort_key(p: str) -> Tuple[int, str]:
        """Natural sort: numeric periods sort as integers, others lexicographically."""
        try:
            return (0, f"{int(p):09d}")
        except (ValueError, TypeError):
            return (1, p)

    def _load(self) -> None:
        xls = pd.ExcelFile(self.excel_path)
        for sheet in xls.sheet_names:
            df = pd.read_excel(self.excel_path, sheet_name=sheet)

            required = {self.topic_col, self.count_col, self.percent_col}
            if required - set(df.columns):
                continue  # skip sheets missing required columns (e.g. metadata)

            df = df[[self.topic_col, self.count_col, self.percent_col]].copy()

            if sheet.endswith(self.impact_suffix):
                period = sheet[: -len(self.impact_suffix)]
                self.impact[str(period)] = df
            elif self._is_pure_year(sheet):
                self.production[str(sheet)] = df
            # ignore sheets with other suffixes (e.g. "2008_wc")

    @staticmethod
    def _is_pure_year(sheet_name: str) -> bool:
        """Return True only for bare 4-digit year sheets (e.g. '2008', not '2008_wc')."""
        sheet_name = str(sheet_name).strip()
        if len(sheet_name) == 4 and sheet_name.isdigit():
            return 1900 <= int(sheet_name) <= 2100
        return False

    # ---- iteration helpers ----

    def periods(self, kind: Kind) -> List[str]:
        d = self.production if kind == "production" else self.impact
        return sorted(d.keys(), key=self._period_sort_key)

    def iter_blocks(self, kind: Kind) -> Iterator[SheetBlock]:
        d = self.production if kind == "production" else self.impact
        for p in self.periods(kind):
            yield SheetBlock(period=p, kind=kind, df=d[p])

    # ---- evolution matrix ----

    def evolution_matrix(
        self,
        *,
        hierarchy,
        leaf_level_in_data: str,
        target_level: str,
        kind: Kind,
        value_field: ValueField = "count",
        normalization_mode: NormMode = "auto",
        hill_q: float = 1.0,
        hill_base: str = "possible",
        drop_all_zero_rows: bool = False,
        relative_baseline: float = 1.0,
        relative_log_base: float = 2.0,
        baseline: Optional[pd.Series] = None,
    ) -> pd.DataFrame:
        """
        Return a normalized matrix with shape (target_level_terms, periods),
        values in [0, 1] (except for "raw", "relative_log" and "baseline",
        which are left unclipped since they carry an unbounded indicator).

        normalization_mode="period_share": each value divided by the sum of
        its period over all target terms, i.e. the term's share of that
        period's total (0-1). Meant for additive measures such as document
        or citation counts, where it removes the overall growth of the
        entity; it is not meaningful for rates or ratios (CNCI, percentages).

        normalization_mode="baseline": each period divided by
        ``baseline[period]`` (required), e.g. the world value of the same
        indicator, so 1.0 means "equal to the reference". Leave already
        reference-normalized indicators such as CNCI in "raw" instead. See
        normalize_to_baseline() and hgh.io.incites.load_incites_baseline().

        relative_baseline, relative_log_base only apply to
        normalization_mode="relative_log": the matrix becomes
        log(value / relative_baseline) / log(relative_log_base), with cells
        equal to 0.0 (no data that period, from the reindex fill) turned into
        NaN instead -- this assumes the source indicator can never
        legitimately be exactly 0 (true for a ratio like CNCI).

        The ``hierarchy`` object must expose:
          - hierarchy.levels
          - hierarchy.ancestors_map(term, level=...) -> dict[level -> ancestor_term]
          - hierarchy.descendants(term, level=..., to_level=...) -> list[leaf_terms]
          - hierarchy.terms_in_level(level, sort="none") -> list[str]  (ontology order)
        """
        blocks = list(self.iter_blocks(kind))
        if not blocks:
            raise ValueError(f"No sheets for kind='{kind}'")

        periods = self.periods(kind)
        depth = len(getattr(hierarchy, "levels", ()))

        if normalization_mode == "auto":
            normalization_mode = "max_row" if depth <= 2 else "coverage"
        if normalization_mode == "baseline" and baseline is None:
            raise ValueError("normalization_mode='baseline' requires a baseline series indexed by period")

        weight_col = self.count_col if value_field == "count" else self.percent_col

        long_rows: List[Tuple[str, str, float]] = []
        composition: Dict[str, Dict[str, List[Tuple[str, float]]]] = {}

        for blk in blocks:
            t = blk.period
            df = blk.df

            for _, row in df.iterrows():
                leaf = str(row[self.topic_col]).strip()
                if leaf == _EMPTY_PERIOD_TOPIC:
                    continue
                w = float(row[weight_col])

                if leaf_level_in_data == target_level:
                    g = leaf
                else:
                    try:
                        anc = hierarchy.ancestors_map(leaf, level=leaf_level_in_data)
                        g = anc.get(target_level)
                    except (KeyError, AttributeError):
                        g = None

                if not g:
                    continue

                long_rows.append((g, t, w))
                composition.setdefault(t, {}).setdefault(g, []).append((leaf, w))

        if not long_rows:
            raise ValueError(
                "No mappable rows were produced "
                "(check leaf_level_in_data/target_level and hierarchy)."
            )

        mat = (
            pd.DataFrame(long_rows, columns=["term", "period", "value"])
            .groupby(["term", "period"], as_index=False)["value"]
            .sum()
            .pivot(index="term", columns="period", values="value")
            .fillna(0.0)
        ).reindex(columns=periods, fill_value=0.0)

        # Include ALL target terms in ontology order (missing ones get 0)
        try:
            all_target_terms = hierarchy.terms_in_level(target_level, sort="none")
        except (KeyError, AttributeError):
            all_target_terms = list(mat.index)

        mat = mat.reindex(index=all_target_terms, fill_value=0.0)

        if normalization_mode == "raw":
            out = mat.copy()

        elif normalization_mode == "relative_log":
            with np.errstate(divide="ignore", invalid="ignore"):
                log_vals = np.log(mat.values / relative_baseline) / np.log(relative_log_base)
            log_vals = np.where(mat.values > 0, log_vals, np.nan)
            out = pd.DataFrame(log_vals, index=mat.index, columns=mat.columns)

        elif normalization_mode == "max_row":
            out = self._norm_max_row(mat)

        elif normalization_mode == "max_observed_row":
            if depth <= 2 or target_level == leaf_level_in_data:
                raise ValueError(
                    "max_observed_row requires depth>=3 and target_level != leaf_level_in_data"
                )
            out = self._norm_max_observed_row(
                composition=composition, periods=periods, target_terms=list(mat.index)
            )

        elif normalization_mode == "period_max":
            out = self._norm_period_max(mat)

        elif normalization_mode == "period_share":
            out = normalize_period_share(mat)

        elif normalization_mode == "baseline":
            out = normalize_to_baseline(mat, baseline)

        elif normalization_mode == "impacted_max_row":
            if depth <= 2 or target_level == leaf_level_in_data:
                raise ValueError(
                    "impacted_max_row requires depth>=3 and target_level != leaf_level_in_data"
                )
            out = self._norm_impacted_max_row(
                composition=composition, periods=periods, target_terms=list(mat.index)
            )

        elif normalization_mode == "coverage":
            if depth <= 2 or target_level == leaf_level_in_data:
                raise ValueError(
                    "coverage requires depth>=3 and target_level != leaf_level_in_data"
                )
            out = self._norm_coverage(
                composition=composition,
                hierarchy=hierarchy,
                leaf_level=leaf_level_in_data,
                target_level=target_level,
                periods=periods,
                target_terms=list(mat.index),
            )

        elif normalization_mode == "hill":
            if depth <= 2 or target_level == leaf_level_in_data:
                raise ValueError(
                    "hill requires depth>=3 and target_level != leaf_level_in_data"
                )
            out = self._norm_hill(
                composition=composition,
                hierarchy=hierarchy,
                leaf_level=leaf_level_in_data,
                target_level=target_level,
                periods=periods,
                target_terms=list(mat.index),
                q=float(hill_q),
                base=str(hill_base),
            )

        else:
            raise ValueError(f"Unknown normalization_mode='{normalization_mode}'")

        out = out.reindex(index=mat.index, columns=periods, fill_value=0.0)

        if drop_all_zero_rows:
            out = out.loc[~(out.sum(axis=1) == 0.0)]

        if normalization_mode in ("raw", "relative_log", "baseline"):
            return out

        return out.clip(0.0, 1.0)

    # ---- I/O helpers ----

    def to_long_csv(
        self,
        out_path: Union[str, Path],
        *,
        focal_unit: str = "",
        event_types: Optional[Sequence[Kind]] = None,
        fill_empty_years: bool = False,
    ) -> Path:
        """
        Export production and/or impact data to a long-format CSV.

        Output columns: [focal_unit,] year, event_type, <topic_col>, <count_col>, <percent_col>.
        focal_unit column is omitted when the argument is empty.
        The file can be reloaded with CSVEvolutionWorkbook.

        Empty-sheet years always produce a placeholder row so they survive as
        zero columns after a round-trip.  fill_empty_years=True additionally
        fills numeric year gaps within the observed range.
        """
        out_path = Path(out_path)
        kinds: List[Kind] = list(event_types) if event_types is not None else (
            (["production"] if self.production else [])
            + (["impact"] if self.impact else [])
        )

        rows = []
        for kind in kinds:
            d = self.production if kind == "production" else self.impact
            known_periods = self.periods(kind)

            if fill_empty_years:
                numeric = sorted(int(p) for p in known_periods if str(p).isdigit())
                all_periods = (
                    [str(y) for y in range(numeric[0], numeric[-1] + 1)]
                    if numeric else list(known_periods)
                )
            else:
                all_periods = list(known_periods)

            for period in all_periods:
                df = d.get(period)
                if df is None or df.empty:
                    entry: dict = {}
                    if focal_unit:
                        entry["focal_unit"] = focal_unit
                    entry["year"] = period
                    entry["event_type"] = kind
                    entry[self.topic_col] = _EMPTY_PERIOD_TOPIC
                    entry[self.count_col] = 0
                    entry[self.percent_col] = 0.0
                    rows.append(entry)
                else:
                    for _, row in df.iterrows():
                        entry = {}
                        if focal_unit:
                            entry["focal_unit"] = focal_unit
                        entry["year"] = period
                        entry["event_type"] = kind
                        entry[self.topic_col] = row[self.topic_col]
                        entry[self.count_col] = row[self.count_col]
                        entry[self.percent_col] = row[self.percent_col]
                        rows.append(entry)

        pd.DataFrame(rows).to_csv(out_path, index=False)
        return out_path

    def to_meso_year_csv(
        self,
        out_path: Union[str, Path],
        *,
        hierarchy,
        leaf_level: str,
        target_level: str,
        macro_level: Optional[str] = None,
        focal_unit: str = "",
        event_types: Optional[Sequence[Kind]] = None,
    ) -> Path:
        """
        Export aggregated meso-year data to CSV.

        Each row represents one meso topic for one period with:
          count_sum            -  sum of raw counts for the meso in that period
          impacted_microtopics  -  number of distinct active leaves under the meso

        Requires hierarchy to resolve leaf -> target_level (meso) and optionally
        leaf -> macro_level ancestors.
        """
        out_path = Path(out_path)
        kinds: List[Kind] = list(event_types) if event_types is not None else (
            (["production"] if self.production else [])
            + (["impact"] if self.impact else [])
        )

        rows = []
        for kind in kinds:
            for blk in self.iter_blocks(kind):
                meso_agg: Dict[str, dict] = {}
                for _, row in blk.df.iterrows():
                    leaf = str(row[self.topic_col]).strip()
                    count = float(row[self.count_col])
                    try:
                        anc = hierarchy.ancestors_map(leaf, level=leaf_level)
                        meso = anc.get(target_level)
                        macro = anc.get(macro_level) if macro_level else None
                    except (KeyError, AttributeError):
                        continue
                    if not meso:
                        continue
                    if meso not in meso_agg:
                        meso_agg[meso] = {"count_sum": 0.0, "leaves": set(), "macro": macro}
                    meso_agg[meso]["count_sum"] += count
                    if count > 0:
                        meso_agg[meso]["leaves"].add(leaf)

                for meso, agg in meso_agg.items():
                    entry: dict = {}
                    if focal_unit:
                        entry["focal_unit"] = focal_unit
                    entry["year"] = blk.period
                    entry["event_type"] = kind
                    if macro_level:
                        entry["macro_topic_id"] = agg["macro"] or ""
                    entry["meso_topic_id"] = meso
                    entry["count_sum"] = agg["count_sum"]
                    entry["impacted_microtopics"] = len(agg["leaves"])
                    rows.append(entry)

        pd.DataFrame(rows).to_csv(out_path, index=False)
        return out_path

    def to_excel(self, out_path: Union[str, Path]) -> Path:
        """
        Write production and impact data back to an Excel file.

        Sheet naming follows the same convention used by _load():
          production period -> sheet named '<period>'
          impact period     -> sheet named '<period><impact_suffix>'
        """
        out_path = Path(out_path)
        with pd.ExcelWriter(out_path, engine="openpyxl") as writer:
            for period in self.periods("production"):
                self.production[period].to_excel(writer, sheet_name=period, index=False)
            for period in self.periods("impact"):
                sheet = f"{period}{self.impact_suffix}"
                self.impact[period].to_excel(writer, sheet_name=sheet, index=False)
        return out_path

    # ---- batch helper ----

    def batch_evolution_matrices(
        self,
        hierarchy,
        normalizations: Sequence[str],
        measures: Sequence[str] = ("production", "impact"),
        *,
        target_level: str,
        leaf_level_in_data: str,
        **kwargs,
    ) -> Dict[Tuple[str, str], pd.DataFrame]:
        """
        Compute multiple (measure, normalization) matrices in one call.

        The workbook is already loaded (``self``). The hierarchy is passed once
        and reused for every combination, avoiding repeated file I/O.

        Returns a dict keyed by ``(measure, normalization) -> DataFrame``.
        """
        results: Dict[Tuple[str, str], pd.DataFrame] = {}
        for measure in measures:
            for norm in normalizations:
                results[(measure, norm)] = self.evolution_matrix(
                    hierarchy=hierarchy,
                    leaf_level_in_data=leaf_level_in_data,
                    target_level=target_level,
                    kind=measure,
                    normalization_mode=norm,
                    **kwargs,
                )
        return results

    # ---- normalization methods ----

    def _norm_max_observed_row(
        self,
        *,
        composition: Dict[str, Dict[str, List[Tuple[str, float]]]],
        periods: List[str],
        target_terms: List[str],
    ) -> pd.DataFrame:
        """
        N2b: K_{g,t} = number of distinct leaves with w>0 under g in period t.
        Normalized by max_t K_{g,t} per term.
        """
        k_mat = pd.DataFrame(0.0, index=target_terms, columns=periods)
        for t in periods:
            comp_t = composition.get(t, {})
            for g in target_terms:
                items = comp_t.get(g, [])
                if items:
                    k_mat.at[g, t] = float(len({lf for lf, w in items if float(w) > 0.0}))

        denom = k_mat.max(axis=1).replace(0, np.nan)
        return k_mat.div(denom, axis=0).fillna(0.0)

    @staticmethod
    def _norm_max_row(mat: pd.DataFrame) -> pd.DataFrame:
        """N2: divide each term by its maximum across all periods."""
        denom = mat.max(axis=1).replace(0, np.nan)
        return mat.div(denom, axis=0).fillna(0.0)

    @staticmethod
    def _norm_period_max(mat: pd.DataFrame) -> pd.DataFrame:
        """N2 alt: divide each period by its maximum across all terms."""
        denom = mat.max(axis=0).replace(0, np.nan)
        return mat.div(denom, axis=1).fillna(0.0)


    def _norm_impacted_max_row(
        self,
        *,
        composition: Dict[str, Dict[str, List[Tuple[str, float]]]],
        periods: List[str],
        target_terms: List[str],
    ) -> pd.DataFrame:
        """
        N4: K_{g,t} = number of distinct active leaves under g in period t.
        Normalized by max_t K_{g,t} per term.
        """
        k_mat = pd.DataFrame(0.0, index=target_terms, columns=periods)
        for t in periods:
            comp_t = composition.get(t, {})
            for g in target_terms:
                items = comp_t.get(g, [])
                if items:
                    k_mat.at[g, t] = float(len({lf for lf, w in items if float(w) > 0.0}))

        denom = k_mat.max(axis=1).replace(0, np.nan)
        return k_mat.div(denom, axis=0).fillna(0.0)

    def _norm_coverage(
        self,
        *,
        composition: Dict[str, Dict[str, List[Tuple[str, float]]]],
        hierarchy,
        leaf_level: str,
        target_level: str,
        periods: List[str],
        target_terms: List[str],
    ) -> pd.DataFrame:
        """N1: coverage = distinct active leaves / possible leaves under g."""
        Sg: Dict[str, int] = {}
        for g in target_terms:
            try:
                leaves = hierarchy.descendants(g, level=target_level, to_level=leaf_level)
                Sg[g] = max(len(leaves), 1)
            except (KeyError, AttributeError):
                Sg[g] = 1

        out = pd.DataFrame(0.0, index=target_terms, columns=periods)
        for t in periods:
            comp_t = composition.get(t, {})
            for g in target_terms:
                items = comp_t.get(g, [])
                if items:
                    K = float(len({lf for lf, w in items if float(w) > 0.0}))
                    out.at[g, t] = min(K / float(Sg[g]), 1.0)
        return out

    @staticmethod
    def _hill_number(p: np.ndarray, q: float) -> float:
        p = p[p > 0]
        if p.size == 0:
            return 0.0
        if q == 1:
            return float(np.exp(-np.sum(p * np.log(p))))
        if q == 0:
            return float(p.size)
        return float((np.sum(p**q)) ** (1.0 / (1.0 - q)))

    def _norm_hill(
        self,
        *,
        composition: Dict[str, Dict[str, List[Tuple[str, float]]]],
        hierarchy,
        leaf_level: str,
        target_level: str,
        periods: List[str],
        target_terms: List[str],
        q: float,
        base: str = "possible",
    ) -> pd.DataFrame:
        """N3: Hill diversity number normalized by possible or observed leaf count."""
        base = base.lower().strip()
        if base not in ("possible", "observed"):
            raise ValueError("hill_base must be 'possible' or 'observed'")

        Sg: Dict[str, int] = {}
        for g in target_terms:
            try:
                leaves = hierarchy.descendants(g, level=target_level, to_level=leaf_level)
                Sg[g] = max(len(leaves), 1)
            except (KeyError, AttributeError):
                Sg[g] = 1

        out = pd.DataFrame(0.0, index=target_terms, columns=periods)
        for t in periods:
            comp_t = composition.get(t, {})
            for g in target_terms:
                items = comp_t.get(g, [])
                if not items:
                    continue

                agg: Dict[str, float] = {}
                for leaf, w in items:
                    w = float(w)
                    if w > 0.0:
                        agg[leaf] = agg.get(leaf, 0.0) + w

                if not agg:
                    continue

                wv = np.array(list(agg.values()), dtype=float)
                p = wv / wv.sum()
                Dq = self._hill_number(p, q)
                denom = float(Sg.get(g, 1)) if base == "possible" else float(len(agg))
                out.at[g, t] = 0.0 if denom <= 0 else min(Dq / denom, 1.0)

        return out
