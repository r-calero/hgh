"""Parse InCites Research Area exports into the long-format table used by CSVEvolutionWorkbook.

An InCites export scoped to one entity of interest (e.g. BRICS) lists, per
Citation Topic row and publication year, a set of indicators (documents,
times cited, CNCI, percentile ranks, quartile shares, ...). Two reference
rows -- "Global Baseline" and "Baseline for All Items" -- report the same
indicators aggregated across the whole database rather than per topic; they
are not entity data and are dropped here.

Rows come at whichever level of the macro/meso/micro Citation Topics
ontology the export was generated at, identified by the numeric prefix of
the topic label (e.g. "2" macro, "2.62" meso, "2.62.14" micro).
"""

from __future__ import annotations

import re
import warnings
from pathlib import Path
from typing import Literal, Optional, Union

import pandas as pd

OntologyLevel = Literal["macro", "meso", "micro"]

BASELINE_NAMES = frozenset({"Global Baseline", "Baseline for All Items"})

_EXPECTED_DOTS = {"macro": 0, "meso": 1, "micro": 2}
_LEADING_NUMBER = re.compile(r"^(\d+(?:\.\d+)*)")


def load_incites_topics(
    path: Union[str, Path],
    *,
    entity_label: str,
    indicator: str,
    ontology_level: OntologyLevel = "meso",
    event_type: str = "production",
    topic_col: str = "Name",
    year_col: str = "Publication Year",
    taxonomy: Union[str, Path, None] = None,
) -> pd.DataFrame:
    """
    Read an InCites Research Area export and return a long-format table with
    columns ``focal_unit, year, event_type, topic, count, percent`` -- the
    schema expected by ``CSVEvolutionWorkbook.from_dataframe``.

    Parameters
    ----------
    path:
        InCites export CSV.
    entity_label:
        Name to assign to every row (e.g. "BRICS", "G7"); the export itself
        does not carry the entity name, only its filtered results.
    indicator:
        Column to use as the cell value (e.g. "Web of Science Documents",
        "Category Normalized Citation Impact", "% Documents in Top 10%").
        Written to both `count` and `percent`, since InCites indicators
        don't split naturally into that pair; downstream code selects one
        via `value_field`.
    ontology_level:
        Citation Topics level the export rows are aggregated at. Used only
        to sanity-check the topic labels; pass it on as `leaf_level_in_data`
        / `row_level` when building the evolution matrix.
    event_type:
        Bucket to load the rows into ("production" or "impact" by
        convention, but any label accepted by the target workbook works).
    topic_col, year_col:
        Column names in the export (InCites default headers).
    taxonomy:
        Optional taxonomy CSV (macro,meso,micro columns). WoS periodically
        renames topics without changing their numeric code, so a label like
        "1.154 Critical Care Management" in an export can correspond to
        "1.154 Assisted Ventilation" in a taxonomy snapshot from a different
        year. When given, rows are re-keyed to the taxonomy's canonical
        label by numeric code, so the exact-string join used downstream
        (HierarchyIndex) doesn't silently drop them. Codes with no match in
        the taxonomy are dropped with a warning instead of failing later,
        silently, at the reindex step.

    "Global Baseline" and "Baseline for All Items" rows are dropped: they
    are flat, topic-less reference rows, and indicators such as CNCI are
    already normalized against each topic's own world baseline, so no
    baseline row is needed to read a single entity's values against the
    world average.
    """
    if ontology_level not in _EXPECTED_DOTS:
        raise ValueError(f"ontology_level must be one of {sorted(_EXPECTED_DOTS)}, got {ontology_level!r}")

    path = Path(path)
    df = pd.read_csv(path, encoding="utf-8-sig")
    df.columns = [c.strip() for c in df.columns]

    missing = {topic_col, year_col, indicator} - set(df.columns)
    if missing:
        raise ValueError(f"{path} is missing columns: {sorted(missing)}")

    df = df[~df[topic_col].isin(BASELINE_NAMES)].copy()
    if df.empty:
        raise ValueError(f"{path}: no topic rows left after dropping baseline rows")

    df[topic_col] = df[topic_col].str.strip()
    _warn_on_level_mismatch(df[topic_col], ontology_level, path)

    if taxonomy is not None:
        df = _canonicalize_to_taxonomy(df, topic_col, taxonomy, ontology_level, path)

    value = pd.to_numeric(df[indicator], errors="coerce")

    return pd.DataFrame({
        "focal_unit": entity_label,
        "year": df[year_col].astype(str),
        "event_type": event_type,
        "topic": df[topic_col],
        "count": value,
        "percent": value,
    })


def load_incites_baseline(
    path: Union[str, Path],
    indicator: str,
    *,
    baseline_name: str = "Global Baseline",
    topic_col: str = "Name",
    year_col: str = "Publication Year",
) -> pd.Series:
    """
    Return the yearly world reference value of one indicator, read from the
    baseline rows that load_incites_topics() drops.

    The result is indexed by year as a string (matching evolution matrix
    columns) and named after the indicator. ``baseline_name`` selects which
    reference row to use: "Global Baseline" (default) or
    "Baseline for All Items".
    """
    if baseline_name not in BASELINE_NAMES:
        raise ValueError(f"baseline_name must be one of {sorted(BASELINE_NAMES)}, got {baseline_name!r}")

    path = Path(path)
    df = pd.read_csv(path, encoding="utf-8-sig")
    df.columns = [c.strip() for c in df.columns]

    missing = {topic_col, year_col, indicator} - set(df.columns)
    if missing:
        raise ValueError(f"{path} is missing columns: {sorted(missing)}")

    rows = df[df[topic_col].astype(str).str.strip() == baseline_name]
    if rows.empty:
        raise ValueError(f"{path}: no '{baseline_name}' rows found")

    values = pd.to_numeric(rows[indicator], errors="coerce")
    series = pd.Series(values.values, index=rows[year_col].astype(str).values, name=indicator)
    if series.index.duplicated().any():
        raise ValueError(f"{path}: more than one '{baseline_name}' row for the same year")
    return series.sort_index()


def _canonicalize_to_taxonomy(
    df: pd.DataFrame,
    topic_col: str,
    taxonomy: Union[str, Path],
    ontology_level: OntologyLevel,
    path: Path,
) -> pd.DataFrame:
    tax_df = pd.read_csv(taxonomy)
    if ontology_level not in tax_df.columns:
        raise ValueError(f"{taxonomy}: missing column '{ontology_level}'")

    code_to_label: dict[str, str] = {}
    for label in tax_df[ontology_level].dropna().astype(str).str.strip().unique():
        code = _code(label)
        if code:
            code_to_label.setdefault(code, label)

    codes = df[topic_col].map(_code)
    canonical = codes.map(code_to_label)

    unmatched = sorted(df.loc[canonical.isna(), topic_col].unique())
    if unmatched:
        warnings.warn(
            f"{path}: {len(unmatched)} topic(s) have a code not found in {taxonomy} "
            f"(dropped): {unmatched[:5]}",
            stacklevel=2,
        )

    df = df.loc[canonical.notna()].copy()
    df[topic_col] = canonical.loc[df.index]
    return df


def _code(label: str) -> Optional[str]:
    m = _LEADING_NUMBER.match(label.strip())
    return m.group(1) if m else None


def _leading_dots(label: str) -> int:
    code = _code(label)
    return code.count(".") if code else -1


def _warn_on_level_mismatch(topics: pd.Series, ontology_level: OntologyLevel, path: Path) -> None:
    expected = _EXPECTED_DOTS[ontology_level]
    sample = topics.dropna().unique()[:20]
    mismatched = [t for t in sample if _leading_dots(t) != expected]
    if mismatched:
        warnings.warn(
            f"{path}: {len(mismatched)}/{len(sample)} sampled topic labels don't look like "
            f"ontology_level='{ontology_level}' (expected {expected} dot(s) in the numeric "
            f"prefix), e.g. {mismatched[:3]!r}",
            stacklevel=2,
        )
