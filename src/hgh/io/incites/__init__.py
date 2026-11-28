"""Adapter for InCites Research Area exports (entity performance broken down by Citation Topic)."""

from hgh.io.incites.reader import load_incites_baseline, load_incites_topics, OntologyLevel
from hgh.io.incites.pipeline import build_hgh_incites_comparison
from hgh.io.workbook import normalize_to_baseline

__all__ = [
    "load_incites_topics",
    "load_incites_baseline",
    "OntologyLevel",
    "build_hgh_incites_comparison",
    "normalize_to_baseline",
]
