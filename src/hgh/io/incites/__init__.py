"""Adapter for InCites Research Area exports (entity performance broken down by Citation Topic)."""

from hgh.io.incites.reader import load_incites_topics, OntologyLevel
from hgh.io.incites.pipeline import build_hgh_incites_comparison

__all__ = [
    "load_incites_topics",
    "OntologyLevel",
    "build_hgh_incites_comparison",
]
