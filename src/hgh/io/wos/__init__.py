"""WoS plain-text file processing: merge, label, and compute indicators."""

from hgh.io.wos.reader import parse_wos_file, parse_c1
from hgh.io.wos.merge import collect_sources, merge_sources, merge_folder
from hgh.io.wos.label import label_file
from hgh.io.wos.indicators import compute_indicators, build_egonet
from hgh.io.wos.workbook import indicators_to_workbook
from hgh.io.wos.evolution import plot_evolution, plot_evolution_comparison

__all__ = [
    "parse_wos_file",
    "parse_c1",
    "collect_sources",
    "merge_sources",
    "merge_folder",
    "label_file",
    "compute_indicators",
    "build_egonet",
    "indicators_to_workbook",
    "plot_evolution",
    "plot_evolution_comparison",
]
