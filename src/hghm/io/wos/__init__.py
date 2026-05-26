"""WoS plain-text file processing: merge, label, and compute indicators."""

from hghm.io.wos.reader import parse_wos_file, parse_c1
from hghm.io.wos.merge import collect_sources, merge_sources, merge_folder
from hghm.io.wos.label import label_file
from hghm.io.wos.indicators import compute_indicators, build_egonet
from hghm.io.wos.workbook import indicators_to_workbook
from hghm.io.wos.evolution import plot_evolution, plot_evolution_comparison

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
