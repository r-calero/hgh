"""Single source of truth for the colors hgh assigns to hierarchy categories
(macro areas, or whatever the top level of a given taxonomy is called).

Nothing here assumes anything about what the categories are named or how
many of them exist -- colors are looked up by *position* (0-based index in
whatever order the caller's hierarchy lists its categories, typically the
row order of a taxonomy CSV), never by parsing meaning out of a label. That
is what lets the same palette serve a 10-macro taxonomy like Web of Science
Citation Topics and a hierarchy of any other size or naming convention: the
palette itself has no idea what "1 Clinical & Life Sciences" means, it only
knows "category at position 0".

Both hgh.viz.figure (HGH heatmap cell colors, row labels, macro
annotations, accent bars) and hgh.analytics.delta (delta-trend line colors)
import from here, so a category's identity color is the same wherever it
appears.
"""

from __future__ import annotations

from typing import List, Optional, Sequence

import plotly.colors as pc

# Ordered category-identity palette. Position in this list is what matters --
# category N (0-based) gets DEFAULT_COLORSCALES[N % len(...)], so the palette
# cycles gracefully for a hierarchy with more categories than colors defined
# here rather than raising or repeating awkwardly.
#
# The first 10 are the original hgh HGH heatmap palette (one ColorBrewer
# single-hue sequential scale per macro area, in Web of Science Citation
# Topics' own ontology order). Entries 11-26 extend the catalog to 26 total,
# picked from Plotly's other single-direction sequential scales (ColorBrewer
# 2-hue sequentials plus Plotly's native cmocean-derived sequentials),
# deliberately avoiding the diverging, cyclic, and rainbow-style scales that
# don't read as "one coherent color family" the way these do.
DEFAULT_COLORSCALES: List[str] = [
    "Blues", "Reds", "Greens", "Purples", "Oranges", "Greys", "YlGn", "YlOrRd", "PuBu", "BuGn",
    "bupu", "gnbu", "orrd", "pubugn", "purd", "rdpu", "ylgnbu", "ylorbr",
    "teal", "mint", "emrld", "amp", "burgyl", "peach", "purpor", "matter",
]

# Sample point (0-1 position along the colorscale) used for this palette
# entry's *identity* color -- the single swatch shown in row labels, macro
# name annotations, and accent bars/delta-trend lines. Deliberately NOT a
# flat 0.75 for every entry: several of these colorscales read as nearly the
# same hue at the same sample point (e.g. Greens/YlGn/BuGn all read as plain
# green at 0.75), so each point here was chosen to keep all 26 identity
# colors visually distinct from one another (see the accompanying commit /
# conversation notes for the search that produced these).
_SAMPLE_POINTS: List[float] = [
    0.75, 0.75, 0.85, 0.75, 0.75, 0.75, 0.35, 0.35, 0.35, 0.45,
    0.9, 0.65, 0.6, 0.8, 0.5, 0.3, 0.9, 0.9,
    0.9, 0.55, 0.9, 0.3, 0.75, 0.35, 0.7, 0.9,
]

# Flat qualitative alternative (matplotlib "tab10"), also positional. Offered
# as an opt-in alternative (hgh's --tab10-colors flags) for cases where the
# tuned sequential-family identity colors above are still hard to tell apart
# (e.g. many categories overlaid as thin lines in one chart) and a flatly
# categorical palette reads better, at the cost of matching nothing else in
# the toolkit's own visual language.
TAB10_PALETTE: List[str] = [
    "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd",
    "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22", "#17becf",
]


def sample_colorscale_color(colorscale: str, val: float = 0.75) -> str:
    """Return a CSS color sampled at ``val`` (0-1) from a named Plotly colorscale."""
    try:
        return pc.sample_colorscale(colorscale, [val])[0]
    except Exception:
        return "#888888"


def to_hex(color: str) -> str:
    """Convert a "#rrggbb" or "rgb(r, g, b)" color string to "#rrggbb" hex.

    A no-op passthrough for values already in hex (e.g. TAB10_PALETTE).
    Lossless: hex and "rgb(...)" are just two textual notations for the
    same three 0-255 channel values, so this never changes what the color
    actually is -- only its format, for consumers (like VOSviewer's JSON
    network format) that require hex specifically.
    """
    color = color.strip()
    if color.startswith("#"):
        return color
    r, g, b = (int(float(v)) for v in color.strip("rgb()").split(","))
    return f"#{r:02x}{g:02x}{b:02x}"


def colorscale_for_position(index: int, colorscales: Optional[Sequence[str]] = None) -> str:
    """The full sequential colorscale assigned to hierarchy position ``index``
    (0-based) -- used to paint HGH heatmap cells for that category."""
    scales = list(colorscales) if colorscales else DEFAULT_COLORSCALES
    return scales[index % len(scales)]


def color_for_position(
    index: int,
    colorscales: Optional[Sequence[str]] = None,
    use_tab10: bool = False,
    as_hex: bool = False,
) -> str:
    """The single identity color for hierarchy position ``index`` (0-based) --
    used for row/tick labels, macro name annotations, accent bars, and
    delta-trend lines. Cycles if index exceeds the palette length.

    use_tab10=True returns the flat categorical alternative instead (see
    TAB10_PALETTE) -- ignores ``colorscales`` since tab10 isn't colorscale-based.

    as_hex=True converts the result to "#rrggbb" (see to_hex) -- for
    consumers that require hex specifically (e.g. VOSviewer's JSON network
    format); the color itself is unchanged, only its notation.
    """
    if use_tab10:
        color = TAB10_PALETTE[index % len(TAB10_PALETTE)]
    else:
        scales = list(colorscales) if colorscales else DEFAULT_COLORSCALES
        i = index % len(scales)
        point = _SAMPLE_POINTS[i % len(_SAMPLE_POINTS)]
        color = sample_colorscale_color(scales[i], point)
    return to_hex(color) if as_hex else color


def ordered_unique(values: Sequence[str]) -> List[str]:
    """Distinct values from ``values``, in order of first appearance --
    the generic (taxonomy-agnostic) notion of "ontology order" that
    position-based coloring keys off of."""
    seen = set()
    out: List[str] = []
    for v in values:
        v = str(v)
        if v not in seen:
            seen.add(v)
            out.append(v)
    return out
