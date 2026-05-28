"""
Demo 3: Analytics  -  Comparing Production and Impact
====================================================

Builds on Demo 2. Applies three analytics modules to the evolution matrices:

  DeltaAnalyzer
    Cell-by-cell difference: production_coverage - impact_coverage.
    Answers: which fields produce more than they are cited (or vice versa)?
    When did the gap emerge? Which meso topics drive it?

  TemporalDynamicsAnalyzer
    Pivot years, adoption waves, and trend classification (rising / stable /
    falling / intermittent) applied to the production matrix.

  PersistenceAnalyzer
    Classifies each meso topic as Core / Emerging / Sporadic based on how
    consistently it appears across the time span.  Applied to impact matrix.

All outputs (CSV + interactive HTML) are written to demo_output/.

Run
---
  python docs/demo_3_analytics.py
  (run demo_1 or demo_2 first, or let this script regenerate the data)
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).parent))

import pandas as pd
from _demo_data import generate_demo_files, get_classification_df

from hghm import EvolutionWorkbook, HierarchyIndex
from hghm.analytics.delta import DeltaAnalyzer, plot_delta_heatmap, plot_dominance_map
from hghm.analytics.temporal import (
    TemporalDynamicsAnalyzer,
    plot_pivot_years,
    plot_trend_distribution,
)
from hghm.analytics.persistence import (
    PersistenceAnalyzer,
    plot_persistence_bands,
    plot_classification_pie,
)

OUT = Path("demo_output")
OUT.mkdir(exist_ok=True)

# ---------------------------------------------------------------------------
# Load or compute matrices
# ---------------------------------------------------------------------------
taxonomy_path, wb_path = generate_demo_files(OUT)

csv_prod   = OUT / "matrix_production_coverage.csv"
csv_impact = OUT / "matrix_impact_coverage.csv"

if csv_prod.exists() and csv_impact.exists():
    matrix_production = pd.read_csv(csv_prod, index_col=0)
    matrix_impact     = pd.read_csv(csv_impact, index_col=0)
    print("Loaded cached matrices.")
else:
    wb = EvolutionWorkbook(wb_path)
    hier = HierarchyIndex.from_csv(taxonomy_path, levels=["macro", "meso", "micro"])
    shared = dict(hierarchy=hier, leaf_level_in_data="micro",
                  target_level="meso", normalization_mode="coverage")
    matrix_production = wb.evolution_matrix(**shared, kind="production")
    matrix_impact     = wb.evolution_matrix(**shared, kind="impact")
    matrix_production.to_csv(csv_prod)
    matrix_impact.to_csv(csv_impact)
    print("Computed and cached matrices.")

print(f"  Production: {matrix_production.shape}")
print(f"  Impact:     {matrix_impact.shape}")
print()


# ===========================================================================
# ANALYSIS 1: DeltaAnalyzer  -  Production vs Impact
# ===========================================================================
print("=" * 60)
print("Analysis 1: DeltaAnalyzer")
print("=" * 60)
print()
print("  delta[meso, year] = production_coverage - impact_coverage")
print("  +value -> production leads (field is produced before it is cited)")
print("  -value -> impact leads    (citations arrive faster than production)")
print()

delta = DeltaAnalyzer(
    matrix_production, matrix_impact,
    ct1_label="Production",
    ct2_label="Impact",
    tie_threshold=0.02,
)

stats = delta.summary_stats()
print(f"  Production leads : {stats['ct1_leads_pct']:.1f}% of (meso x year) cells")
print(f"  Impact leads     : {stats['ct2_leads_pct']:.1f}% of (meso x year) cells")
print(f"  Mean delta       : {stats['mean_delta']:+.4f}")
print(f"  Std delta        : {stats['std_delta']:.4f}")
print(f"  Max production advantage : +{stats['max_ct1_advantage']:.4f}")
print(f"  Max impact advantage     : +{stats['max_ct2_advantage']:.4f}")
print()

# Which meso topics consistently show impact leading production?
dom_meso = delta.dominance_by_meso()
print("  Top 3 meso topics where IMPACT leads production (most cells):")
top = dom_meso.nlargest(3, "ct2_leads").reset_index(drop=True)
print(top[["meso", "ct1_leads", "ct2_leads", "mean_delta"]].to_string(index=False))
print()

# Trend over time
dom_period = delta.dominance_by_period()
print("  Dominance by year:")
print(dom_period.to_string(index=False))
print()

# Save
delta.delta.to_csv(OUT / "a1_delta_matrix.csv")
delta.dominance.to_csv(OUT / "a1_dominance_matrix.csv")
dom_meso.to_csv(OUT / "a1_dominance_by_meso.csv", index=False)
dom_period.to_csv(OUT / "a1_dominance_by_period.csv", index=False)
delta.top_differences(10).to_csv(OUT / "a1_top_differences.csv", index=False)
plot_delta_heatmap(delta.delta, "Production", "Impact", OUT / "a1_delta_heatmap.html")
plot_dominance_map(delta.dominance, "Production", "Impact", OUT / "a1_dominance_map.html")

print(f"  saved: {OUT / 'a1_delta_heatmap.html'}  (diverging colors: red=prod leads, blue=impact leads)")
print(f"  saved: {OUT / 'a1_dominance_map.html'}   (discrete: +1=prod, 0=tie, -1=impact)")
print()


# ===========================================================================
# ANALYSIS 2: TemporalDynamicsAnalyzer  -  Growth Patterns in Production
# ===========================================================================
print("=" * 60)
print("Analysis 2: TemporalDynamicsAnalyzer (Production)")
print("=" * 60)
print()
print("  Pivot years: year-over-year active topic count change >= 20%")
print("  Trends:      per-meso classification over the full span")
print()

temporal = TemporalDynamicsAnalyzer(
    matrix_production,
    ct_label="Production",
    active_threshold=0.05,       # meso is 'active' if coverage >= 5%
    pivot_threshold_pct=20.0,    # flag years where active count shifts >= 20%
    wave_min_entries=3,
)

metrics = temporal.aggregate_metrics()
print(f"  Expansion pivot years   : {metrics['pivot_years_expansion']}")
print(f"  Contraction pivot years : {metrics['pivot_years_contraction']}")
print(f"  Adoption waves          : {metrics['adoption_waves']}")
print(f"  Active mesos (first year) : {metrics['initial_active_count']}")
print(f"  Active mesos (last year)  : {metrics['final_active_count']}")
print()

trends = temporal.compute_trends()
print("  Trend distribution:")
print(trends["trend_direction"].value_counts().to_string())
print()

print("  Activity timeline (active meso count per year):")
timeline = temporal.activity_timeline()
print(timeline[["period", "active_count", "mean_coverage"]].to_string(index=False))
print()

# Save
temporal.detect_pivot_years().to_csv(OUT / "a2_pivot_years.csv", index=False)
trends.to_csv(OUT / "a2_trends.csv", index=False)
timeline.to_csv(OUT / "a2_activity_timeline.csv", index=False)
temporal.growth_rates().to_csv(OUT / "a2_growth_rates.csv", index=False)
plot_pivot_years(temporal.detect_pivot_years(), "Production", OUT / "a2_pivot_years.html")
plot_trend_distribution(trends, "Production", OUT / "a2_trend_distribution.html")

print(f"  saved: {OUT / 'a2_pivot_years.html'}        (timeline of expansion/contraction events)")
print(f"  saved: {OUT / 'a2_trend_distribution.html'} (bar chart of trend classes)")
print()


# ===========================================================================
# ANALYSIS 3: PersistenceAnalyzer  -  Topic Stability in Impact
# ===========================================================================
print("=" * 60)
print("Analysis 3: PersistenceAnalyzer (Impact)")
print("=" * 60)
print()
print("  Core     : active in >= 50% of years  (established knowledge fields)")
print("  Emerging : only active in recent years (growing research fronts)")
print("  Sporadic : active irregularly          (niche or volatile topics)")
print()

persistence = PersistenceAnalyzer(
    matrix_impact,
    ct_label="Impact",
    active_threshold=0.05,
    core_persistence_threshold=0.5,
    band_min_length=3,
)

agg = persistence.aggregate_metrics()
print(f"  Total meso topics  : {agg['total_mesos']}")
print(f"  Active (any year)  : {agg['active_mesos']}")
print(f"  Core               : {agg['core_mesos']}")
print(f"  Emerging           : {agg['emerging_mesos']}")
print(f"  Sporadic           : {agg['sporadic_mesos']}")
print()

profiles = persistence.compute_profiles()
print("  Full persistence profiles (sorted by persistence ratio):")
print(
    profiles.sort_values("persistence_ratio", ascending=False)[
        ["meso", "persistence_ratio", "classification", "first_active", "last_active"]
    ].to_string(index=False)
)
print()

# Save
profiles.to_csv(OUT / "a3_persistence_profiles.csv", index=False)
persistence.classification_summary().to_csv(
    OUT / "a3_classification_summary.csv", index=False
)
persistence.detect_bands().to_csv(OUT / "a3_detected_bands.csv", index=False)
plot_persistence_bands(persistence.detect_bands(), "Impact", OUT / "a3_persistence_bands.html")
plot_classification_pie(
    persistence.classification_summary(), "Impact", OUT / "a3_classification_pie.html"
)

print(f"  saved: {OUT / 'a3_persistence_bands.html'} (Gantt-style activity bands per meso)")
print(f"  saved: {OUT / 'a3_classification_pie.html'} (pie chart: core / emerging / sporadic)")
print()


# ===========================================================================
# SUMMARY
# ===========================================================================
print("=" * 60)
print("ALL OUTPUTS GENERATED")
print("=" * 60)
print(f"""
demo_output/
  workbook.xlsx                     synthetic Excel workbook
  taxonomy.csv                      three-level taxonomy
  matrix_production_coverage.csv    evolution matrix (production, N1)
  matrix_impact_coverage.csv        evolution matrix (impact, N1)

  a1_delta_heatmap.html             diverging delta: prod - impact
  a1_dominance_map.html             discrete dominance map
  a1_dominance_by_meso.csv          per-meso lead statistics

  a2_pivot_years.html               expansion / contraction events
  a2_trend_distribution.html        trend class breakdown
  a2_activity_timeline.csv          active count per year

  a3_persistence_bands.html         Gantt-style activity bands
  a3_classification_pie.html        core / emerging / sporadic pie
  a3_persistence_profiles.csv       per-meso persistence metrics
""")
