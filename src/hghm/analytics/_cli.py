"""
Command-line entry points for the analytics submodules.

Registered in pyproject.toml as:
  hghm-temporal    = "hghm.analytics._cli:temporal_main"
  hghm-persistence = "hghm.analytics._cli:persistence_main"
  hghm-delta       = "hghm.analytics._cli:delta_main"
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def temporal_main() -> None:
    parser = argparse.ArgumentParser(description="Temporal Dynamics Analysis for CT")
    parser.add_argument("--matrix", required=True, help="Path to CT matrix CSV")
    parser.add_argument("--label", default="CT", help="CT label")
    parser.add_argument("--output", default="temporal_results", help="Output directory")
    parser.add_argument("--threshold", type=float, default=0.05, help="Active threshold")
    parser.add_argument("--pivot-threshold", type=float, default=20.0, help="Pivot threshold %%")
    parser.add_argument("--wave-min", type=int, default=3, help="Min entries for wave")
    args = parser.parse_args()

    from hghm.analytics.temporal import (
        TemporalDynamicsAnalyzer,
        plot_pivot_years,
        plot_trend_distribution,
    )

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("TEMPORAL DYNAMICS ANALYSIS")
    print("=" * 70)

    matrix = pd.read_csv(args.matrix, index_col=0)
    print(f"  Loaded: {matrix.shape[0]} rows x {matrix.shape[1]} periods")

    analyzer = TemporalDynamicsAnalyzer(
        matrix,
        ct_label=args.label,
        active_threshold=args.threshold,
        pivot_threshold_pct=args.pivot_threshold,
        wave_min_entries=args.wave_min,
    )

    metrics = analyzer.aggregate_metrics()
    print(f"  Expansion pivots: {metrics['pivot_years_expansion']}")
    print(f"  Contraction pivots: {metrics['pivot_years_contraction']}")
    print(f"  Adoption waves: {metrics['adoption_waves']}")
    print(f"  Initial -> Final active: {metrics['initial_active_count']} -> {metrics['final_active_count']}")

    pivots = analyzer.detect_pivot_years()
    pivots.to_csv(output_dir / "pivot_years.csv", index=False)
    print(f"  saved: {output_dir / 'pivot_years.csv'}")

    waves = analyzer.detect_adoption_waves()
    waves.to_csv(output_dir / "adoption_waves.csv", index=False)
    print(f"  saved: {output_dir / 'adoption_waves.csv'}")

    trends = analyzer.compute_trends()
    trends.to_csv(output_dir / "trends.csv", index=False)
    print(f"  saved: {output_dir / 'trends.csv'}")

    timeline = analyzer.activity_timeline()
    timeline.to_csv(output_dir / "activity_timeline.csv", index=False)
    print(f"  saved: {output_dir / 'activity_timeline.csv'}")

    growth = analyzer.growth_rates()
    growth.to_csv(output_dir / "growth_rates.csv", index=False)
    print(f"  saved: {output_dir / 'growth_rates.csv'}")

    pd.DataFrame([metrics]).to_csv(output_dir / "aggregate_metrics.csv", index=False)
    print(f"  saved: {output_dir / 'aggregate_metrics.csv'}")

    plot_pivot_years(pivots, args.label, output_dir / "pivot_years.html")
    print(f"  saved: {output_dir / 'pivot_years.html'}")

    plot_trend_distribution(trends, args.label, output_dir / "trend_distribution.html")
    print(f"  saved: {output_dir / 'trend_distribution.html'}")

    print("=" * 70)
    print("DONE")
    print("=" * 70)


def persistence_main() -> None:
    parser = argparse.ArgumentParser(description="Persistence Analysis for CT")
    parser.add_argument("--matrix", required=True, help="Path to CT matrix CSV")
    parser.add_argument("--label", default="CT", help="CT label")
    parser.add_argument("--output", default="persistence_results", help="Output directory")
    parser.add_argument("--threshold", type=float, default=0.05, help="Active threshold")
    parser.add_argument("--core-threshold", type=float, default=0.5, help="Core persistence threshold")
    parser.add_argument("--band-min-length", type=int, default=5, help="Minimum band length")
    args = parser.parse_args()

    from hghm.analytics.persistence import (
        PersistenceAnalyzer,
        plot_classification_pie,
        plot_persistence_bands,
    )

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("PERSISTENCE ANALYSIS")
    print("=" * 70)

    matrix = pd.read_csv(args.matrix, index_col=0)
    print(f"  Loaded: {matrix.shape[0]} rows x {matrix.shape[1]} periods")

    analyzer = PersistenceAnalyzer(
        matrix,
        ct_label=args.label,
        active_threshold=args.threshold,
        core_persistence_threshold=args.core_threshold,
        band_min_length=args.band_min_length,
    )

    metrics = analyzer.aggregate_metrics()
    print(f"  Active mesos: {metrics['active_mesos']} / {metrics['total_mesos']}")
    print(f"  Core: {metrics['core_mesos']}  Emerging: {metrics['emerging_mesos']}  Sporadic: {metrics['sporadic_mesos']}")

    profiles = analyzer.compute_profiles()
    profiles.to_csv(output_dir / "persistence_profiles.csv", index=False)
    print(f"  saved: {output_dir / 'persistence_profiles.csv'}")

    bands = analyzer.detect_bands()
    bands.to_csv(output_dir / "detected_bands.csv", index=False)
    print(f"  saved: {output_dir / 'detected_bands.csv'}")

    summary = analyzer.classification_summary()
    summary.to_csv(output_dir / "classification_summary.csv", index=False)
    print(f"  saved: {output_dir / 'classification_summary.csv'}")

    pd.DataFrame([metrics]).to_csv(output_dir / "aggregate_metrics.csv", index=False)
    print(f"  saved: {output_dir / 'aggregate_metrics.csv'}")

    plot_persistence_bands(bands, args.label, output_dir / "persistence_bands.html")
    print(f"  saved: {output_dir / 'persistence_bands.html'}")

    plot_classification_pie(summary, args.label, output_dir / "classification_pie.html")
    print(f"  saved: {output_dir / 'classification_pie.html'}")

    print("=" * 70)
    print("DONE")
    print("=" * 70)


def delta_main() -> None:
    parser = argparse.ArgumentParser(description="Delta Analysis between two CTs")
    parser.add_argument("--ct1", required=True, help="Path to CT1 matrix CSV")
    parser.add_argument("--ct2", required=True, help="Path to CT2 matrix CSV")
    parser.add_argument("--ct1-label", default="CT1", help="Label for CT1")
    parser.add_argument("--ct2-label", default="CT2", help="Label for CT2")
    parser.add_argument("--taxonomy", help="Path to taxonomy CSV (for macro analysis)")
    parser.add_argument("--macro-col", default="macro", help="Macro column name")
    parser.add_argument("--meso-col", default="meso", help="Meso column name")
    parser.add_argument("--output", default="delta_results", help="Output directory")
    parser.add_argument("--threshold", type=float, default=0.01, help="Tie threshold")
    args = parser.parse_args()

    from hghm.analytics.delta import DeltaAnalyzer, plot_delta_heatmap, plot_dominance_map

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("DELTA ANALYSIS")
    print("=" * 70)

    ct1 = pd.read_csv(args.ct1, index_col=0)
    ct2 = pd.read_csv(args.ct2, index_col=0)
    print(f"  CT1: {ct1.shape}  CT2: {ct2.shape}")

    analyzer = DeltaAnalyzer(ct1, ct2, args.ct1_label, args.ct2_label, args.threshold)
    stats = analyzer.summary_stats()
    print(f"  {args.ct1_label} leads: {stats['ct1_leads_pct']:.1f}%  {args.ct2_label} leads: {stats['ct2_leads_pct']:.1f}%")
    print(f"  Mean delta: {stats['mean_delta']:+.4f}")

    analyzer.delta.to_csv(output_dir / "delta_matrix.csv")
    print(f"  saved: {output_dir / 'delta_matrix.csv'}")

    analyzer.dominance.to_csv(output_dir / "dominance_matrix.csv")
    print(f"  saved: {output_dir / 'dominance_matrix.csv'}")

    analyzer.dominance_by_period().to_csv(output_dir / "dominance_by_period.csv", index=False)
    analyzer.dominance_by_meso().to_csv(output_dir / "dominance_by_meso.csv", index=False)
    analyzer.top_differences(100).to_csv(output_dir / "top_differences.csv", index=False)
    analyzer.to_long_format().to_csv(output_dir / "comparison_long.csv", index=False)

    if args.taxonomy:
        taxonomy = pd.read_csv(args.taxonomy)
        analyzer.dominance_by_macro(taxonomy, args.macro_col, args.meso_col).to_csv(
            output_dir / "dominance_by_macro.csv", index=False
        )
        print(f"  saved: {output_dir / 'dominance_by_macro.csv'}")

    plot_delta_heatmap(analyzer.delta, args.ct1_label, args.ct2_label, output_dir / "delta_heatmap.html")
    print(f"  saved: {output_dir / 'delta_heatmap.html'}")

    plot_dominance_map(analyzer.dominance, args.ct1_label, args.ct2_label, output_dir / "dominance_map.html")
    print(f"  saved: {output_dir / 'dominance_map.html'}")

    print("=" * 70)
    print("DONE")
    print("=" * 70)
