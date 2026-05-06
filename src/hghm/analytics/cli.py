"""Typer CLI commands for hghm analytics submodules."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import typer

app = typer.Typer(help="Analytics commands: temporal, persistence, and delta analysis.")


@app.command("temporal")
def temporal(
    matrix: Path = typer.Option(..., help="Path to CT matrix CSV"),
    label: str = typer.Option("CT", help="CT label"),
    output: Path = typer.Option(Path("temporal_results"), help="Output directory"),
    threshold: float = typer.Option(0.05, help="Active threshold"),
    pivot_threshold: float = typer.Option(20.0, help="Pivot threshold %"),
    wave_min: int = typer.Option(3, help="Min entries for wave"),
) -> None:
    """Temporal dynamics analysis for a CT evolution matrix."""
    import pandas as pd
    from hghm.analytics.temporal import (
        TemporalDynamicsAnalyzer,
        plot_pivot_years,
        plot_trend_distribution,
    )

    output.mkdir(parents=True, exist_ok=True)

    typer.echo("=" * 70)
    typer.echo("TEMPORAL DYNAMICS ANALYSIS")
    typer.echo("=" * 70)

    mat = pd.read_csv(matrix, index_col=0)
    typer.echo(f"  Loaded: {mat.shape[0]} rows x {mat.shape[1]} periods")

    analyzer = TemporalDynamicsAnalyzer(
        mat,
        ct_label=label,
        active_threshold=threshold,
        pivot_threshold_pct=pivot_threshold,
        wave_min_entries=wave_min,
    )

    metrics = analyzer.aggregate_metrics()
    typer.echo(f"  Expansion pivots: {metrics['pivot_years_expansion']}")
    typer.echo(f"  Contraction pivots: {metrics['pivot_years_contraction']}")
    typer.echo(f"  Adoption waves: {metrics['adoption_waves']}")
    typer.echo(f"  Initial -> Final active: {metrics['initial_active_count']} -> {metrics['final_active_count']}")

    pivots = analyzer.detect_pivot_years()
    pivots.to_csv(output / "pivot_years.csv", index=False)
    typer.echo(f"  saved: {output / 'pivot_years.csv'}")

    waves = analyzer.detect_adoption_waves()
    waves.to_csv(output / "adoption_waves.csv", index=False)
    typer.echo(f"  saved: {output / 'adoption_waves.csv'}")

    trends = analyzer.compute_trends()
    trends.to_csv(output / "trends.csv", index=False)
    typer.echo(f"  saved: {output / 'trends.csv'}")

    timeline = analyzer.activity_timeline()
    timeline.to_csv(output / "activity_timeline.csv", index=False)
    typer.echo(f"  saved: {output / 'activity_timeline.csv'}")

    growth = analyzer.growth_rates()
    growth.to_csv(output / "growth_rates.csv", index=False)
    typer.echo(f"  saved: {output / 'growth_rates.csv'}")

    pd.DataFrame([metrics]).to_csv(output / "aggregate_metrics.csv", index=False)
    typer.echo(f"  saved: {output / 'aggregate_metrics.csv'}")

    plot_pivot_years(pivots, label, output / "pivot_years.html")
    typer.echo(f"  saved: {output / 'pivot_years.html'}")

    plot_trend_distribution(trends, label, output / "trend_distribution.html")
    typer.echo(f"  saved: {output / 'trend_distribution.html'}")

    typer.echo("=" * 70)
    typer.echo("DONE")
    typer.echo("=" * 70)


@app.command("persist")
def persist(
    matrix: Path = typer.Option(..., help="Path to CT matrix CSV"),
    label: str = typer.Option("CT", help="CT label"),
    output: Path = typer.Option(Path("persistence_results"), help="Output directory"),
    threshold: float = typer.Option(0.05, help="Active threshold"),
    core_threshold: float = typer.Option(0.5, help="Core persistence threshold"),
    band_min_length: int = typer.Option(5, help="Minimum band length"),
) -> None:
    """Persistence analysis for a CT evolution matrix."""
    import pandas as pd
    from hghm.analytics.persistence import (
        PersistenceAnalyzer,
        plot_classification_pie,
        plot_persistence_bands,
    )

    output.mkdir(parents=True, exist_ok=True)

    typer.echo("=" * 70)
    typer.echo("PERSISTENCE ANALYSIS")
    typer.echo("=" * 70)

    mat = pd.read_csv(matrix, index_col=0)
    typer.echo(f"  Loaded: {mat.shape[0]} rows x {mat.shape[1]} periods")

    analyzer = PersistenceAnalyzer(
        mat,
        ct_label=label,
        active_threshold=threshold,
        core_persistence_threshold=core_threshold,
        band_min_length=band_min_length,
    )

    metrics = analyzer.aggregate_metrics()
    typer.echo(f"  Active mesos: {metrics['active_mesos']} / {metrics['total_mesos']}")
    typer.echo(f"  Core: {metrics['core_mesos']}  Emerging: {metrics['emerging_mesos']}  Sporadic: {metrics['sporadic_mesos']}")

    profiles = analyzer.compute_profiles()
    profiles.to_csv(output / "persistence_profiles.csv", index=False)
    typer.echo(f"  saved: {output / 'persistence_profiles.csv'}")

    bands = analyzer.detect_bands()
    bands.to_csv(output / "detected_bands.csv", index=False)
    typer.echo(f"  saved: {output / 'detected_bands.csv'}")

    summary = analyzer.classification_summary()
    summary.to_csv(output / "classification_summary.csv", index=False)
    typer.echo(f"  saved: {output / 'classification_summary.csv'}")

    pd.DataFrame([metrics]).to_csv(output / "aggregate_metrics.csv", index=False)
    typer.echo(f"  saved: {output / 'aggregate_metrics.csv'}")

    plot_persistence_bands(bands, label, output / "persistence_bands.html")
    typer.echo(f"  saved: {output / 'persistence_bands.html'}")

    plot_classification_pie(summary, label, output / "classification_pie.html")
    typer.echo(f"  saved: {output / 'classification_pie.html'}")

    typer.echo("=" * 70)
    typer.echo("DONE")
    typer.echo("=" * 70)


@app.command("delta")
def delta(
    ct1: Path = typer.Option(..., help="Path to CT1 matrix CSV"),
    ct2: Path = typer.Option(..., help="Path to CT2 matrix CSV"),
    ct1_label: str = typer.Option("CT1", help="Label for CT1"),
    ct2_label: str = typer.Option("CT2", help="Label for CT2"),
    taxonomy: Optional[Path] = typer.Option(None, help="Path to taxonomy CSV (for macro analysis)"),
    macro_col: str = typer.Option("macro", help="Macro column name in taxonomy"),
    meso_col: str = typer.Option("meso", help="Meso column name in taxonomy"),
    output: Path = typer.Option(Path("delta_results"), help="Output directory"),
    threshold: float = typer.Option(0.01, help="Tie threshold"),
) -> None:
    """Delta analysis between two CT evolution matrices."""
    import pandas as pd
    from hghm.analytics.delta import DeltaAnalyzer, plot_delta_heatmap, plot_dominance_map

    output.mkdir(parents=True, exist_ok=True)

    typer.echo("=" * 70)
    typer.echo("DELTA ANALYSIS")
    typer.echo("=" * 70)

    mat1 = pd.read_csv(ct1, index_col=0)
    mat2 = pd.read_csv(ct2, index_col=0)
    typer.echo(f"  CT1: {mat1.shape}  CT2: {mat2.shape}")

    analyzer = DeltaAnalyzer(mat1, mat2, ct1_label, ct2_label, threshold)
    stats = analyzer.summary_stats()
    typer.echo(f"  {ct1_label} leads: {stats['ct1_leads_pct']:.1f}%  {ct2_label} leads: {stats['ct2_leads_pct']:.1f}%")
    typer.echo(f"  Mean delta: {stats['mean_delta']:+.4f}")

    analyzer.delta.to_csv(output / "delta_matrix.csv")
    typer.echo(f"  saved: {output / 'delta_matrix.csv'}")

    analyzer.dominance.to_csv(output / "dominance_matrix.csv")
    typer.echo(f"  saved: {output / 'dominance_matrix.csv'}")

    analyzer.dominance_by_period().to_csv(output / "dominance_by_period.csv", index=False)
    analyzer.dominance_by_meso().to_csv(output / "dominance_by_meso.csv", index=False)
    analyzer.top_differences(100).to_csv(output / "top_differences.csv", index=False)
    analyzer.to_long_format().to_csv(output / "comparison_long.csv", index=False)

    if taxonomy is not None:
        tax_df = pd.read_csv(taxonomy)
        analyzer.dominance_by_macro(tax_df, macro_col, meso_col).to_csv(
            output / "dominance_by_macro.csv", index=False
        )
        typer.echo(f"  saved: {output / 'dominance_by_macro.csv'}")

    plot_delta_heatmap(analyzer.delta, ct1_label, ct2_label, output / "delta_heatmap.html")
    typer.echo(f"  saved: {output / 'delta_heatmap.html'}")

    plot_dominance_map(analyzer.dominance, ct1_label, ct2_label, output / "dominance_map.html")
    typer.echo(f"  saved: {output / 'dominance_map.html'}")

    typer.echo("=" * 70)
    typer.echo("DONE")
    typer.echo("=" * 70)
