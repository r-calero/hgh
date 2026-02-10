#!/usr/bin/env python3
"""
Script 2: Persistence Analysis
==============================

Analyzes horizontal band patterns (sustained coverage) in CT evolution.

Detects:
- Core topics: High persistence across time
- Peripheral topics: Sporadic or emerging coverage
- Horizontal bands: Consecutive periods of activity

Outputs:
- persistence_profiles.csv: Classification of each meso topic
- detected_bands.csv: All horizontal bands found
- classification_summary.csv: Distribution of classifications
- persistence_bands.html: Interactive visualization

Usage:
------
    python 02_persistence_analysis.py \\
        --matrix clustering_algorithms.csv \\
        --label "Clustering Algorithms" \\
        --output persistence_results/
"""

import argparse
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import plotly.graph_objects as go


# ═══════════════════════════════════════════════════════════════════════════
# PERSISTENCE ANALYZER
# ═══════════════════════════════════════════════════════════════════════════

class PersistenceAnalyzer:
    """Analyzes persistence patterns in a CT evolution matrix."""
    
    def __init__(
        self,
        matrix: pd.DataFrame,
        ct_label: str = "CT",
        active_threshold: float = 0.05,
        core_persistence_threshold: float = 0.5,
        band_min_length: int = 5,
    ):
        self.matrix = matrix.copy()
        self.ct_label = ct_label
        self.active_threshold = active_threshold
        self.core_persistence_threshold = core_persistence_threshold
        self.band_min_length = band_min_length
        
        self.meso_topics = list(matrix.index)
        self.periods = list(matrix.columns)
    
    def compute_profiles(self) -> pd.DataFrame:
        """Compute persistence profile for each meso topic."""
        records = []
        
        for meso in self.meso_topics:
            row = self.matrix.loc[meso].values
            n_periods = len(self.periods)
            
            # Active periods
            active_mask = row >= self.active_threshold
            active_periods = int(active_mask.sum())
            
            # First and last active
            active_indices = np.where(active_mask)[0]
            if len(active_indices) > 0:
                first_active = self.periods[active_indices[0]]
                last_active = self.periods[active_indices[-1]]
            else:
                first_active = None
                last_active = None
            
            # Max consecutive run
            max_consecutive = self._max_consecutive_true(active_mask)
            
            # Coverage stats
            if active_periods > 0:
                active_values = row[active_mask]
                mean_coverage = float(active_values.mean())
                peak_coverage = float(row.max())
                peak_idx = int(row.argmax())
                peak_period = self.periods[peak_idx]
            else:
                mean_coverage = 0.0
                peak_coverage = 0.0
                peak_period = None
            
            # Stability score
            if active_periods > 1:
                active_values = row[active_mask]
                cv = float(active_values.std() / max(active_values.mean(), 1e-9))
                stability_score = max(0.0, 1.0 - cv)
            else:
                stability_score = 0.0
            
            # Persistence ratio
            persistence_ratio = active_periods / max(n_periods, 1)
            
            # Classification
            classification = self._classify(
                persistence_ratio, max_consecutive, n_periods,
                first_active, last_active, active_periods
            )
            
            records.append({
                "meso": meso,
                "total_periods": n_periods,
                "active_periods": active_periods,
                "max_consecutive": max_consecutive,
                "first_active": first_active,
                "last_active": last_active,
                "mean_coverage": mean_coverage,
                "peak_coverage": peak_coverage,
                "peak_period": peak_period,
                "stability_score": stability_score,
                "persistence_ratio": persistence_ratio,
                "classification": classification,
            })
        
        return pd.DataFrame(records).sort_values(
            ["classification", "persistence_ratio"],
            ascending=[True, False]
        )
    
    def _max_consecutive_true(self, mask: np.ndarray) -> int:
        """Find maximum consecutive True values."""
        if not mask.any():
            return 0
        max_run = current_run = 0
        for val in mask:
            if val:
                current_run += 1
                max_run = max(max_run, current_run)
            else:
                current_run = 0
        return max_run
    
    def _classify(
        self,
        persistence_ratio: float,
        max_consecutive: int,
        n_periods: int,
        first_active: Optional[str],
        last_active: Optional[str],
        active_periods: int,
    ) -> str:
        """Classify a meso topic."""
        if active_periods == 0:
            return "inactive"
        
        # Core: high persistence with long runs
        if persistence_ratio >= self.core_persistence_threshold:
            if max_consecutive >= n_periods * 0.4:
                return "core"
        
        # Temporal patterns
        if first_active and last_active:
            try:
                first_idx = self.periods.index(first_active)
                last_idx = self.periods.index(last_active)
                
                # Emerging: mostly recent
                if first_idx >= n_periods * 0.5 and persistence_ratio >= 0.3:
                    return "emerging"
                
                # Declining: mostly early
                if last_idx <= n_periods * 0.5 and persistence_ratio >= 0.3:
                    return "declining"
            except ValueError:
                pass
        
        return "sporadic"
    
    def detect_bands(self, min_coverage: float = 0.1) -> pd.DataFrame:
        """Detect horizontal bands (consecutive active periods)."""
        bands = []
        
        for meso in self.meso_topics:
            row = self.matrix.loc[meso].values
            active = row >= min_coverage
            
            # Find runs
            runs = self._find_runs(active)
            
            for start_idx, end_idx in runs:
                length = end_idx - start_idx + 1
                
                if length >= self.band_min_length:
                    band_values = row[start_idx:end_idx + 1]
                    
                    bands.append({
                        "meso": meso,
                        "band_start": self.periods[start_idx],
                        "band_end": self.periods[end_idx],
                        "band_length": length,
                        "mean_coverage": float(band_values.mean()),
                        "min_coverage": float(band_values.min()),
                        "max_coverage": float(band_values.max()),
                    })
        
        df = pd.DataFrame(bands)
        if not df.empty:
            df = df.sort_values(["band_length", "mean_coverage"], ascending=[False, False])
        return df
    
    def _find_runs(self, mask: np.ndarray) -> List[Tuple[int, int]]:
        """Find all runs of True values."""
        runs = []
        in_run = False
        start_idx = 0
        
        for i, val in enumerate(mask):
            if val and not in_run:
                in_run = True
                start_idx = i
            elif not val and in_run:
                in_run = False
                runs.append((start_idx, i - 1))
        
        if in_run:
            runs.append((start_idx, len(mask) - 1))
        
        return runs
    
    def classification_summary(self) -> pd.DataFrame:
        """Get classification distribution."""
        profiles = self.compute_profiles()
        counts = profiles["classification"].value_counts()
        
        total = len(profiles)
        records = []
        for cls in ["core", "emerging", "declining", "sporadic", "inactive"]:
            count = counts.get(cls, 0)
            records.append({
                "classification": cls,
                "count": count,
                "percentage": 100 * count / max(total, 1),
            })
        
        return pd.DataFrame(records)
    
    def aggregate_metrics(self) -> Dict[str, float]:
        """Compute aggregate metrics."""
        profiles = self.compute_profiles()
        bands = self.detect_bands()
        
        persistence_ratios = profiles["persistence_ratio"].values
        active_profiles = profiles[profiles["active_periods"] > 0]
        
        return {
            "total_mesos": len(profiles),
            "active_mesos": len(active_profiles),
            "core_mesos": int((profiles["classification"] == "core").sum()),
            "emerging_mesos": int((profiles["classification"] == "emerging").sum()),
            "sporadic_mesos": int((profiles["classification"] == "sporadic").sum()),
            "inactive_mesos": int((profiles["classification"] == "inactive").sum()),
            "mean_persistence_ratio": float(persistence_ratios.mean()),
            "median_persistence_ratio": float(np.median(persistence_ratios)),
            "total_bands": len(bands),
            "mean_band_length": float(bands["band_length"].mean()) if len(bands) > 0 else 0.0,
            "max_band_length": int(bands["band_length"].max()) if len(bands) > 0 else 0,
        }


# ═══════════════════════════════════════════════════════════════════════════
# VISUALIZATION
# ═══════════════════════════════════════════════════════════════════════════

def plot_persistence_bands(
    bands_df: pd.DataFrame,
    ct_label: str,
    output_path: Path,
    top_n: int = 30,
):
    """Visualize detected bands as horizontal bars."""
    if bands_df.empty:
        fig = go.Figure()
        fig.add_annotation(text="No bands detected", x=0.5, y=0.5, showarrow=False)
        fig.write_html(str(output_path), include_plotlyjs="cdn")
        return fig
    
    df = bands_df.head(top_n)
    
    fig = go.Figure()
    
    for _, row in df.iterrows():
        fig.add_trace(go.Bar(
            x=[row["band_length"]],
            y=[row["meso"]],
            orientation="h",
            text=f"{row['band_start']}–{row['band_end']} ({row['band_length']} periods)",
            textposition="inside",
            marker_color=f"rgba(55, 128, 191, {0.3 + 0.7 * row['mean_coverage']})",
            hovertemplate=(
                f"<b>{row['meso']}</b><br>"
                f"Period: {row['band_start']} – {row['band_end']}<br>"
                f"Length: {row['band_length']} periods<br>"
                f"Mean coverage: {row['mean_coverage']:.3f}<br>"
                "<extra></extra>"
            ),
            showlegend=False,
        ))
    
    fig.update_layout(
        title=dict(text=f"Persistence Bands: {ct_label}", x=0.5),
        xaxis=dict(title="Band Length (periods)"),
        yaxis=dict(autorange="reversed"),
        height=max(400, 50 + len(df) * 25),
        width=1000,
        margin=dict(l=250, r=50, t=80, b=50),
    )
    
    fig.write_html(str(output_path), include_plotlyjs="cdn")
    return fig


def plot_classification_pie(
    summary_df: pd.DataFrame,
    ct_label: str,
    output_path: Path,
):
    """Pie chart of classifications."""
    colors = {
        "core": "#2ca02c",
        "emerging": "#1f77b4",
        "declining": "#ff7f0e",
        "sporadic": "#9467bd",
        "inactive": "#7f7f7f",
    }
    
    fig = go.Figure(data=go.Pie(
        labels=summary_df["classification"],
        values=summary_df["count"],
        marker_colors=[colors.get(c, "#999") for c in summary_df["classification"]],
        hole=0.4,
        textinfo="label+percent",
    ))
    
    fig.update_layout(
        title=dict(text=f"Classification Distribution: {ct_label}", x=0.5),
        height=500,
        width=600,
    )
    
    fig.write_html(str(output_path), include_plotlyjs="cdn")
    return fig


# ═══════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="Persistence Analysis for CT")
    parser.add_argument("--matrix", required=True, help="Path to CT matrix CSV")
    parser.add_argument("--label", default="CT", help="CT label")
    parser.add_argument("--output", default="persistence_results", help="Output directory")
    parser.add_argument("--threshold", type=float, default=0.05, help="Active threshold")
    parser.add_argument("--core-threshold", type=float, default=0.5, help="Core persistence threshold")
    parser.add_argument("--band-min-length", type=int, default=5, help="Minimum band length")
    
    args = parser.parse_args()
    
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print("=" * 70)
    print("PERSISTENCE ANALYSIS")
    print("=" * 70)
    
    # Load data
    print(f"\nLoading {args.matrix}...")
    matrix = pd.read_csv(args.matrix, index_col=0)
    print(f"  Shape: {matrix.shape}")
    
    # Run analysis
    print("\nAnalyzing persistence patterns...")
    analyzer = PersistenceAnalyzer(
        matrix,
        ct_label=args.label,
        active_threshold=args.threshold,
        core_persistence_threshold=args.core_threshold,
        band_min_length=args.band_min_length,
    )
    
    # Aggregate metrics
    metrics = analyzer.aggregate_metrics()
    
    print(f"\n{'─' * 40}")
    print("SUMMARY")
    print(f"{'─' * 40}")
    print(f"  Total mesos: {metrics['total_mesos']}")
    print(f"  Active mesos: {metrics['active_mesos']}")
    print(f"  Core mesos: {metrics['core_mesos']}")
    print(f"  Emerging mesos: {metrics['emerging_mesos']}")
    print(f"  Sporadic mesos: {metrics['sporadic_mesos']}")
    print(f"  Inactive mesos: {metrics['inactive_mesos']}")
    print(f"  Mean persistence: {metrics['mean_persistence_ratio']:.2%}")
    print(f"  Total bands detected: {metrics['total_bands']}")
    print(f"  Max band length: {metrics['max_band_length']} periods")
    
    # Save outputs
    print(f"\n{'─' * 40}")
    print("SAVING OUTPUTS")
    print(f"{'─' * 40}")
    
    # Profiles
    profiles = analyzer.compute_profiles()
    path = output_dir / "persistence_profiles.csv"
    profiles.to_csv(path, index=False)
    print(f"  ✓ {path}")
    
    # Bands
    bands = analyzer.detect_bands()
    path = output_dir / "detected_bands.csv"
    bands.to_csv(path, index=False)
    print(f"  ✓ {path}")
    
    # Classification summary
    summary = analyzer.classification_summary()
    path = output_dir / "classification_summary.csv"
    summary.to_csv(path, index=False)
    print(f"  ✓ {path}")
    
    # Metrics
    path = output_dir / "aggregate_metrics.csv"
    pd.DataFrame([metrics]).to_csv(path, index=False)
    print(f"  ✓ {path}")
    
    # Visualizations
    print(f"\n{'─' * 40}")
    print("GENERATING VISUALIZATIONS")
    print(f"{'─' * 40}")
    
    path = output_dir / "persistence_bands.html"
    plot_persistence_bands(bands, args.label, path)
    print(f"  ✓ {path}")
    
    path = output_dir / "classification_pie.html"
    plot_classification_pie(summary, args.label, path)
    print(f"  ✓ {path}")
    
    print(f"\n{'=' * 70}")
    print("PERSISTENCE ANALYSIS COMPLETE")
    print(f"{'=' * 70}")
    print(f"\nAll outputs saved to: {output_dir.absolute()}/")
    
    # Show top core topics
    core_topics = profiles[profiles["classification"] == "core"]
    if not core_topics.empty:
        print(f"\nTop 5 Core Topics:")
        for _, row in core_topics.head(5).iterrows():
            print(f"  • {row['meso'][:50]:50} | persistence: {row['persistence_ratio']:.0%}")


if __name__ == "__main__":
    main()