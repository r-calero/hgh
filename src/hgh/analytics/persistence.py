from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import plotly.graph_objects as go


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
            active_mask = row >= self.active_threshold
            active_periods = int(active_mask.sum())

            active_indices = np.where(active_mask)[0]
            if len(active_indices) > 0:
                first_active = self.periods[active_indices[0]]
                last_active = self.periods[active_indices[-1]]
            else:
                first_active = None
                last_active = None

            max_consecutive = self._max_consecutive_true(active_mask)

            if active_periods > 0:
                active_values = row[active_mask]
                mean_coverage = float(active_values.mean())
                peak_coverage = float(row.max())
                peak_period = self.periods[int(row.argmax())]
            else:
                mean_coverage = 0.0
                peak_coverage = 0.0
                peak_period = None

            if active_periods > 1:
                active_values = row[active_mask]
                cv = float(active_values.std() / max(active_values.mean(), 1e-9))
                stability_score = max(0.0, 1.0 - cv)
            else:
                stability_score = 0.0

            persistence_ratio = active_periods / max(n_periods, 1)
            classification = self._classify(
                persistence_ratio, max_consecutive, n_periods,
                first_active, last_active, active_periods,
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
            ["classification", "persistence_ratio"], ascending=[True, False]
        )

    def _max_consecutive_true(self, mask: np.ndarray) -> int:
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
        if active_periods == 0:
            return "inactive"

        if persistence_ratio >= self.core_persistence_threshold:
            if max_consecutive >= n_periods * 0.4:
                return "core"

        if first_active and last_active:
            try:
                first_idx = self.periods.index(first_active)
                last_idx = self.periods.index(last_active)
                if first_idx >= n_periods * 0.5 and persistence_ratio >= 0.3:
                    return "emerging"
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
            for start_idx, end_idx in self._find_runs(row >= min_coverage):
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
        runs: List[Tuple[int, int]] = []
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
        """Get distribution of persistence classifications."""
        profiles = self.compute_profiles()
        counts = profiles["classification"].value_counts()
        total = len(profiles)
        return pd.DataFrame([
            {
                "classification": cls,
                "count": counts.get(cls, 0),
                "percentage": 100 * counts.get(cls, 0) / max(total, 1),
            }
            for cls in ["core", "emerging", "declining", "sporadic", "inactive"]
        ])

    def aggregate_metrics(self) -> Dict[str, float]:
        """Compute aggregate persistence metrics."""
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


# ---- visualization ----

def plot_persistence_bands(
    bands_df: pd.DataFrame,
    ct_label: str,
    output_path: Optional[Path],
    top_n: int = 30,
) -> go.Figure:
    """Visualize detected persistence bands as horizontal bars."""
    if bands_df.empty:
        fig = go.Figure()
        fig.add_annotation(text="No bands detected", x=0.5, y=0.5, showarrow=False)
        if output_path is not None:
            fig.write_html(str(output_path), include_plotlyjs="cdn")
        return fig

    df = bands_df.head(top_n)
    fig = go.Figure()
    for _, row in df.iterrows():
        fig.add_trace(go.Bar(
            x=[row["band_length"]],
            y=[row["meso"]],
            orientation="h",
            text=f"{row['band_start']}-{row['band_end']} ({row['band_length']} periods)",
            textposition="inside",
            marker_color=f"rgba(55, 128, 191, {0.3 + 0.7 * row['mean_coverage']})",
            hovertemplate=(
                f"<b>{row['meso']}</b><br>"
                f"Period: {row['band_start']} - {row['band_end']}<br>"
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
    if output_path is not None:
        fig.write_html(str(output_path), include_plotlyjs="cdn")
    return fig


def plot_classification_pie(
    summary_df: pd.DataFrame,
    ct_label: str,
    output_path: Optional[Path],
) -> go.Figure:
    """Pie chart of persistence classifications."""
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
        height=500, width=600,
    )
    if output_path is not None:
        fig.write_html(str(output_path), include_plotlyjs="cdn")
    return fig
