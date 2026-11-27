from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy import stats

from hgh.io.export import write_html


TREND_MODES = ("absolute", "relative")


class TemporalDynamicsAnalyzer:
    """Analyzes temporal dynamics in a CT evolution matrix.

    trend_threshold / trend_mode control how compute_trends() labels each
    row as increasing, decreasing or stable:

    - "absolute" (default): compares the OLS slope, in matrix units per
      period, against +/- trend_threshold. Default 0.005 suits matrices in
      the 0-1 range.
    - "relative": compares the slope as a percentage of the row's mean value
      per period (100 * slope / mean) against +/- trend_threshold, e.g. 1.0
      for "1% of its mean per period". Useful when rows differ in scale, such
      as raw counts or shares. Rows with a mean <= 0 get NaN and are labelled
      stable.
    """

    def __init__(
        self,
        matrix: pd.DataFrame,
        ct_label: str = "CT",
        active_threshold: float = 0.05,
        pivot_threshold_pct: float = 20.0,
        wave_min_entries: int = 3,
        trend_threshold: float = 0.005,
        trend_mode: str = "absolute",
    ):
        if trend_mode not in TREND_MODES:
            raise ValueError(f"trend_mode must be one of {TREND_MODES}, got {trend_mode!r}")
        if trend_threshold < 0:
            raise ValueError(f"trend_threshold must be >= 0, got {trend_threshold}")

        self.matrix = matrix.copy()
        self.ct_label = ct_label
        self.active_threshold = active_threshold
        self.pivot_threshold_pct = pivot_threshold_pct
        self.wave_min_entries = wave_min_entries
        self.trend_threshold = trend_threshold
        self.trend_mode = trend_mode

        self.meso_topics = list(matrix.index)
        self.periods = list(matrix.columns)

    def activity_timeline(self) -> pd.DataFrame:
        """Compute activity statistics by period."""
        active = self.matrix >= self.active_threshold
        records = []
        for col in self.periods:
            active_mask = active[col]
            records.append({
                "period": col,
                "active_count": int(active_mask.sum()),
                "mean_coverage": float(self.matrix[col].mean()),
                "max_coverage": float(self.matrix[col].max()),
                "total_coverage": float(self.matrix[col].sum()),
            })
        return pd.DataFrame(records)

    def detect_pivot_years(self) -> pd.DataFrame:
        """Detect pivot years (rapid expansion or contraction)."""
        active = self.matrix >= self.active_threshold
        records = []
        prev_active_set: Optional[set] = None
        prev_count: Optional[int] = None
        prev_mean: Optional[float] = None

        for period in self.periods:
            active_mask = active[period]
            current_active_set = set(self.matrix.index[active_mask])
            current_count = int(active_mask.sum())
            current_mean = float(self.matrix[period].mean())

            if prev_count is not None:
                activity_change = current_count - prev_count
                activity_change_pct = (
                    100 * activity_change / prev_count if prev_count > 0
                    else (100.0 if activity_change > 0 else 0.0)
                )
                coverage_change = current_mean - prev_mean
                new_entries = len(current_active_set - prev_active_set)
                exits = len(prev_active_set - current_active_set)
            else:
                activity_change = 0
                activity_change_pct = 0.0
                coverage_change = 0.0
                new_entries = current_count
                exits = 0

            is_pivot = abs(activity_change_pct) >= self.pivot_threshold_pct
            pivot_type = None
            if is_pivot:
                pivot_type = "expansion" if activity_change > 0 else "contraction"

            records.append({
                "period": period,
                "active_count": current_count,
                "activity_change": activity_change,
                "activity_change_pct": activity_change_pct,
                "mean_coverage": current_mean,
                "coverage_change": coverage_change,
                "new_entries": new_entries,
                "exits": exits,
                "is_pivot": is_pivot,
                "pivot_type": pivot_type,
            })

            prev_active_set = current_active_set
            prev_count = current_count
            prev_mean = current_mean

        return pd.DataFrame(records)

    def detect_adoption_waves(self) -> pd.DataFrame:
        """Detect waves of adoption (clusters of new topic entries)."""
        pivots = self.detect_pivot_years()

        first_appearance: Dict[str, str] = {}
        active = self.matrix >= self.active_threshold
        prev_active_set: set = set()

        for period in self.periods:
            active_mask = active[period]
            current_active_set = set(self.matrix.index[active_mask])
            for meso in current_active_set - prev_active_set:
                if meso not in first_appearance:
                    first_appearance[meso] = period
            prev_active_set = current_active_set

        waves = []
        current_wave_periods: List[str] = []
        current_wave_mesos: List[str] = []
        wave_id = 0

        for _, pr in pivots.iterrows():
            if pr["new_entries"] >= self.wave_min_entries:
                current_wave_periods.append(pr["period"])
                for meso, first_per in first_appearance.items():
                    if first_per == pr["period"]:
                        current_wave_mesos.append(meso)
            elif current_wave_periods:
                if len(current_wave_mesos) >= self.wave_min_entries:
                    wave_id += 1
                    wave_pivots = pivots[pivots["period"].isin(current_wave_periods)]
                    peak_idx = wave_pivots["new_entries"].idxmax()
                    waves.append({
                        "wave_id": wave_id,
                        "start_period": current_wave_periods[0],
                        "end_period": current_wave_periods[-1],
                        "duration": len(current_wave_periods),
                        "mesos_affected": len(current_wave_mesos),
                        "peak_period": wave_pivots.loc[peak_idx, "period"],
                        "peak_new_entries": int(wave_pivots.loc[peak_idx, "new_entries"]),
                        "cumulative_entries": len(current_wave_mesos),
                    })
                current_wave_periods = []
                current_wave_mesos = []

        if current_wave_periods and len(current_wave_mesos) >= self.wave_min_entries:
            wave_id += 1
            wave_pivots = pivots[pivots["period"].isin(current_wave_periods)]
            peak_idx = wave_pivots["new_entries"].idxmax()
            waves.append({
                "wave_id": wave_id,
                "start_period": current_wave_periods[0],
                "end_period": current_wave_periods[-1],
                "duration": len(current_wave_periods),
                "mesos_affected": len(current_wave_mesos),
                "peak_period": wave_pivots.loc[peak_idx, "period"],
                "peak_new_entries": int(wave_pivots.loc[peak_idx, "new_entries"]),
                "cumulative_entries": len(current_wave_mesos),
            })

        return pd.DataFrame(waves)

    def compute_trends(self) -> pd.DataFrame:
        """Compute linear (OLS) trends for all meso topics.

        Periods are mapped to x = 0, 1, ..., n-1. Besides slope and R², each
        row carries the fitted intercept (value at the first period), the
        two-sided p-value of the slope, and relative_slope (100 * slope /
        row mean, NaN when the mean is <= 0). trend_direction follows
        trend_mode / trend_threshold (see the class docstring). A constant
        row gets slope 0, R² 0, intercept equal to its value and p-value NaN.
        """
        records = []
        x = np.arange(len(self.periods))

        for meso in self.meso_topics:
            y = self.matrix.loc[meso].values.astype(float)

            if len(x) >= 2 and np.std(y) > 0:
                fit = stats.linregress(x, y)
                slope, intercept = fit.slope, fit.intercept
                r_squared, p_value = fit.rvalue ** 2, fit.pvalue
            else:
                slope = 0.0
                intercept = float(y[0]) if len(y) else 0.0
                r_squared = 0.0
                p_value = np.nan

            mean = float(y.mean()) if len(y) else 0.0
            relative_slope = 100.0 * slope / mean if mean > 0 else np.nan

            score = slope if self.trend_mode == "absolute" else relative_slope
            if score > self.trend_threshold:
                trend_direction = "increasing"
            elif score < -self.trend_threshold:
                trend_direction = "decreasing"
            else:
                trend_direction = "stable"

            records.append({
                "meso": meso,
                "slope": float(slope),
                "r_squared": float(r_squared),
                "trend_direction": trend_direction,
                "start_value": float(y[0]),
                "end_value": float(y[-1]),
                "total_change": float(y[-1] - y[0]),
                "intercept": float(intercept),
                "p_value": float(p_value),
                "relative_slope": float(relative_slope),
            })

        return pd.DataFrame(records).sort_values("slope", ascending=False)

    def growth_rates(self) -> pd.DataFrame:
        """Compute growth rates between consecutive periods."""
        timeline = self.activity_timeline()
        records = []
        for i in range(1, len(timeline)):
            prev = timeline.iloc[i - 1]
            curr = timeline.iloc[i]

            coverage_growth = (
                (curr["mean_coverage"] - prev["mean_coverage"]) / prev["mean_coverage"]
                if prev["mean_coverage"] > 0
                else (1.0 if curr["mean_coverage"] > 0 else 0.0)
            )
            activity_growth = (
                (curr["active_count"] - prev["active_count"]) / prev["active_count"]
                if prev["active_count"] > 0
                else (1.0 if curr["active_count"] > 0 else 0.0)
            )

            records.append({
                "period": curr["period"],
                "coverage_growth_rate": coverage_growth,
                "activity_growth_rate": activity_growth,
                "active_count": curr["active_count"],
                "mean_coverage": curr["mean_coverage"],
            })

        return pd.DataFrame(records)

    def aggregate_metrics(self) -> Dict[str, float]:
        """Compute aggregate temporal metrics."""
        pivots = self.detect_pivot_years()
        waves = self.detect_adoption_waves()
        trends = self.compute_trends()
        timeline = self.activity_timeline()

        return {
            "total_periods": len(self.periods),
            "pivot_years_expansion": int((pivots["pivot_type"] == "expansion").sum()),
            "pivot_years_contraction": int((pivots["pivot_type"] == "contraction").sum()),
            "adoption_waves": len(waves),
            "mesos_increasing": int((trends["trend_direction"] == "increasing").sum()),
            "mesos_decreasing": int((trends["trend_direction"] == "decreasing").sum()),
            "mesos_stable": int((trends["trend_direction"] == "stable").sum()),
            "initial_active_count": int(timeline.iloc[0]["active_count"]),
            "final_active_count": int(timeline.iloc[-1]["active_count"]),
            "initial_mean_coverage": float(timeline.iloc[0]["mean_coverage"]),
            "final_mean_coverage": float(timeline.iloc[-1]["mean_coverage"]),
            "max_active_count": int(timeline["active_count"].max()),
        }


# ---- visualization ----

def plot_pivot_years(
    pivots_df: pd.DataFrame,
    ct_label: str,
    output_path: Optional[Path],
) -> go.Figure:
    """Visualize pivot years as an activity timeline with change bars."""
    fig = make_subplots(
        rows=2, cols=1,
        shared_xaxes=True,
        vertical_spacing=0.1,
        row_heights=[0.6, 0.4],
        subplot_titles=("Active Meso Topics Over Time", "Period-to-Period Change"),
    )

    fig.add_trace(
        go.Scatter(
            x=pivots_df["period"],
            y=pivots_df["active_count"],
            mode="lines+markers",
            name="Active Count",
            line=dict(color="#2171b5", width=2),
            marker=dict(size=8),
        ),
        row=1, col=1,
    )

    for _, row in pivots_df[pivots_df["is_pivot"]].iterrows():
        color = "#2ca02c" if row["pivot_type"] == "expansion" else "#d62728"
        fig.add_vline(x=row["period"], line_dash="dash", line_color=color, opacity=0.5, row=1, col=1)

    colors = [
        "#2ca02c" if v > 0 else "#d62728" if v < 0 else "#999999"
        for v in pivots_df["activity_change"]
    ]
    fig.add_trace(
        go.Bar(
            x=pivots_df["period"],
            y=pivots_df["activity_change"],
            name="Change",
            marker_color=colors,
            hovertemplate="<b>%{x}</b><br>Change: %{y:+d}<extra></extra>",
        ),
        row=2, col=1,
    )

    fig.update_layout(
        title=dict(text=f"Pivot Years Analysis: {ct_label}", x=0.5),
        height=500, width=1000, showlegend=False,
    )
    fig.update_xaxes(title_text="Period", row=2, col=1)
    fig.update_yaxes(title_text="Active Mesos", row=1, col=1)
    fig.update_yaxes(title_text="Change", row=2, col=1)

    write_html(fig, output_path)
    return fig


def plot_trend_distribution(
    trends_df: pd.DataFrame,
    ct_label: str,
    output_path: Optional[Path],
) -> go.Figure:
    """Histogram of linear trend slopes."""
    fig = go.Figure()
    fig.add_trace(go.Histogram(
        x=trends_df["slope"],
        nbinsx=50,
        marker_color="#1f77b4",
        hovertemplate="Slope: %{x:.4f}<br>Count: %{y}<extra></extra>",
    ))
    fig.add_vline(x=0, line_dash="dash", line_color="red")
    fig.update_layout(
        title=dict(text=f"Trend Slope Distribution: {ct_label}", x=0.5),
        xaxis_title="Slope (coverage/period)",
        yaxis_title="Count",
        height=400, width=800,
    )
    write_html(fig, output_path)
    return fig
