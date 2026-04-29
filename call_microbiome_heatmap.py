#!/usr/bin/env python3
"""CLI wrapper for microbiome_heatmap.build_microbiome_heatmap."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional

from microbiome_heatmap import RANKS, build_microbiome_heatmap


def _parse_leaf_level(value: str) -> Optional[str]:
    value = value.strip().lower()
    if value == "none":
        return None
    return value


def _parse_trace_filter(values: Optional[List[str]]) -> Optional[List[str]]:
    if not values:
        return None
    items: List[str] = []
    for raw in values:
        parts = [p.strip() for p in raw.split(",")]
        items.extend([p for p in parts if p])
    return items or None


def _parse_figure_overrides(raw: Optional[str]) -> Optional[dict]:
    if not raw:
        return None
    data = json.loads(raw)
    if not isinstance(data, dict):
        raise ValueError("--figure-overrides must be a JSON object.")
    return data


def _resolve_output_key(
    outputs: Dict[str, Path],
    requested_key: Optional[str],
    output_path: Optional[Path],
) -> Optional[str]:
    if output_path is None:
        return None
    if requested_key is not None:
        if requested_key not in outputs:
            raise ValueError(
                f"--output-key '{requested_key}' is not available. "
                f"Generated outputs: {', '.join(outputs.keys())}"
            )
        return requested_key
    if len(outputs) == 1:
        return next(iter(outputs.keys()))
    raise ValueError(
        "--output-path requires --output-key when multiple outputs are generated "
        f"({', '.join(outputs.keys())})."
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Generate microbiome heatmaps from merged microbiome CSV "
            "using the build_microbiome_heatmap API."
        )
    )
    parser.add_argument(
        "--csv-path",
        default="data/merged_microbiome.csv",
        help="Path to input CSV (default: data/merged_microbiome.csv).",
    )
    parser.add_argument(
        "--out-dir",
        default="outputs",
        help="Directory for generated HTML files (default: outputs).",
    )
    parser.add_argument(
        "--output-path",
        help=(
            "Optional final file path for one generated heatmap. "
            "If multiple outputs are generated, --output-key is required."
        ),
    )
    parser.add_argument(
        "--output-key",
        choices=["coverage", "hill", "comparison", "max_row"],
        help="Select which output to place at --output-path.",
    )
    parser.add_argument(
        "--patient-id",
        type=int,
        help="Filter to a single patient_id.",
    )
    parser.add_argument(
        "--trace-level",
        default="phylum",
        choices=RANKS,
        help="Taxonomy level for traces.",
    )
    parser.add_argument(
        "--row-level",
        default="genus",
        choices=RANKS,
        help="Taxonomy level for heatmap rows.",
    )
    parser.add_argument(
        "--leaf-level",
        default="column",
        choices=[*RANKS, "column", "none"],
        help=(
            "Taxonomy level for leaves. Use 'none' for two-level mode "
            "(max_row only)."
        ),
    )
    parser.add_argument(
        "--trace-filter",
        nargs="+",
        help=(
            "Trace terms to include. Accepts space-separated values and/or "
            "comma-separated lists."
        ),
    )
    parser.add_argument(
        "--top-n-traces",
        type=int,
        help="Automatically select top N trace terms by abundance.",
    )
    parser.add_argument(
        "--hill-q",
        type=float,
        default=1.0,
        help="Hill diversity order (default: 1.0).",
    )
    parser.add_argument(
        "--hill-base",
        choices=["possible", "observed"],
        default="possible",
        help="Denominator for hill normalization (default: possible).",
    )
    parser.add_argument(
        "--min-rows-per-trace",
        type=int,
        default=5,
        help="Minimum rows per trace before grouping into Other (default: 5).",
    )
    parser.add_argument(
        "--figure-overrides",
        help='JSON object merged into figure kwargs, e.g. \'{"cell_width_px": 45}\'.',
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Open/render the figure after generation.",
    )
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    if args.output_key and not args.output_path:
        parser.error("--output-key requires --output-path.")

    leaf_level = _parse_leaf_level(args.leaf_level)
    trace_filter = _parse_trace_filter(args.trace_filter)
    try:
        figure_overrides = _parse_figure_overrides(args.figure_overrides)
    except (json.JSONDecodeError, ValueError) as exc:
        parser.error(str(exc))

    outputs = build_microbiome_heatmap(
        csv_path=args.csv_path,
        out_dir=args.out_dir,
        patient_id=args.patient_id,
        trace_level=args.trace_level,
        row_level=args.row_level,
        leaf_level=leaf_level,
        trace_filter=trace_filter,
        top_n_traces=args.top_n_traces,
        hill_q=args.hill_q,
        hill_base=args.hill_base,
        min_rows_per_trace=args.min_rows_per_trace,
        show=args.show,
        figure_overrides=figure_overrides,
    )

    output_path = Path(args.output_path).expanduser().resolve() if args.output_path else None
    selected_key = _resolve_output_key(outputs, args.output_key, output_path)

    if output_path is not None and selected_key is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        src = outputs[selected_key]
        src.replace(output_path)
        outputs[selected_key] = output_path

    print("\nGenerated files:")
    for key, path in outputs.items():
        print(f"  {key}: {path}")


if __name__ == "__main__":
    main()
