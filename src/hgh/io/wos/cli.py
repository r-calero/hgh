"""Typer CLI commands for WoS file processing (merge, label, indicators, build-wb)."""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional

import typer

app = typer.Typer(help="WoS plain-text file processing pipeline.")


@app.command("merge")
def merge(
    folder: Path = typer.Option(..., "-f", "--folder", help="Folder containing WoS split files"),
    prefix: str = typer.Option("papers", help="Filename prefix: papers or citing"),
    pattern: str = typer.Option("", help="Optional glob pattern (overrides --prefix)"),
    output: str = typer.Option("", help="Output filename (default: <prefix>_all_articles.txt)"),
    force: bool = typer.Option(False, help="Overwrite output if it already exists"),
    dry_run: bool = typer.Option(False, help="Report without writing any files"),
) -> None:
    """Merge and deduplicate WoS split files from a folder."""
    from hgh.io.wos.merge import merge_folder

    try:
        destination, n_unique, n_total = merge_folder(
            folder,
            prefix=prefix,
            pattern=pattern,
            output=output,
            force=force,
            dry_run=dry_run,
        )
    except (FileExistsError, FileNotFoundError) as exc:
        typer.echo(str(exc))
        raise typer.Exit(1)

    dupes = n_total - n_unique
    typer.echo(f"Sources scanned : {folder}")
    typer.echo(f"Records unique  : {n_unique:,} / {n_total:,} seen / {dupes:,} duplicates")
    if dry_run:
        typer.echo("[dry-run] No files were written.")
    else:
        typer.echo(f"Merged file     -> {destination}")


@app.command("label")
def label(
    folder: Path = typer.Option(..., "-f", "--folder", help="Folder containing the merged WoS file"),
    target: str = typer.Option("papers", help="Which file to label: papers or citing"),
    ct_file: Optional[Path] = typer.Option(None, "--ct-file", help="CSV: Accession Number -> Research Area"),
    taxonomy_file: Path = typer.Option(..., "--taxonomy-file", help="CSV: Micro_Topic, Meso_Topic, Macro_Topic"),
    default_topic: str = typer.Option("", "--default-topic", help="Apply this micro topic to every record"),
    output: Optional[Path] = typer.Option(None, "-o", "--output", help="Output path (default: <source>_labeled.txt)"),
    force: bool = typer.Option(False, help="Overwrite output if it already exists"),
) -> None:
    """Label a merged WoS file with citation-topic taxonomy fields (AT/ET/IT)."""
    from hgh.io.wos.label import label_file

    filename = (
        'papers_all_articles.txt'
        if target == 'papers'
        else 'citing_papers_all_articles.txt'
    )
    source = folder / filename

    try:
        output_path, n_labeled, n_not_labeled = label_file(
            source=source,
            taxonomy=taxonomy_file,
            ct_file=ct_file,
            default_topic=default_topic,
            output=output,
            force=force,
        )
    except (FileNotFoundError, FileExistsError, ValueError) as exc:
        typer.echo(str(exc))
        raise typer.Exit(1)

    typer.echo(f"Labeled         : {n_labeled:,} records")
    if n_not_labeled:
        typer.echo(f"Not labeled     : {n_not_labeled:,} records (see _not_labeled.json)")
    typer.echo(f"Labeled file    -> {output_path}")


@app.command("indicators")
def indicators(
    folder: Path = typer.Option(..., "-f", "--folder", help="Folder containing the labeled WoS file"),
    period: str = typer.Option(..., "-p", "--period", help="Period: start_year-end_year"),
    ego_label: str = typer.Option(..., "--ego-label", help="Label for the synthetic ego node"),
    target: str = typer.Option("citing", help="Which labeled file to process: papers or citing"),
    input_file: Optional[Path] = typer.Option(None, "-i", "--input-file", help="Explicit labeled file path"),
    cumulative: bool = typer.Option(False, help="Accumulate records up to each year"),
    output_dir: Optional[Path] = typer.Option(None, "-o", "--output-dir", help="Output directory (default: folder)"),
) -> None:
    """Compute yearly bibliometric indicators and ego-networks from a labeled WoS file."""
    from hgh.io.wos.indicators import compute_indicators

    prefix = 'papers_all_articles' if target == 'papers' else 'citing_papers_all_articles'
    labeled_file = input_file or (folder / f'{prefix}_labeled.txt')
    out = output_dir or folder

    try:
        summary = compute_indicators(
            labeled_file=labeled_file,
            output_dir=out,
            period=period,
            ego_label=ego_label,
            target_prefix=prefix,
            cumulative=cumulative,
        )
    except FileNotFoundError as exc:
        typer.echo(str(exc))
        raise typer.Exit(1)

    typer.echo(f"Years processed : {len(summary)}")
    typer.echo(f"Output          -> {out / 'stats'}")


@app.command("build-wb")
def build_wb(
    output: Path = typer.Option(..., "-o", "--output", help="Output .xlsx path"),
    production_stats: Optional[Path] = typer.Option(None, "--production", help="stats/ dir from indicators (papers)"),
    impact_stats: Optional[Path] = typer.Option(None, "--impact", help="stats/ dir from indicators (citing)"),
    period: Optional[str] = typer.Option(None, "-p", "--period", help="Filter: start_year-end_year"),
) -> None:
    """Convert indicators stats/ output into an EvolutionWorkbook-compatible Excel file."""
    from hgh.io.wos.workbook import indicators_to_workbook

    if not production_stats and not impact_stats:
        typer.echo("Error: provide --production and/or --impact stats directory.")
        raise typer.Exit(1)

    try:
        result = indicators_to_workbook(
            output_xlsx=output,
            production_stats_dir=production_stats,
            impact_stats_dir=impact_stats,
            period=period,
        )
    except (ValueError, FileNotFoundError) as exc:
        typer.echo(str(exc))
        raise typer.Exit(1)

    typer.echo(f"Workbook        -> {result}")


@app.command("evolution")
def evolution(
    stats_file: Path = typer.Option(..., "-f", "--file", help="Path to local_evolution_{period}.csv"),
    output: Optional[Path] = typer.Option(None, "-o", "--output", help="Output HTML path (omit to open in browser)"),
    title: str = typer.Option("Citation Evolution", help="Chart title"),
    no_phases: bool = typer.Option(False, "--no-phases", help="Disable phase shading (Latency/Emergence/Expansion)"),
    auto_open: bool = typer.Option(False, help="Open HTML in browser after saving"),
    pdf: bool = typer.Option(False, help="Also export a PDF alongside the HTML (same file stem). Requires -o/--output and `pip install hgh[export]`."),
    png: bool = typer.Option(False, help="Also export a PNG."),
    svg: bool = typer.Option(False, help="Also export an SVG."),
    paper: Optional[str] = typer.Option(None, help="Paper size preset for static export, e.g. 'a4-landscape', 'letter'. Default: the figure's own pixel size."),
    dpi: int = typer.Option(150, help="DPI used together with --paper to compute pixel dimensions."),
) -> None:
    """Visualise a local-evolution CSV: annual citations, cumulative growth and active topics."""
    from hgh.io.wos.evolution import plot_evolution
    from hgh.io.export import build_static_export_cfg, export_figure

    if (pdf or png or svg) and output is None:
        typer.echo("Error: --pdf/--png/--svg require -o/--output (static export needs a file stem to name from).")
        raise typer.Exit(1)

    try:
        fig = plot_evolution(
            data=stats_file,
            title=title,
            show_phases=not no_phases,
            output_html=None,
            return_figure=True,
        )
    except (ValueError, FileNotFoundError) as exc:
        typer.echo(str(exc))
        raise typer.Exit(1)

    export_cfg = build_static_export_cfg(pdf=pdf, png=png, svg=svg, paper=paper, dpi=dpi)
    export_figure(fig, export_cfg, html_path=output, auto_open=auto_open, show=output is None)
    if output is not None:
        typer.echo(f"  saved: {output}")


@app.command("evolution-compare")
def evolution_compare(
    source: List[str] = typer.Option(..., "--source", "-s",
                                     help="Path to a local_evolution CSV (repeat for each corpus)"),
    label: List[str] = typer.Option(..., "--label", "-l",
                                    help="Display name for each corpus (same order as --source)"),
    output: Optional[Path] = typer.Option(None, "-o", "--output",
                                          help="Output HTML path (omit to open in browser)"),
    title: str = typer.Option("Citation Evolution  -  Comparison", help="Chart title"),
    auto_open: bool = typer.Option(False, help="Open HTML in browser after saving"),
    pdf: bool = typer.Option(False, help="Also export a PDF alongside the HTML (same file stem). Requires -o/--output and `pip install hgh[export]`."),
    png: bool = typer.Option(False, help="Also export a PNG."),
    svg: bool = typer.Option(False, help="Also export an SVG."),
    paper: Optional[str] = typer.Option(None, help="Paper size preset for static export, e.g. 'a4-landscape', 'letter'. Default: the figure's own pixel size."),
    dpi: int = typer.Option(150, help="DPI used together with --paper to compute pixel dimensions."),
) -> None:
    """Compare N citation-evolution series on a shared timeline (normalised citations,
    active topics, and annual growth rate). Repeat --source / --label for each corpus."""
    from hgh.io.wos.evolution import plot_evolution_comparison
    from hgh.io.export import build_static_export_cfg, export_figure

    if len(source) != len(label):
        typer.echo(f"Error: {len(source)} --source(s) but {len(label)} --label(s). They must match.")
        raise typer.Exit(1)

    if len(source) < 2:
        typer.echo("Error: provide at least 2 --source files to compare.")
        raise typer.Exit(1)
    if (pdf or png or svg) and output is None:
        typer.echo("Error: --pdf/--png/--svg require -o/--output (static export needs a file stem to name from).")
        raise typer.Exit(1)

    try:
        fig = plot_evolution_comparison(
            sources=source,
            labels=label,
            title=title,
            output_html=None,
            return_figure=True,
        )
    except (ValueError, FileNotFoundError) as exc:
        typer.echo(str(exc))
        raise typer.Exit(1)

    export_cfg = build_static_export_cfg(pdf=pdf, png=png, svg=svg, paper=paper, dpi=dpi)
    export_figure(fig, export_cfg, html_path=output, auto_open=auto_open, show=output is None)
    if output is not None:
        typer.echo(f"  saved: {output}")
