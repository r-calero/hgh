"""Merge and deduplicate WoS split plain-text export files."""

from __future__ import annotations

import glob
import os
import re
from pathlib import Path
from typing import Union

from rich.progress import track


def _default_output_name(prefix: str) -> str:
    if prefix == 'papers':
        return 'papers_all_articles.txt'
    if prefix == 'citing':
        return 'citing_papers_all_articles.txt'
    return f'{prefix}_all_articles.txt'


def collect_sources(
    folder: Union[str, Path],
    prefix: str = 'papers',
    pattern: str = '',
    output_name: str = '',
) -> list[str]:
    """
    Return sorted list of WoS source files in *folder* matching *prefix* or *pattern*.

    Files named like ``prefix.txt`` or ``prefix_N.txt`` are included.
    The merged output file (*output_name*) is excluded from the list.
    """
    folder = str(folder)
    output_name = output_name or _default_output_name(prefix)

    if pattern:
        candidates = glob.glob(os.path.join(folder, pattern))
    else:
        candidates = [
            os.path.join(folder, name)
            for name in os.listdir(folder)
            if re.match(rf'^{re.escape(prefix)}(?:_\d+)?\.txt$', name)
        ]

    def sort_key(path: str):
        name = os.path.basename(path)
        if name == f'{prefix}.txt':
            return (-1, name)
        m = re.search(r'_(\d+)\.txt$', name)
        if m:
            return (int(m.group(1)), name)
        return (10 ** 9, name)

    return sorted(
        [p for p in candidates if os.path.isfile(p) and os.path.basename(p) != output_name],
        key=sort_key,
    )


def merge_sources(
    sources: list[Union[str, Path]],
    destination: Union[str, Path],
    *,
    dry_run: bool = False,
) -> tuple[int, int]:
    """
    Merge *sources* into *destination*, deduplicating by UT field.

    Returns ``(n_unique, n_total_seen)``.
    When *dry_run* is True no file is written.
    """
    seen: set[str] = set()
    records: list[str] = []
    n_total = 0

    for src in track(sources, description="Merging files..."):
        with open(str(src), encoding='utf-8-sig') as fh:
            content = fh.read()
        for chunk in re.split(r'\nER[ \t]*(?:\n|$)', content):
            lines = [
                line for line in chunk.strip().splitlines()
                if not line.startswith(('FN ', 'VR ', 'EF'))
            ]
            body = '\n'.join(lines).strip()
            if not body:
                continue
            m = re.search(r'^UT\s+(.+)$', body, re.MULTILINE)
            if not m:
                continue
            n_total += 1
            ut = m.group(1).strip()
            if ut not in seen:
                seen.add(ut)
                records.append(body)

    if records and not dry_run:
        with open(str(destination), 'w', encoding='utf-8') as fh:
            fh.write('FN Clarivate Analytics Web of Science\nVR 1.0\n')
            for record in records:
                fh.write(record + '\nER\n\n')
            fh.write('EF\n')

    return len(records), n_total


def merge_folder(
    folder: Union[str, Path],
    *,
    prefix: str = 'papers',
    pattern: str = '',
    output: str = '',
    force: bool = False,
    dry_run: bool = False,
) -> tuple[str, int, int]:
    """
    High-level helper: collect sources from *folder* and merge them.

    Returns ``(destination_path, n_unique, n_total)``.
    Raises ``FileExistsError`` if the output already exists and *force* is False.
    Raises ``FileNotFoundError`` if no source files are found.
    """
    folder = str(folder)
    output_name = output or _default_output_name(prefix)
    destination = os.path.join(folder, output_name)

    if os.path.exists(destination) and not force and not dry_run:
        raise FileExistsError(f'Output already exists: {destination}. Use force=True to overwrite.')

    sources = collect_sources(folder, prefix=prefix, pattern=pattern, output_name=output_name)
    if not sources:
        selector = pattern if pattern else f'{prefix}.txt / {prefix}_N.txt'
        raise FileNotFoundError(f'No source files found in {folder} matching {selector}')

    n_unique, n_total = merge_sources(sources, destination, dry_run=dry_run)
    return destination, n_unique, n_total
