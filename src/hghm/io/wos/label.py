"""Label merged WoS records with citation-topic taxonomy fields (AT/ET/IT)."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Union

import pandas as pd
from rich.progress import track


def label_file(
    source: Union[str, Path],
    taxonomy: Union[str, Path],
    *,
    ct_file: Union[str, Path, None] = None,
    default_topic: str = '',
    output: Union[str, Path, None] = None,
    force: bool = False,
) -> tuple[str, int, int]:
    """
    Enrich a merged WoS plain-text file with topic labels.

    For each record the function looks up its UT in *ct_file* (CSV with columns
    ``Accession Number`` and ``Research Area``) to find the micro topic, then
    resolves macro/meso from *taxonomy* (CSV with columns ``Micro_Topic``,
    ``Meso_Topic``, ``Macro_Topic``).

    Three new fields are appended after each ``UT`` line:
        AT   -  macro topic
        ET   -  meso topic
        IT   -  micro topic

    Parameters
    ----------
    source:
        Path to the merged WoS ``.txt`` file to label.
    taxonomy:
        CSV with columns ``Micro_Topic``, ``Meso_Topic``, ``Macro_Topic``.
    ct_file:
        Optional CSV mapping ``Accession Number`` -> ``Research Area``.
    default_topic:
        When given, every record receives this micro topic regardless of *ct_file*.
    output:
        Destination path for the labeled file.  Defaults to
        ``<source_stem>_labeled.txt`` in the same directory.
    force:
        Overwrite *output* if it already exists.

    Returns
    -------
    (output_path, n_labeled, n_not_labeled)
    """
    source = str(source)
    taxonomy = str(taxonomy)

    if not os.path.exists(source):
        raise FileNotFoundError(f'Source file not found: {source}')

    output_path = str(output) if output else source.replace('.txt', '_labeled.txt')
    if os.path.exists(output_path) and not force:
        raise FileExistsError(f'Output already exists: {output_path}. Use force=True to overwrite.')

    if not os.path.exists(taxonomy):
        raise FileNotFoundError(f'Taxonomy file not found: {taxonomy}')

    df_tax = pd.read_csv(taxonomy)
    _check_columns(df_tax, {'Micro_Topic', 'Meso_Topic', 'Macro_Topic'}, taxonomy)

    # Build micro -> (macro, meso) lookup
    tax_map: dict[str, tuple[str, str]] = {
        row['Micro_Topic']: (row['Macro_Topic'], row['Meso_Topic'])
        for _, row in df_tax.iterrows()
    }

    # Build WOS ID -> micro topic from ct_file
    ct_map: dict[str, str] = {}
    if ct_file:
        ct_path = str(ct_file)
        if not os.path.exists(ct_path):
            raise FileNotFoundError(f'CT file not found: {ct_path}')
        df_ct = pd.read_csv(ct_path)
        _check_columns(df_ct, {'Accession Number', 'Research Area'}, ct_path)
        df_ct = df_ct[df_ct['Accession Number'].str.contains('WOS:', na=False)]
        ct_map = dict(zip(df_ct['Accession Number'], df_ct['Research Area']))

    # Resolve default topic labels once
    default_labels: tuple[str, str] | None = None
    if default_topic:
        if default_topic not in tax_map:
            raise ValueError(f'Default topic not found in taxonomy: {default_topic}')
        default_labels = tax_map[default_topic]

    records_labeled: dict[str, dict] = {}
    not_labeled: list[str] = []

    with open(source, 'r', encoding='utf-8-sig') as fh_in:
        lines = fh_in.readlines()

    with open(output_path, 'w', encoding='utf-8') as fh_out:

        for line in track(lines, description="Labeling records..."):
            fh_out.write(line)
            m = re.match(r'^UT\s(WOS:\w+)', line)
            if not m:
                continue

            wos_id = m.group(1).strip()

            if wos_id in records_labeled:
                entry = records_labeled[wos_id]
                fh_out.write(f"AT {entry['macro']}\n")
                fh_out.write(f"ET {entry['meso']}\n")
                fh_out.write(f"IT {entry['micro']}\n")
                continue

            micro: str | None = None
            macro: str = ''
            meso: str = ''

            if default_labels is not None:
                micro = default_topic
                macro, meso = default_labels
            else:
                citation_topic = ct_map.get(wos_id)
                if citation_topic and citation_topic != 'No Topic Assigned':
                    labels = tax_map.get(citation_topic)
                    if labels:
                        micro = citation_topic
                        macro, meso = labels

            if micro:
                records_labeled[wos_id] = {'micro': micro, 'meso': meso, 'macro': macro}
                fh_out.write(f"AT {macro}\n")
                fh_out.write(f"ET {meso}\n")
                fh_out.write(f"IT {micro}\n")
            else:
                not_labeled.append(wos_id)

    unique_not_labeled = sorted(set(not_labeled))
    if unique_not_labeled:
        not_labeled_path = source.replace('.txt', '_not_labeled.json')
        with open(not_labeled_path, 'w', encoding='utf-8') as fh:
            json.dump(unique_not_labeled, fh, indent=4)

    return output_path, len(records_labeled), len(unique_not_labeled)


def _check_columns(df: pd.DataFrame, required: set[str], path: str) -> None:
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f'{path} is missing columns: {", ".join(sorted(missing))}')
