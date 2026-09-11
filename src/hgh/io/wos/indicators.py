"""Compute yearly bibliometric indicators from a labeled WoS file."""

from __future__ import annotations

import json
import math
import os
import re
from pathlib import Path
from typing import Union

import pandas as pd

from rich.progress import track

from hgh.palette import color_for_position
from hgh.periods import parse_period_range

from hgh.io.wos.reader import parse_wos_file, parse_c1

# Minimal country normalisation table (extend as needed)
_COUNTRY_THESAURUS: dict[str, str] = {
    'PA 16802': 'USA',
    'CA 92664': 'USA',
}

# Sentinel used for "Not Classified" nodes (0 is not accepted by VOSviewer)
_UNCLASSIFIED_CLUSTER = 1000
_UNCLASSIFIED_COLOR = "#D9D9D9"


def _vos_cluster_colors(n_clusters: int = 10) -> dict[int, str]:
    """VOSviewer cluster id -> hex color, drawn from hgh.palette's identity
    color for the corresponding macro position (cluster N -> position N-1),
    so a macro reads as the same color here and in the HGH heatmaps.
    1000 (unclassified) always gets the fixed neutral gray -- it isn't a
    real macro position, so it never goes through the palette.
    """
    colors = {c: color_for_position(c - 1, as_hex=True) for c in range(1, n_clusters + 1)}
    colors[_UNCLASSIFIED_CLUSTER] = _UNCLASSIFIED_COLOR
    return colors


def _vos_config() -> dict:
    return {
        'color_schemes': {
            'cluster_colors': [
                {'cluster': cluster, 'color': color}
                for cluster, color in _vos_cluster_colors().items()
            ]
        },
        'parameters': {
            'attraction': 2,
            'repulsion': 1,
            'largest_component': False,
            'merge_small_clusters': False,
            'curved_links': True,
            'show_info': True,
            'simple_ui': False,
        },
    }


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _norm_country(cu: str) -> str:
    cu = (cu or '').strip().rstrip('.').strip()
    cu = _COUNTRY_THESAURUS.get(cu, cu)
    if re.search(r'\bUSA\b', cu):
        cu = 'USA'
    return cu


def _cluster_from_meso(meso: str) -> int:
    if not meso or 'Not Classified' in meso:
        return _UNCLASSIFIED_CLUSTER
    m = re.match(r'^\d+\.(\d+)', meso)
    return int(m.group(1)) if m else _UNCLASSIFIED_CLUSTER


def _cluster_from_macro(macro: str) -> int:
    if not macro or 'Not Classified' in macro:
        return _UNCLASSIFIED_CLUSTER
    m = re.match(r'^(\d+)', macro)
    return int(m.group(1)) if m else _UNCLASSIFIED_CLUSTER


def _network_node_id(label: str, prefix: str = '') -> str:
    raw = label.replace('MCT - ', '').strip()
    raw = raw[:raw.find(' ')] if ' ' in raw else raw
    raw = raw.replace('.', '_').replace('/', '_').replace(' ', '_')
    return f'{prefix}{raw}' if prefix else raw


def _empty_topic_stats(meso: str, macro: str) -> dict:
    return {
        'tmso': meso, 'tmac': macro,
        'n_authors': 0, 'ave_authors': 0,
        'times_cited': 0, 'ave_cited': 0,
        'n_references': 0, 'ave_references': 0,
        'p_documents': 0, 'n_documents': 0, 'pt_documents': 0,
        'documents': [], 'keywords': {},
        'countries': {'international_colaboration': 0},
        'languages': {}, 'institutions': {},
        'document_types': {}, 'wos_categories': {},
        'n_wos_categories': 0,
        'p_doc_inter_colab': 0,
    }


def _add_record(result: dict, record: dict, total: int) -> None:
    ut = (record.get('UT') or '').strip()
    micro = record.get('IT') or 'Not Classified'
    meso = record.get('ET') or 'Not Classified TMSO'
    macro = record.get('AT') or 'Not Classified TMAC'

    if micro not in result:
        result[micro] = _empty_topic_stats(meso, macro)

    data = result[micro]
    n_authors = len(record.get('AF') or record.get('AU') or [])
    data['n_authors'] += n_authors
    data['times_cited'] += record.get('TC') or 0
    data['n_references'] += record.get('NR') or 0
    data['documents'].append(ut)

    la = record.get('LA') or 'UnknownLA'
    for d_type in (record.get('DT') or ['UnknownDT']):
        data['document_types'].setdefault(d_type, []).append(ut)
    data['languages'].setdefault(la, []).append(ut)

    doc_countries: list[str] = []
    doc_institutions: list[str] = []
    for aff in parse_c1(record.get('C1', [])):
        country = _norm_country(aff.get('country', ''))
        institution = aff.get('institution', '')
        if country:
            doc_countries.append(country)
        if institution:
            doc_institutions.append(institution)

    if not doc_countries:
        doc_countries = ['UnknownCU']

    unique_countries: list[str] = []
    for cu in doc_countries:
        data['countries'].setdefault(cu, [])
        if ut not in data['countries'][cu]:
            data['countries'][cu].append(ut)
        if cu not in unique_countries:
            unique_countries.append(cu)
    if len(unique_countries) > 1:
        data['countries']['international_colaboration'] += 1

    for kw in (record.get('ID') or ['UnknownKW']):
        items = data['keywords'].setdefault(kw, [])
        if ut not in items:
            items.append(ut)

    for cat in (record.get('WC') or ['UnknownWC']):
        items = data['wos_categories'].setdefault(cat, [])
        if ut not in items:
            items.append(ut)

    for inst in (doc_institutions or ['UnknownInst']):
        items = data['institutions'].setdefault(inst, [])
        if ut not in items:
            items.append(ut)

    n_docs = len(data['documents'])
    data['ave_authors'] = round(data['n_authors'] / n_docs, 2)
    data['ave_cited'] = round(data['times_cited'] / n_docs, 2)
    data['ave_references'] = round(data['n_references'] / n_docs, 2)
    data['n_documents'] = n_docs
    data['p_documents'] = round(n_docs / total * 100, 2) if total else 0
    data['pt_documents'] = len(data['document_types'])
    data['n_wos_categories'] = len(data['wos_categories'])
    data['p_doc_inter_colab'] = round(
        data['countries']['international_colaboration'] / n_docs * 100, 2
    )


def _to_rows(result: dict) -> list[dict]:
    rows = []
    for ct, data in result.items():
        meso = data['tmso'] or ''
        macro = data['tmac'] or ''
        rows.append({
            'label': ct,
            'ave_cited': data['ave_cited'],
            'ave_authors': data['ave_authors'],
            'ave_references': data['ave_references'],
            'n_documents': data['n_documents'],
            'p_documents': data['p_documents'],
            'n_document_types': data['pt_documents'],
            'n_wos_categories': data['n_wos_categories'],
            'p_doc_inter_colab': data['p_doc_inter_colab'],
            'meso_topic': meso,
            'meso_topic_cluster': _cluster_from_meso(meso),
            'macro_topic': macro,
            'macro_topic_cluster': _cluster_from_macro(macro),
        })
    return rows


_GOLDEN_ANGLE = math.pi * (3.0 - math.sqrt(5.0))  # ~ 2.399 rad


def _radial_positions(
    indicator_rows: list[dict],
    *,
    R: float = 10.0,
    r_spread: float = 1.5,
) -> dict[str, tuple[float, float]]:
    """
    Compute (x, y) for each node using a radial-cluster layout.

    Clusters 1-10 are distributed evenly around a circle of radius *R*.
    Within each cluster nodes are arranged in a golden-angle spiral sorted
    by n_documents descending, so the most active topics sit closest to the
    cluster centre.  The unclassified cluster (1000) is placed at a fixed
    position below the ego node.

    Returns a dict mapping node label -> (x, y).  The ego node is not
    included (it is always placed at (0, 0) by the caller).
    """
    # Group nodes by cluster, skip "Not Classified" label
    clusters: dict[int, list[dict]] = {}
    for node in indicator_rows:
        if node['label'] == 'Not Classified':
            continue
        c = int(node['macro_topic_cluster'])
        clusters.setdefault(c, []).append(node)

    # Sort nodes within each cluster by n_documents descending
    for c in clusters:
        clusters[c].sort(key=lambda n: n['n_documents'], reverse=True)

    # Determine ordered cluster ids (exclude unclassified sentinel)
    ordered = sorted(c for c in clusters if c != _UNCLASSIFIED_CLUSTER)
    n_clusters = len(ordered)

    # Pre-compute cluster centres
    centres: dict[int, tuple[float, float]] = {}
    for i, c in enumerate(ordered):
        angle = 2.0 * math.pi * i / max(n_clusters, 1)
        centres[c] = (R * math.cos(angle), R * math.sin(angle))

    # Unclassified cluster: fixed position below
    if _UNCLASSIFIED_CLUSTER in clusters:
        centres[_UNCLASSIFIED_CLUSTER] = (0.0, -(R * 1.5))

    positions: dict[str, tuple[float, float]] = {}
    for c, nodes in clusters.items():
        cx, cy = centres[c]
        for idx, node in enumerate(nodes):
            r = r_spread * math.sqrt(idx + 1)
            theta = idx * _GOLDEN_ANGLE
            positions[node['label']] = (
                round(cx + r * math.cos(theta), 4),
                round(cy + r * math.sin(theta), 4),
            )

    return positions


# Empty DataFrame used as a placeholder for years with no records
_EMPTY_DF = pd.DataFrame(columns=[
    'label', 'ave_cited', 'ave_authors', 'ave_references',
    'n_documents', 'p_documents', 'n_document_types', 'n_wos_categories',
    'p_doc_inter_colab', 'meso_topic', 'meso_topic_cluster',
    'macro_topic', 'macro_topic_cluster',
])


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def compute_indicators(
    labeled_file: Union[str, Path],
    output_dir: Union[str, Path],
    period: str,
    ego_label: str,
    *,
    target_prefix: str = 'citing_papers_all_articles',
    cumulative: bool = False,
) -> pd.DataFrame:
    """
    Compute yearly bibliometric indicators from *labeled_file*.

    Outputs written to *output_dir*:
        stats/df_stats_{year}.csv           -  full indicator table per year
        stats/som_matrix_stats_{year}.csv   -  indicator table without taxonomy cols
        indicators/{prefix}_{year}_labeled_stats.json
        networks/ct_network_{year}.json     -  ego-network JSON

    Returns a summary DataFrame with columns:
        year, n_records, n_records_new, n_records_cumulative, n_topics
    """
    labeled_file = str(labeled_file)
    output_dir = Path(output_dir)

    if not os.path.exists(labeled_file):
        raise FileNotFoundError(f'Labeled file not found: {labeled_file}')

    for sub in ('stats', 'indicators', 'networks'):
        (output_dir / sub).mkdir(parents=True, exist_ok=True)

    start_year, end_year = parse_period_range(period)

    records = [r for r in parse_wos_file(labeled_file) if r.get('UT') and r.get('PY')]
    print(f'{len(records):,} records loaded from {labeled_file}')

    rows_summary: list[dict] = []
    cumulative_seen: set[str] = set()

    for year in track(range(start_year, end_year + 1), description="Processing years..."):
        if cumulative:
            year_records = [r for r in records if start_year <= (r.get('PY') or 0) <= year]
        else:
            year_records = [r for r in records if r.get('PY') == year]

        if not year_records:
            _EMPTY_DF.to_csv(output_dir / 'stats' / f'df_stats_{year}.csv', index=False)
            _EMPTY_DF.drop(
                columns=['meso_topic', 'meso_topic_cluster', 'macro_topic', 'macro_topic_cluster']
            ).to_csv(output_dir / 'stats' / f'som_matrix_stats_{year}.csv', index=False, sep=';')
            rows_summary.append({
                'year': year, 'n_records': 0, 'n_records_new': 0,
                'n_records_cumulative': len(cumulative_seen), 'n_topics': 0,
            })
            continue

        result: dict = {}
        total = len(year_records)
        for rec in year_records:
            _add_record(result, rec, total)

        indicator_rows = _to_rows(result)

        ind_path = output_dir / 'indicators' / f'{target_prefix}_{year}_labeled_stats.json'
        with open(ind_path, 'w', encoding='utf-8') as f:
            json.dump(result, f, indent=4)

        df = pd.DataFrame(indicator_rows)
        df.to_csv(output_dir / 'stats' / f'df_stats_{year}.csv', index=False)
        df.drop(
            columns=['meso_topic', 'meso_topic_cluster', 'macro_topic', 'macro_topic_cluster']
        ).to_csv(output_dir / 'stats' / f'som_matrix_stats_{year}.csv', index=False, sep=';')

        build_egonet(
            indicator_rows=indicator_rows,
            ego_label=ego_label,
            destination=str(output_dir / 'networks' / f'ct_network_{year}.json'),
            total_documents=total,
        )

        year_ids = {r.get('UT') for r in year_records}
        new_ids = year_ids - cumulative_seen
        cumulative_seen.update(year_ids)
        rows_summary.append({
            'year': year,
            'n_records': total,
            'n_records_new': len(new_ids),
            'n_records_cumulative': len(cumulative_seen),
            'n_topics': len(result),
        })

    summary_df = pd.DataFrame(rows_summary)
    summary_df.to_csv(output_dir / 'stats' / f'local_evolution_{period}.csv', index=False)
    print(f'Local evolution CSV -> {output_dir / "stats" / f"local_evolution_{period}.csv"}')
    return summary_df


def build_egonet(
    indicator_rows: list[dict],
    ego_label: str,
    destination: str,
    total_documents: int,
) -> None:
    """Write an ego-network JSON file from *indicator_rows*.

    Alter nodes are positioned using a radial-cluster layout: each macro
    cluster occupies a fixed angular sector around the ego, and nodes within
    a cluster are arranged in a golden-angle spiral sorted by document count
    descending.  Cluster 1000 (Not Classified) is placed below the ego.
    """
    main_node_id = _network_node_id(ego_label, prefix='MCT.')
    display_label = ego_label if ego_label.startswith('MCT - ') else f'MCT - {ego_label}'
    network: dict = {'network': {'items': [], 'links': []}}

    network['network']['items'].append({
        'id': main_node_id,
        'label': display_label,
        'x': 0, 'y': 0, 'cluster': _UNCLASSIFIED_CLUSTER,
        'weights': {'WoS Categories': 0, 'Document Types': 0, 'Documents': total_documents},
        'scores': {
            'Ave. citations': 0, 'Ave. authorships': 0, 'Ave. references': 0,
            'Percent of documents': 100 if total_documents else 0,
            'Percent of documents Int. Coll.': 0,
        },
    })

    positions = _radial_positions(indicator_rows)

    for node in indicator_rows:
        if node['label'] == 'Not Classified':
            continue
        node_id = _network_node_id(node['label'])
        x, y = positions.get(node['label'], (0.0, 0.0))
        network['network']['items'].append({
            'id': node_id,
            'label': node['label'],
            'x': x, 'y': y,
            'cluster': node['macro_topic_cluster'],
            'weights': {
                'WoS Categories': node['n_wos_categories'],
                'Document Types': node['n_document_types'],
                'Documents': node['n_documents'],
            },
            'scores': {
                'Ave. citations': node['ave_cited'],
                'Ave. authorships': node['ave_authors'],
                'Ave. references': node['ave_references'],
                'Percent of documents': node['p_documents'],
                'Percent of documents Int. Coll.': node['p_doc_inter_colab'],
            },
        })
        network['network']['links'].append({
            'source_id': node_id,
            'target_id': main_node_id,
            'strength': node['n_documents'],
        })

    network['config'] = _vos_config()

    with open(destination, 'w', encoding='utf-8') as f:
        json.dump(network, f, indent=4)
