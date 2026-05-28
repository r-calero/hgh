"""WoS plain-text record reader (no external dependencies)."""

from __future__ import annotations

import re
from typing import Generator

# Fields where each continuation line is a separate list item
_ITEM_PER_LINE = frozenset({'AU', 'AF', 'C1', 'C3', 'CR', 'OI', 'RI', 'EM'})

# Fields split on semicolons into lists
_SEMI_SPLIT = frozenset({'DE', 'ID', 'WC', 'SC', 'DT', 'WE'})

# Fields coerced to int
_INT_FIELDS = frozenset({'PY', 'EY', 'TC', 'Z9', 'NR', 'U1', 'U2', 'PG'})

# File-level tags to skip
_FILE_TAGS = frozenset({'FN', 'VR', 'EF'})

# Regex for C1 blocks: [Author1; Author2] Institution, City, Country
_C1_BLOCK = re.compile(r'\[([^\]]+)\]\s*([^;]+)')


def parse_wos_file(filepath: str) -> Generator[dict, None, None]:
    """
    Yield one dict per record from a WoS plain-text export file.

    List fields (AU, AF, C1, C3, CR, OI, RI, EM) are returned as lists.
    Semicolon-delimited fields (DE, ID, WC, SC, DT, WE) are split into lists.
    Integer fields (PY, TC, NR, ...) are returned as int or None.
    All other fields  -  including custom tags (AT, ET, IT, DG)  -  are stripped strings.
    """
    current: dict = {}
    tag: str | None = None

    with open(filepath, 'r', encoding='utf-8-sig', errors='replace') as fh:
        for raw_line in fh:
            line = raw_line.rstrip('\r\n')
            if not line:
                continue

            if line.startswith('ER'):
                if current:
                    yield _finalize_record(current)
                current = {}
                tag = None
                continue

            if line[:2] == '  ':
                if tag is None:
                    continue
                value = line[3:] if len(line) > 3 else ''
                if not value:
                    continue
                if tag in _ITEM_PER_LINE:
                    current[tag].append(value)
                else:
                    existing = current.get(tag, '')
                    current[tag] = (existing + '; ' + value) if existing else value
            else:
                tag = line[:2].strip()
                if not tag or tag in _FILE_TAGS:
                    tag = None
                    continue
                value = line[3:] if len(line) > 3 else ''
                if tag in _ITEM_PER_LINE:
                    current[tag] = [value] if value else []
                else:
                    current[tag] = value

    if current:
        yield _finalize_record(current)


def _finalize_record(raw: dict) -> dict:
    result = {}
    for tag, val in raw.items():
        if isinstance(val, list):
            result[tag] = val
        elif tag in _SEMI_SPLIT:
            result[tag] = [x.strip() for x in val.split(';') if x.strip()]
        elif tag in _INT_FIELDS:
            try:
                result[tag] = int(str(val).strip())
            except (ValueError, AttributeError):
                result[tag] = None
        else:
            result[tag] = val.strip() if isinstance(val, str) else val
    return result


def parse_c1(raw) -> list[dict]:
    """
    Parse the WoS C1 (author addresses) field.

    Returns a list of dicts with keys:
        raw, authors, institution, department, city, country
    """
    if not raw:
        return []

    if isinstance(raw, list):
        raw = '; '.join(raw)

    results = []
    blocks = _C1_BLOCK.findall(raw)

    if blocks:
        for authors_str, address_str in blocks:
            authors = [a.strip() for a in authors_str.split(';') if a.strip()]
            parsed = _parse_address(address_str.strip(), authors)
            parsed['raw'] = f'[{authors_str.strip()}] {address_str.strip()}'
            results.append(parsed)
    else:
        for segment in raw.split(';'):
            segment = segment.strip()
            if segment:
                parsed = _parse_address(segment, [])
                parsed['raw'] = segment
                results.append(parsed)

    return results


def _parse_address(address: str, authors: list) -> dict:
    parts = [p.strip() for p in address.split(',')]
    country = parts[-1] if len(parts) >= 1 else ''
    city = parts[-2] if len(parts) >= 2 else ''
    dept_keywords = (
        'dept', 'department', 'school', 'faculty',
        'division', 'lab', 'laboratory', 'center', 'centre',
        'institute', 'unit', 'group', 'section',
    )
    institution_parts = parts[:-2] if len(parts) >= 2 else parts
    department = ''
    if institution_parts and any(kw in institution_parts[-1].lower() for kw in dept_keywords):
        department = institution_parts[-1]
        institution_parts = institution_parts[:-1]
    institution = ', '.join(institution_parts)
    return {
        'authors': authors,
        'institution': institution,
        'department': department,
        'city': city,
        'country': country,
    }
