"""
Shared data generation for the demo scripts.

Creates a synthetic Excel workbook + taxonomy CSV that produce meaningful
coverage values (not all-1.0) by giving each micro topic a random
activation year  -  it only appears in sheets from that year onward.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


YEARS = [str(y) for y in range(2015, 2025)]

# Three-level taxonomy: (macro, meso, micro)
TAXONOMY = [
    ("1 Clinical Sciences",  "1.1 Cardiology",        "1.1.1 Heart Failure"),
    ("1 Clinical Sciences",  "1.1 Cardiology",        "1.1.2 Arrhythmia"),
    ("1 Clinical Sciences",  "1.1 Cardiology",        "1.1.3 Coronary Disease"),
    ("1 Clinical Sciences",  "1.2 Neurology",         "1.2.1 Stroke"),
    ("1 Clinical Sciences",  "1.2 Neurology",         "1.2.2 Epilepsy"),
    ("1 Clinical Sciences",  "1.2 Neurology",         "1.2.3 Dementia"),
    ("1 Clinical Sciences",  "1.3 Oncology",          "1.3.1 Breast Cancer"),
    ("1 Clinical Sciences",  "1.3 Oncology",          "1.3.2 Lung Cancer"),
    ("1 Clinical Sciences",  "1.3 Oncology",          "1.3.3 Colorectal Cancer"),
    ("2 Physics",            "2.1 Quantum Physics",   "2.1.1 Quantum Computing"),
    ("2 Physics",            "2.1 Quantum Physics",   "2.1.2 Quantum Entanglement"),
    ("2 Physics",            "2.2 Astrophysics",      "2.2.1 Dark Matter"),
    ("2 Physics",            "2.2 Astrophysics",      "2.2.2 Exoplanets"),
    ("2 Physics",            "2.2 Astrophysics",      "2.2.3 Black Holes"),
    ("3 Social Sciences",    "3.1 Economics",         "3.1.1 Macroeconomics"),
    ("3 Social Sciences",    "3.1 Economics",         "3.1.2 Behavioral Economics"),
    ("3 Social Sciences",    "3.2 Sociology",         "3.2.1 Social Networks"),
    ("3 Social Sciences",    "3.2 Sociology",         "3.2.2 Urban Studies"),
]

MICROS = [row[2] for row in TAXONOMY]


def generate_demo_files(out_dir: Path, seed: int = 42) -> tuple[Path, Path]:
    """
    Write taxonomy.csv and workbook.xlsx to *out_dir*.

    Returns (taxonomy_path, workbook_path).

    Design choices that make coverage values meaningful:
      - Each micro topic has a random activation year (drawn from the first
        half of the time span), before which its count is 0.
      - Counts grow with a gentle upward trend after activation.
      - Impact is sparser and more delayed than production.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    taxonomy_path = out_dir / "taxonomy.csv"
    wb_path = out_dir / "workbook.xlsx"

    if taxonomy_path.exists() and wb_path.exists():
        return taxonomy_path, wb_path

    pd.DataFrame(TAXONOMY, columns=["macro", "meso", "micro"]).to_csv(
        taxonomy_path, index=False
    )

    rng = np.random.default_rng(seed)
    n_micro = len(MICROS)
    n_years = len(YEARS)

    # Activation index (0 = active from first year, n-1 = only last year)
    # Production: activated earlier on average
    prod_activation = rng.integers(0, n_years // 2 + 1, size=n_micro)
    # Impact: activated 1-3 years later than production (citation lag)
    impact_activation = np.clip(
        prod_activation + rng.integers(1, 4, size=n_micro), 0, n_years - 1
    )

    def make_sheet(year_idx: int, kind: str) -> pd.DataFrame:
        activation = prod_activation if kind == "production" else impact_activation
        rows = []
        for j, micro in enumerate(MICROS):
            if year_idx < activation[j]:
                # Topic not yet active  -  count is 0 (excluded from coverage)
                rows.append({"topic": micro, "count": 0, "percent": 0.0})
            else:
                elapsed = year_idx - activation[j]  # years since activation
                trend_factor = 1.0 + 0.15 * elapsed
                if kind == "production":
                    base = int(rng.integers(30, 150))
                    count = int(base * trend_factor + rng.integers(0, 20))
                else:
                    base = int(rng.integers(10, 80))
                    count = int(base * trend_factor * 0.7 + rng.integers(0, 15))
                rows.append({"topic": micro, "count": count, "percent": 0.0})

        df = pd.DataFrame(rows)
        total = df["count"].sum()
        df["percent"] = (df["count"] / max(total, 1) * 100).round(2)
        return df

    with pd.ExcelWriter(wb_path, engine="openpyxl") as writer:
        for i, year in enumerate(YEARS):
            make_sheet(i, "production").to_excel(writer, sheet_name=year, index=False)
            make_sheet(i, "impact").to_excel(writer, sheet_name=f"{year}_c", index=False)

    return taxonomy_path, wb_path


def get_classification_df() -> pd.DataFrame:
    """Return a macro/meso DataFrame for use with the visualization functions."""
    return (
        pd.DataFrame([(row[0], row[1]) for row in TAXONOMY], columns=["macro", "meso"])
        .drop_duplicates()
        .reset_index(drop=True)
    )
