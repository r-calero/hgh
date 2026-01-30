from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterator, List, Literal, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

Kind = Literal["production", "impact"]
ValueField = Literal["count", "percent"]

# Modos soportados (mantengo nombres que ya usas en CLI/main.py)
NormMode = Literal[
    "auto",
    "max_row",          # N2: dentro de cada término, divide por su máximo en el período
    "max_observed_row", # N2b: divide por el máximo número de micros observados (NEW)
    "period_max",       # N2 (alternativa): dentro de cada año, divide por el máximo del año
    "coverage",         # N1: impactados/posibles (requiere jerarquía >= 3 y target != leaf)
    "hill",             # N3: Hill_q normalizado (requiere jerarquía >= 3 y target != leaf)
    "impacted_max_row", # N4: (#impactados en año)/(max #impactados del período) por término
]


@dataclass(frozen=True)
class SheetBlock:
    period: str
    kind: Kind
    df: pd.DataFrame


class EvolutionWorkbook:
    """
    Lee un Excel con pestañas por período:
      - 'YYYY'   => producción
      - 'YYYY_c' => impacto

    Cada pestaña debe tener columnas: topic, count, percent

    IMPORTANTE (retrocompatibilidad):
      - expone wb.production y wb.impact (dict period->df)
      - evolution_matrix() acepta hill_base y drop_all_zero_rows como en tu main.py
    """

    def __init__(
        self,
        excel_path: Union[str, Path],
        *,
        impact_suffix: str = "_c",
        topic_col: str = "topic",
        count_col: str = "count",
        percent_col: str = "percent",
    ) -> None:
        self.excel_path = Path(excel_path)
        self.impact_suffix = impact_suffix
        self.topic_col = topic_col
        self.count_col = count_col
        self.percent_col = percent_col

        # Retrocompatible: estos nombres los espera main.py
        self.production: Dict[str, pd.DataFrame] = {}
        self.impact: Dict[str, pd.DataFrame] = {}

        self._load()

    # ------------------------------------------------------------
    # Load / parse
    # ------------------------------------------------------------

    @staticmethod
    def _period_sort_key(p: str) -> Tuple[int, str]:
        """Orden natural: si es numérico (año) lo ordena como entero, si no lexicográfico."""
        try:
            return (0, f"{int(p):09d}")
        except Exception:
            return (1, p)

    def _load(self) -> None:
        xls = pd.ExcelFile(self.excel_path)
        for sheet in xls.sheet_names:
            df = pd.read_excel(self.excel_path, sheet_name=sheet)

            required = {self.topic_col, self.count_col, self.percent_col}
            missing = required - set(df.columns)
            if missing:
                # Skip sheets that don't have required columns (might be metadata sheets)
                continue

            df = df[[self.topic_col, self.count_col, self.percent_col]].copy()

            # Classify sheets:
            # - Impact: year_c (e.g., "2008_c")
            # - Production: pure year (e.g., "2008")
            # - Ignore: anything else (e.g., "2008_wc", "2008_cwc")
            
            if sheet.endswith(self.impact_suffix):
                # Impact sheet: remove suffix to get year
                period = sheet[: -len(self.impact_suffix)]
                self.impact[str(period)] = df
            elif self._is_pure_year(sheet):
                # Production sheet: must be a pure year (no suffixes)
                self.production[str(sheet)] = df
            # else: ignore (e.g., "2008_wc", "2008_cwc", metadata sheets)

    @staticmethod
    def _is_pure_year(sheet_name: str) -> bool:
        """
        Check if sheet name is a pure year (e.g., "2008", "2015").
        Returns False for sheets with suffixes like "2008_wc", "2008_cwc".
        """
        sheet_name = str(sheet_name).strip()
        
        # Must be 4 digits only (YYYY format)
        if len(sheet_name) == 4 and sheet_name.isdigit():
            year = int(sheet_name)
            # Reasonable year range for research data
            if 1900 <= year <= 2100:
                return True
        
        return False

        if not self.production and not self.impact:
            raise ValueError(f"No valid sheets found in: {self.excel_path}")

    # ------------------------------------------------------------
    # Iteration helpers
    # ------------------------------------------------------------

    def periods(self, kind: Kind) -> List[str]:
        d = self.production if kind == "production" else self.impact
        return sorted(d.keys(), key=self._period_sort_key)

    def iter_blocks(self, kind: Kind) -> Iterator[SheetBlock]:
        d = self.production if kind == "production" else self.impact
        for p in self.periods(kind):
            yield SheetBlock(period=p, kind=kind, df=d[p])

    # ------------------------------------------------------------
    # Evolution matrix (API que tu main.py espera)
    # ------------------------------------------------------------

    def evolution_matrix(
        self,
        *,
        hierarchy,
        leaf_level_in_data: str,
        target_level: str,
        kind: Kind,
        value_field: ValueField = "count",
        normalization_mode: NormMode = "auto",
        hill_q: float = 1.0,
        hill_base: str = "possible",          # <- main.py lo pasa SIEMPRE
        drop_all_zero_rows: bool = False,     # <- CHANGED: Default False to keep all rows
    ) -> pd.DataFrame:
        """
        Devuelve una matriz index=target_level_terms, columns=periods, values en [0,1].

        Requisitos del hierarchy (tu HierarchyIndex):
          - hierarchy.levels
          - hierarchy.ancestors_map(term, level=...) -> dict[level->ancestor_term]
          - hierarchy.descendants(term, level=..., to_level=...) -> set[leaf_terms]
        """
        blocks = list(self.iter_blocks(kind))
        if not blocks:
            raise ValueError(f"No sheets for kind='{kind}'")

        periods = self.periods(kind)

        depth = len(getattr(hierarchy, "levels", ()))
        if normalization_mode == "auto":
            normalization_mode = "max_row" if depth <= 2 else "coverage"

        weight_col = self.count_col if value_field == "count" else self.percent_col

        # long rows para la matriz base (suma de pesos mapeados leaf->target)
        long_rows: List[Tuple[str, str, float]] = []

        # composición para N1/N3/N4: por periodo y por target guarda (leaf, w)
        composition: Dict[str, Dict[str, List[Tuple[str, float]]]] = {}

        for blk in blocks:
            t = blk.period
            df = blk.df

            for _, row in df.iterrows():
                leaf = str(row[self.topic_col]).strip()
                w = float(row[weight_col])

                # Map leaf -> target (vía ancestors_map)
                if leaf_level_in_data == target_level:
                    g = leaf
                else:
                    try:
                        anc = hierarchy.ancestors_map(leaf, level=leaf_level_in_data)
                        g = anc.get(target_level)
                    except Exception:
                        g = None

                if not g:
                    continue

                long_rows.append((g, t, w))
                composition.setdefault(t, {}).setdefault(g, []).append((leaf, w))

        if not long_rows:
            raise ValueError(
                "No mappable rows were produced (check leaf_level_in_data/target_level and hierarchy)."
            )

        mat = (
            pd.DataFrame(long_rows, columns=["term", "period", "value"])
            .groupby(["term", "period"], as_index=False)["value"]
            .sum()
            .pivot(index="term", columns="period", values="value")
            .fillna(0.0)
        ).reindex(columns=periods, fill_value=0.0)
        
        # CRITICAL: Ensure ALL terms from target_level are in the matrix, even if no data
        # Get all possible target terms from hierarchy IN TAXONOMY ORDER
        try:
            # Use sort="none" to preserve taxonomy order, not alphabetical
            all_target_terms = hierarchy.terms_in_level(target_level, sort="none")
        except Exception:
            # If hierarchy doesn't support this method, use only observed terms
            all_target_terms = list(mat.index)
        
        # Reindex to include all target terms (missing ones get filled with 0.0)
        # This preserves the taxonomy order
        mat = mat.reindex(index=all_target_terms, fill_value=0.0)

        # Normalización
        if normalization_mode == "max_row":
            out = self._norm_max_row(mat)

        elif normalization_mode == "max_observed_row":
            if depth <= 2 or target_level == leaf_level_in_data:
                raise ValueError("max_observed_row requiere jerarquía >=3 y target_level != leaf_level_in_data")
            out = self._norm_max_observed_row(
                composition=composition,
                periods=periods,
                target_terms=list(mat.index),
            )

        elif normalization_mode == "period_max":
            out = self._norm_period_max(mat)

        elif normalization_mode == "impacted_max_row":
            if depth <= 2 or target_level == leaf_level_in_data:
                raise ValueError("impacted_max_row requiere jerarquía >=3 y target_level != leaf_level_in_data")
            out = self._norm_impacted_max_row(
                composition=composition,
                periods=periods,
                target_terms=list(mat.index),
            )

        elif normalization_mode == "coverage":
            if depth <= 2 or target_level == leaf_level_in_data:
                raise ValueError("coverage requiere jerarquía >=3 y target_level != leaf_level_in_data")
            out = self._norm_coverage(
                composition=composition,
                hierarchy=hierarchy,
                leaf_level=leaf_level_in_data,
                target_level=target_level,
                periods=periods,
                target_terms=list(mat.index),
            )

        elif normalization_mode == "hill":
            if depth <= 2 or target_level == leaf_level_in_data:
                raise ValueError("hill requiere jerarquía >=3 y target_level != leaf_level_in_data")
            out = self._norm_hill(
                composition=composition,
                hierarchy=hierarchy,
                leaf_level=leaf_level_in_data,
                target_level=target_level,
                periods=periods,
                target_terms=list(mat.index),
                q=float(hill_q),
                base=str(hill_base),  # <- usa hill_base como espera main.py
            )

        else:
            raise ValueError(f"Unknown normalization_mode='{normalization_mode}'")

        out = out.reindex(index=mat.index, columns=periods, fill_value=0.0)

        if drop_all_zero_rows:
            out = out.loc[~(out.sum(axis=1) == 0.0)]

        return out.clip(0.0, 1.0)

    # ------------------------------------------------------------
    # N2b: máximo número de micros observados (para ver tendencia evolutiva)
    # ------------------------------------------------------------

    def _norm_max_observed_row(
        self,
        *,
        composition: Dict[str, Dict[str, List[Tuple[str, float]]]],
        periods: List[str],
        target_terms: List[str],
    ) -> pd.DataFrame:
        """
        Define K_{g,t} como número de leafs con w>0 en el periodo t (observadas bajo g).
        Luego normaliza por el máximo histórico por término:
            N2b_{g,t} = K_{g,t} / max_t K_{g,t}
        
        Esta normalización muestra la tendencia de evolución en términos de 
        cuántos micro tópicos están activos, sin importar sus valores absolutos.
        """
        k_mat = pd.DataFrame(0.0, index=target_terms, columns=periods)

        for t in periods:
            comp_t = composition.get(t, {})
            for g in target_terms:
                items = comp_t.get(g, [])
                if not items:
                    continue
                leaves = {leaf for leaf, w in items if float(w) > 0.0}
                k_mat.at[g, t] = float(len(leaves))

        denom = k_mat.max(axis=1).replace(0, np.nan)
        return k_mat.div(denom, axis=0).fillna(0.0)

    # ------------------------------------------------------------
    # N2: dentro de cada término g, divide por su máximo en el período
    # ------------------------------------------------------------

    @staticmethod
    def _norm_max_row(mat: pd.DataFrame) -> pd.DataFrame:
        denom = mat.max(axis=1).replace(0, np.nan)
        return mat.div(denom, axis=0).fillna(0.0)

    # ------------------------------------------------------------
    # N2 alternativa: dentro de cada año/período, divide por el máximo del año
    # ------------------------------------------------------------

    @staticmethod
    def _norm_period_max(mat: pd.DataFrame) -> pd.DataFrame:
        denom = mat.max(axis=0).replace(0, np.nan)
        return mat.div(denom, axis=1).fillna(0.0)

    # ------------------------------------------------------------
    # N4: (#impactados en año)/(max #impactados del período) por término g
    # ------------------------------------------------------------

    def _norm_impacted_max_row(
        self,
        *,
        composition: Dict[str, Dict[str, List[Tuple[str, float]]]],
        periods: List[str],
        target_terms: List[str],
    ) -> pd.DataFrame:
        """
        Define K_{g,t} como número de leafs con w>0 en el periodo t (observadas bajo g).
        Luego normaliza por el máximo histórico por término:
            N4_{g,t} = K_{g,t} / max_t K_{g,t}
        """
        k_mat = pd.DataFrame(0.0, index=target_terms, columns=periods)

        for t in periods:
            comp_t = composition.get(t, {})
            for g in target_terms:
                items = comp_t.get(g, [])
                if not items:
                    continue
                leaves = {leaf for leaf, w in items if float(w) > 0.0}
                k_mat.at[g, t] = float(len(leaves))

        denom = k_mat.max(axis=1).replace(0, np.nan)
        return k_mat.div(denom, axis=0).fillna(0.0)

    # ------------------------------------------------------------
    # N1: coverage = impactados/posibles (requiere jerarquía >=3)
    # ------------------------------------------------------------

    def _norm_coverage(
        self,
        *,
        composition: Dict[str, Dict[str, List[Tuple[str, float]]]],
        hierarchy,
        leaf_level: str,
        target_level: str,
        periods: List[str],
        target_terms: List[str],
    ) -> pd.DataFrame:
        # S_g = #possible leafs under g
        Sg: Dict[str, int] = {}
        for g in target_terms:
            try:
                leaves = hierarchy.descendants(g, level=target_level, to_level=leaf_level)
                Sg[g] = max(len(leaves), 1)
            except Exception:
                Sg[g] = 1

        out = pd.DataFrame(0.0, index=target_terms, columns=periods)
        for t in periods:
            comp_t = composition.get(t, {})
            for g in target_terms:
                items = comp_t.get(g, [])
                if not items:
                    continue
                leaves = {leaf for leaf, w in items if float(w) > 0.0}
                K = float(len(leaves))
                out.at[g, t] = min(K / float(Sg[g]), 1.0)
        return out

    # ------------------------------------------------------------
    # N3: Hill_q normalizado (requiere jerarquía >=3)
    # ------------------------------------------------------------

    @staticmethod
    def _hill_number(p: np.ndarray, q: float) -> float:
        p = p[p > 0]
        if p.size == 0:
            return 0.0
        if q == 1:
            return float(np.exp(-np.sum(p * np.log(p))))
        if q == 0:
            return float(p.size)
        return float((np.sum(p**q)) ** (1.0 / (1.0 - q)))

    def _norm_hill(
        self,
        *,
        composition: Dict[str, Dict[str, List[Tuple[str, float]]]],
        hierarchy,
        leaf_level: str,
        target_level: str,
        periods: List[str],
        target_terms: List[str],
        q: float,
        base: str = "possible",
    ) -> pd.DataFrame:
        base = base.lower().strip()
        if base not in ("possible", "observed"):
            raise ValueError("hill_base debe ser 'possible' o 'observed'")

        # S_g = posibles leafs bajo g
        Sg: Dict[str, int] = {}
        for g in target_terms:
            try:
                leaves = hierarchy.descendants(g, level=target_level, to_level=leaf_level)
                Sg[g] = max(len(leaves), 1)
            except Exception:
                Sg[g] = 1

        out = pd.DataFrame(0.0, index=target_terms, columns=periods)
        for t in periods:
            comp_t = composition.get(t, {})
            for g in target_terms:
                items = comp_t.get(g, [])
                if not items:
                    continue

                agg: Dict[str, float] = {}
                for leaf, w in items:
                    w = float(w)
                    if w <= 0.0:
                        continue
                    agg[leaf] = agg.get(leaf, 0.0) + w

                if not agg:
                    continue

                wv = np.array(list(agg.values()), dtype=float)
                p = wv / wv.sum()
                Dq = self._hill_number(p, q)

                if base == "possible":
                    denom = float(Sg.get(g, 1))
                else:
                    denom = float(len(agg))  # observadas

                out.at[g, t] = 0.0 if denom <= 0 else min(Dq / denom, 1.0)

        return out