from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union, Set

import pandas as pd


@dataclass(frozen=True)
class TaxonPath:
    levels: Tuple[str, ...]
    path: Dict[str, str]

    def as_tuple(self) -> Tuple[Optional[str], ...]:
        return tuple(self.path.get(lvl) for lvl in self.levels)

    def __getitem__(self, level: str) -> Optional[str]:
        return self.path.get(level)


class HierarchyIndex:
    """
    Hierarchical index from a CSV with columns ordered left->right = top->bottom levels.

    If `levels` is not provided, it auto-detects level columns from the CSV.
    """

    def __init__(
        self,
        levels: Sequence[str],
        *,
        case_sensitive: bool = True,
        allow_duplicates_across_levels: bool = False,
    ) -> None:
        if len(levels) < 2:
            raise ValueError("Hierarchy must have at least 2 levels.")
        self.levels: Tuple[str, ...] = tuple(levels)
        self.case_sensitive = case_sensitive
        self.allow_duplicates_across_levels = allow_duplicates_across_levels

        self._term_to_levels: Dict[str, List[str]] = {}
        self._children: Dict[Tuple[str, str], set] = {}
        self._parents: Dict[Tuple[str, str], set] = {}
        self._paths: Dict[Tuple[str, str], List[TaxonPath]] = {}

    @classmethod
    def from_csv(
        cls,
        csv_path: Union[str, Path],
        *,
        levels: Optional[Sequence[str]] = None,
        sep: str = ",",
        encoding: Optional[str] = None,
        case_sensitive: bool = True,
        allow_duplicates_across_levels: bool = False,
        drop_empty: bool = True,
        # --- NEW: autodetection controls ---
        autodetect: bool = True,
        exclude_columns: Optional[Sequence[str]] = None,
        min_distinct_ratio: float = 0.01,  # avoid constant columns
        max_distinct_ratio: float = 0.95,  # avoid "almost unique id" columns
        min_non_null_ratio: float = 0.10,  # avoid very sparse columns
    ) -> "HierarchyIndex":
        """
        Load hierarchy from CSV with one column per level.

        - If levels is given: uses it.
        - Else, if autodetect=True: selects level columns automatically, left->right.
        """
        csv_path = Path(csv_path)
        df = pd.read_csv(csv_path, sep=sep, encoding=encoding)

        if levels is None:
            if not autodetect:
                raise ValueError("levels=None but autodetect=False. Provide levels=[...] or enable autodetect.")

            levels = cls._autodetect_levels(
                df,
                exclude_columns=exclude_columns,
                min_distinct_ratio=min_distinct_ratio,
                max_distinct_ratio=max_distinct_ratio,
                min_non_null_ratio=min_non_null_ratio,
            )

        levels = list(levels)
        missing = [c for c in levels if c not in df.columns]
        if missing:
            raise ValueError(f"CSV is missing expected columns: {missing}")

        df = df[levels].copy()

        # Normalize
        for c in levels:
            df[c] = df[c].astype("string").str.strip()

        if drop_empty:
            df = df.dropna(how="all")

        idx = cls(
            levels=levels,
            case_sensitive=case_sensitive,
            allow_duplicates_across_levels=allow_duplicates_across_levels,
        )
        idx._build_index(df)
        return idx

    @staticmethod
    def _autodetect_levels(
        df: "pd.DataFrame",
        *,
        exclude_columns: Optional[Sequence[str]],
        min_distinct_ratio: float,
        max_distinct_ratio: float,
        min_non_null_ratio: float,
    ) -> List[str]:
        """
        Heuristics to pick hierarchy columns from a CSV, preserving left->right order.

        Strategy:
        - Start from all columns (in original order)
        - Drop "obvious non-level" columns by name patterns (id, count, year, etc.)
        - Keep columns that are sufficiently populated and not constant
        - Exclude columns that are "almost unique" (often IDs)
        - Require at least 2 columns remain
        """
        n = len(df)
        if n == 0:
            raise ValueError("CSV has no rows; cannot autodetect levels.")

        exclude_set = {c.lower() for c in (exclude_columns or [])}

        def is_excluded_by_name(col: str) -> bool:
            c = col.lower().strip()
            if c in exclude_set:
                return True

            # common non-hierarchy patterns
            bad_tokens = (
                "id", "ids", "uuid", "pk", "key",
                "count", "counts", "freq", "frequency",
                "n_", "num", "number",
                "year", "years", "date", "datetime",
                "score", "weight", "rank",
                "issn", "isbn", "doi",
                "url", "uri",
            )
            # if column name contains these tokens, likely not a hierarchy label
            return any(tok in c for tok in bad_tokens)

        candidates: List[str] = []
        for col in df.columns:
            if is_excluded_by_name(col):
                continue

            s = df[col].astype("string").str.strip()
            non_null = s.notna() & (s != "") & (s.str.lower() != "nan")
            nn = int(non_null.sum())
            non_null_ratio = nn / max(n, 1)

            if non_null_ratio < min_non_null_ratio:
                continue

            distinct = int(s[non_null].nunique(dropna=True))
            distinct_ratio = distinct / max(nn, 1)

            # too constant?
            if distinct_ratio < min_distinct_ratio:
                continue

            # too unique (often IDs)
            if distinct_ratio > max_distinct_ratio:
                continue

            candidates.append(col)

        # Fallback: if heuristics filtered too much, just take all object-like columns in order
        if len(candidates) < 2:
            obj_cols = []
            for col in df.columns:
                s = df[col].astype("string").str.strip()
                non_null = s.notna() & (s != "") & (s.str.lower() != "nan")
                if int(non_null.sum()) > 0:
                    obj_cols.append(col)
            candidates = obj_cols

        if len(candidates) < 2:
            raise ValueError(
                "Autodetection could not find at least 2 hierarchy columns. "
                f"Columns available: {list(df.columns)}"
            )

        return candidates

    # ---------------- internal helpers ----------------
    def _norm(self, s: str) -> str:
        return s if self.case_sensitive else s.lower()

    def _build_index(self, df: "pd.DataFrame") -> None:
        levels = list(self.levels)

        def valid(v: object) -> bool:
            if v is None or pd.isna(v):
                return False
            v = str(v).strip()
            return v != "" and v.lower() != "nan"

        for _, row in df.iterrows():
            path_vals: Dict[str, str] = {}
            for lvl in levels:
                v = row[lvl]
                if valid(v):
                    path_vals[lvl] = str(v).strip()
                else:
                    break

            if len(path_vals) < 2:
                continue

            full_path = TaxonPath(levels=tuple(levels), path=dict(path_vals))

            for lvl, term in path_vals.items():
                key = (lvl, term)
                self._paths.setdefault(key, []).append(full_path)
                tnorm = self._norm(term)
                self._term_to_levels.setdefault(tnorm, []).append(lvl)

            for i in range(len(path_vals) - 1):
                parent_lvl = levels[i]
                child_lvl = levels[i + 1]
                if parent_lvl not in path_vals or child_lvl not in path_vals:
                    break
                parent_term = path_vals[parent_lvl]
                child_term = path_vals[child_lvl]

                self._children.setdefault((parent_lvl, parent_term), set()).add(child_term)
                self._parents.setdefault((child_lvl, child_term), set()).add(parent_term)

        if not self.allow_duplicates_across_levels:
            amb = {t: lvls for t, lvls in self._term_to_levels.items() if len(set(lvls)) > 1}
            if amb:
                sample = list(amb.items())[:10]
                raise ValueError(
                    "Ambiguous term(s) appear in multiple levels. "
                    "Set allow_duplicates_across_levels=True to permit.\n"
                    f"Sample: {sample}"
                )

    # ---------------- Navigation API ----------------
    def _assert_level(self, level: str) -> None:
        if level not in self.levels:
            raise ValueError(f"Unknown level '{level}'. Known: {self.levels}")

    def _resolve_level(self, term: str, *, level: Optional[str] = None) -> Tuple[str, str]:
        term = str(term).strip()
        if not term:
            raise ValueError("term cannot be empty")

        if level is not None:
            self._assert_level(level)
            return level, term

        tnorm = self._norm(term)
        lvls = self._term_to_levels.get(tnorm, [])
        if not lvls:
            raise KeyError(f"Term not found: {term}")
        if len(set(lvls)) == 1:
            return lvls[0], term

        raise ValueError(
            f"Term '{term}' exists in multiple levels {sorted(set(lvls))}. "
            f"Pass level=... to disambiguate."
        )

    def children(self, term: str, *, level: Optional[str] = None) -> List[str]:
        lvl, t = self._resolve_level(term, level=level)
        return sorted(self._children.get((lvl, t), set()))

    def parents(self, term: str, *, level: Optional[str] = None) -> List[str]:
        lvl, t = self._resolve_level(term, level=level)
        return sorted(self._parents.get((lvl, t), set()))

    def lineage(self, term: str, *, level: Optional[str] = None) -> TaxonPath:
        lvl, t = self._resolve_level(term, level=level)
        paths = self._paths.get((lvl, t), [])
        if not paths:
            raise KeyError(f"No lineage stored for term {term} at level {lvl}")
        return paths[0]

    def ancestors_map(self, term: str, *, level: Optional[str] = None) -> Dict[str, str]:
        lvl, t = self._resolve_level(term, level=level)
        path = self.lineage(term, level=lvl)
        i = self.levels.index(lvl)
        out: Dict[str, str] = {}
        for higher_lvl in self.levels[:i]:
            if higher_lvl in path.path:
                out[higher_lvl] = path.path[higher_lvl]
        return out

    def descendants(self, term: str, *, level: str, to_level: str) -> List[str]:
        """
        Return all descendants of (level, term) down to to_level (inclusive),
        following the hierarchy levels order.
        """
        self._assert_level(level)
        self._assert_level(to_level)

        start_i = self.levels.index(level)
        end_i = self.levels.index(to_level)
        if end_i < start_i:
            raise ValueError("to_level must be deeper (to the right) than level")

        # BFS over adjacent children level-by-level
        current: Set[Tuple[str, str]] = {(level, term)}
        for i in range(start_i, end_i):
            lvl = self.levels[i]
            next_lvl = self.levels[i + 1]
            nxt: Set[Tuple[str, str]] = set()
            for (_lvl, t) in current:
                for ch in self._children.get((lvl, t), set()):
                    nxt.add((next_lvl, ch))
            current = nxt
            if not current:
                break

        return sorted({t for (_lvl, t) in current})


    # ---------------- Convenience API (compatibility helpers) ----------------
    @classmethod
    def from_csv_auto(
        cls,
        csv_path: Union[str, Path],
        *,
        sep: str = ",",
        encoding: Optional[str] = None,
        case_sensitive: bool = True,
        allow_duplicates_across_levels: bool = False,
        drop_empty: bool = True,
        exclude_columns: Optional[Sequence[str]] = None,
        min_distinct_ratio: float = 0.01,
        max_distinct_ratio: float = 0.95,
        min_non_null_ratio: float = 0.1,
    ) -> "HierarchyIndex":
        """Alias de conveniencia: equivalente a from_csv(..., autodetect=True)."""
        return cls.from_csv(
            csv_path,
            levels=None,
            sep=sep,
            encoding=encoding,
            case_sensitive=case_sensitive,
            allow_duplicates_across_levels=allow_duplicates_across_levels,
            drop_empty=drop_empty,
            autodetect=True,
            exclude_columns=exclude_columns,
            min_distinct_ratio=min_distinct_ratio,
            max_distinct_ratio=max_distinct_ratio,
            min_non_null_ratio=min_non_null_ratio,
        )

    def has_term_at_level(self, term: str, level: str) -> bool:
        """True si `term` existe exactamente en el `level` indicado."""
        self._assert_level(level)
        term = str(term).strip()
        if not term:
            return False

        if (level, term) in self._paths:
            return True

        # Robustez básica si case_sensitive=False: buscar por normalización
        if not self.case_sensitive:
            tnorm = self._norm(term)
            for (lvl, t), _paths in self._paths.items():
                if lvl == level and self._norm(t) == tnorm:
                    return True
        return False

    def terms_in_level(self, level: str, *, sort: str = "alpha") -> List[str]:
        """Lista términos únicos que aparecen en un nivel."""
        self._assert_level(level)
        terms = [t for (lvl, t) in self._paths.keys() if lvl == level]
        terms = list(dict.fromkeys(terms))  # unique, stable
        if sort == "none":
            return terms
        return sorted(set(terms))

    def list_children(self, parent: Optional[str], *, level: str) -> List[str]:
        """Compat: si parent=None devuelve términos del nivel; si no, devuelve children(parent)."""
        self._assert_level(level)
        if parent is None:
            return self.terms_in_level(level)
        return self.children(parent, level=level)
