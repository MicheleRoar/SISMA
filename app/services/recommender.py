# app/services/recommender.py
from __future__ import annotations

import ast
import re
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

from functools import lru_cache

import numpy as np
import pandas as pd

from .data_store import DataStore
from .region_genres import get_region_payload

# ----------------------------
# Helpers: robust parsing
# ----------------------------
def _parse_listish(x) -> List[str]:
    """
    Accepts:
      - real Python lists
      - stringified lists like "['Rihanna', 'JAY-Z']"
    Returns list of cleaned strings, or [].
    """
    if x is None:
        return []
    if isinstance(x, list):
        return [str(v).strip() for v in x if str(v).strip()]
    if isinstance(x, float) and pd.isna(x):
        return []
    s = str(x).strip()
    if not s:
        return []
    if s.startswith("[") and s.endswith("]"):
        try:
            out = ast.literal_eval(s)
            if isinstance(out, list):
                return [str(v).strip() for v in out if str(v).strip()]
        except Exception:
            return []
    return []


def normalize_artists_field(x) -> str:
    """
    Normalizes artists into a semicolon-separated string for display:
      ["Rihanna","JAY-Z"] -> "Rihanna; JAY-Z"
    If it's not list-ish, returns the raw string trimmed.
    """
    lst = _parse_listish(x)
    if lst:
        return "; ".join(lst)
    s = "" if x is None else str(x)
    return s.strip()


def artists_list_from_field(x) -> List[str]:
    """
    Canonical token list for matching:
      - prefers list-ish artists
      - otherwise splits on common separators
    Output: lowercase trimmed tokens (dedup, order preserved).
    """
    lst = _parse_listish(x)
    if lst:
        toks = [str(a).strip().lower() for a in lst if str(a).strip()]
        seen, out = set(), []
        for t in toks:
            if t and t not in seen:
                seen.add(t)
                out.append(t)
        return out

    s = "" if x is None else str(x)
    s = s.strip()
    if not s:
        return []

    # split on typical separators if we don't have a list:
    parts = re.split(
        r"\s*;\s*|\s*,\s*|\s*/\s*|\s*&\s*|\s+feat\.?\s+|\s+featuring\s+",
        s,
        flags=re.IGNORECASE,
    )
    toks = [p.strip().lower() for p in parts if p and p.strip()]

    seen, out = set(), []
    for t in toks:
        if t and t not in seen:
            seen.add(t)
            out.append(t)
    return out


def primary_artist_from_field(x) -> str:
    """
    Primary artist (lowercase) used for max_per_artist constraint.
    - if list-ish: first element
    - else: first before ';'
    """
    lst = _parse_listish(x)
    if lst:
        return str(lst[0]).strip().lower()

    s = normalize_artists_field(x)
    if not s:
        return ""
    if ";" in s:
        return s.split(";", 1)[0].strip().lower()
    return s.strip().lower()


def two_genres_from_row(row) -> str:
    gs = row.get("genres_list", None)
    if isinstance(gs, list) and len(gs) > 0:
        return ", ".join([str(x) for x in gs[:2]])

    s = str(row.get("genres_str", "")).strip()
    if s:
        parts = [p.strip() for p in s.split("|") if p.strip()]
        return ", ".join(parts[:2])

    return str(row.get("track_genre", "")).strip()


# ----------------------------
# Config
# ----------------------------
@dataclass
class RecommenderConfig:
    k: int = 50
    max_per_artist: int = 2

    weights: Dict[str, float] = None
    key_cyclic: bool = True

    # expansion steps (raw units per feature)
    expand_steps: Dict[str, Tuple[float, ...]] = None

    # pool sizing
    pool_multiplier: int = 10
    min_pool: int = 500

    def __post_init__(self):
        if self.weights is None:
            self.weights = {
                "danceability": 1.4,
                "energy": 1.6,
                "valence": 1.4,
                "tempo": 1.2,
                "acousticness": 1.0,
                "instrumentalness": 1.0,
                "speechiness": 0.9,
                "loudness": 0.7,
                "liveness": 0.6,
                "mode": 0.25,
                "time_signature": 0.15,
                "key": 0.20,
            }

        if self.expand_steps is None:
            z01 = (0.0, 0.03, 0.06, 0.10, 0.15, 0.20, 0.28)
            self.expand_steps = {
                "danceability": z01,
                "energy": z01,
                "valence": z01,
                "acousticness": z01,
                "instrumentalness": z01,
                "speechiness": (0.0, 0.02, 0.04, 0.07, 0.10, 0.15),
                "liveness": z01,
                "tempo": (0.0, 4.0, 8.0, 12.0, 16.0, 20.0, 28.0, 36.0),
                "loudness": (0.0, 1.5, 3.0, 5.0, 7.0, 9.0),
            }


class PlaylistRecommender:
    """
    Weighted-distance recommender with:
    - Range constraints (hard -> soft via controlled fallback)
    - Genre-universe expansion FIRST (token/substring widen)  [optional]
    - Feature expansion NEXT (non-tempo first, tempo last)    [optional]
    - Optional universe builder + big style pool builder (for Planner)

    IMPORTANT: for Planner:
      - strict_semantics=True  (no genre widening / no semantic drift)
      - lock_tempo=True        (tempo is HARD, never expanded)
    """


    def _build_candidate_index(
        self,
        *,
        genre: str | None = None,
        genre_buckets: list[str] | None = None,
        ranges: dict | None = None,
        exclude_artists: list[str] | None = None,
        exclude_genres: list[str] | None = None,
        strict_semantics: bool = False,
        lock_tempo: bool = False,
    ) -> np.ndarray:
        """
        HARD pre-filter stage for Discovery.
        This defines the candidate universe BEFORE scoring.

        Rules:
        - If lock_tempo: NEVER exit tempo range
        - If strict_semantics: NEVER exit genre universe
        - Exclusions are always HARD
        """

        df = self.df
        idx = np.arange(len(df), dtype=np.int64)

        # -----------------------------
        # HARD tempo filter
        # -----------------------------
        if lock_tempo and ranges and "tempo" in ranges:
            tmin, tmax = ranges["tempo"]
            if tmin is not None:
                idx = idx[df.iloc[idx]["tempo"].values >= tmin]
            if tmax is not None:
                idx = idx[df.iloc[idx]["tempo"].values <= tmax]

        # -----------------------------
        # HARD genre universe
        # -----------------------------
        if strict_semantics:
            genres = []

            if genre:
                genres = [genre]
            elif genre_buckets:
                genres = list(genre_buckets)

            if genres:
                genre_idx = self.store.get_row_indices_by_genres(genres)
                idx = np.intersect1d(idx, np.asarray(genre_idx, dtype=np.int64))

        # -----------------------------
        # HARD exclusions (robust, token-safe)
        # -----------------------------
        idx = self._apply_exclusions(
            idx,
            exclude_artists=exclude_artists,
            exclude_genres=exclude_genres,
        )

        return idx


    CANDIDATE_MARGIN = 3

    def __init__(self, store: DataStore, config: Optional[RecommenderConfig] = None):
        self.store = store
        self.config = config or RecommenderConfig()
        self.feature_names = self.store.get_feature_names()
        self._feat_idx = {f: i for i, f in enumerate(self.feature_names)}

        self.w = self._build_weight_vector(self.config.weights).astype(np.float32)
        self.X = self.store.get_X(scaled=True)  # (N, D)
        self.df = self.store.get_df()

        # --- PATCH: precompute artist tokens for exact membership matching ---
        if "artists" in self.df.columns:
            raw = self.df["artists"]
            self._artists_tokens = raw.apply(artists_list_from_field)          # Series[list[str]]
            self._primary_artist = raw.apply(primary_artist_from_field)        # Series[str]
            # fast contains via delimiter trick (no regex)
            self._artists_tokens_str = self._artists_tokens.apply(lambda xs: "|" + "|".join(xs) + "|")
        else:
            self._artists_tokens = pd.Series([[]] * len(self.df))
            self._primary_artist = pd.Series([""] * len(self.df))
            self._artists_tokens_str = pd.Series(["||"] * len(self.df))

        # --- KEYWORDS blob (cached, lowercase) ---
        kw_cols = []
        for c in ["track_name", "artists", "album_name", "genres_str", "track_genre"]:
            if c in self.df.columns:
                kw_cols.append(c)

        if kw_cols:
            tmp = self.df[kw_cols].copy()
            for c in kw_cols:
                tmp[c] = tmp[c].astype(str).fillna("")
            self._kw_blob = tmp.agg(" ".join, axis=1).str.lower()
        else:
            self._kw_blob = pd.Series([""] * len(self.df))



    def _build_weight_vector(self, weights: Dict[str, float]) -> np.ndarray:
        w = np.ones(len(self.feature_names), dtype=np.float32)
        for f, val in (weights or {}).items():
            if f in self._feat_idx:
                w[self._feat_idx[f]] = float(val)
        return w


    # -----------------------------
    # NEW: pool -> include/exclude -> recommend
    # -----------------------------

    def recommend_from_pool(
        self,
        *,
        user_input: Dict[str, float],
        pool_idx: np.ndarray,
        k: int = 50,
        max_per_artist: int = 2,
        exclude_track_ids: Optional[set] = None,
        allow_explicit: bool = False,
        shuffle_within_top: bool = True,
        random_state: int = 42,
        weight_overrides: Optional[Dict[str, float]] = None,
        dontcare: Optional[Dict[str, bool]] = None,
        include_artists: Optional[List[str]] = None,
        include_genres: Optional[List[str]] = None,
        include_mode: str = "prefer",   # "must" | "must_any" | "prefer"
        prefer_strength: float = 0.18,  # (non usato nel two-pass, tenuto per compatibilità)
        exclude_artists: Optional[List[str]] = None,
        exclude_genres: Optional[List[str]] = None,
        include_keywords: Optional[List[str]] = None,
        exclude_keywords: Optional[List[str]] = None,
        ranges: Optional[Dict[str, Tuple[Optional[float], Optional[float]]]] = None,

    ) -> pd.DataFrame:
        """ranges: tracks inside them are picked first, whatever their distance.
        A pool can hold tracks outside when build_pool had to widen the limits."""
        exclude_track_ids = exclude_track_ids or set()
        include_artists = [str(x).strip() for x in (include_artists or []) if str(x).strip()]
        include_genres = [str(x).strip() for x in (include_genres or []) if str(x).strip()]
        exclude_artists = [str(x).strip() for x in (exclude_artists or []) if str(x).strip()]
        exclude_genres = [str(x).strip() for x in (exclude_genres or []) if str(x).strip()]
        include_keywords = [str(x).strip().lower() for x in (include_keywords or []) if str(x).strip()]
        exclude_keywords = [str(x).strip().lower() for x in (exclude_keywords or []) if str(x).strip()]

        ARTIST_PREF_BONUS = 0.28
        GENRE_PREF_BONUS = 0.12
        KW_BONUS = 0.06


        idx = np.asarray(pool_idx, dtype=np.int64)
        if idx.size == 0:
            return pd.DataFrame()

        # HARD: explicit + exclusions
        idx = self._filter_explicit_indices(idx, allow_explicit=allow_explicit)
        idx = self._apply_exclusions(idx, exclude_artists=exclude_artists, exclude_genres=exclude_genres)
        if idx.size == 0:
            return pd.DataFrame()

        # HARD: exclude keywords (substring)
        if exclude_keywords:
            blob = self._kw_blob.iloc[idx].to_numpy(dtype=str)
            bad = np.zeros(idx.size, dtype=bool)
            for kw in exclude_keywords:
                if kw:
                    bad |= np.char.find(blob, kw) >= 0
            idx = idx[~bad]
            if idx.size == 0:
                return pd.DataFrame()

        # helper: union indices for included artists/genres (global indices)
        def _union_artist_idx(names: List[str]) -> np.ndarray:
            if not names:
                return np.array([], dtype=np.int64)
            parts = [self._indices_by_artist_contains(a) for a in names]
            return np.unique(np.concatenate(parts).astype(np.int64)) if parts else np.array([], dtype=np.int64)

        def _union_genre_idx(names: List[str]) -> np.ndarray:
            if not names:
                return np.array([], dtype=np.int64)
            parts = [self._indices_by_genre_contains(g) for g in names]
            return np.unique(np.concatenate(parts).astype(np.int64)) if parts else np.array([], dtype=np.int64)

        inc_mode = (include_mode or "prefer").strip().lower()
        if inc_mode not in {"must", "must_any", "prefer"}:
            inc_mode = "prefer"

        inc_artist_idx = _union_artist_idx(include_artists)
        inc_genre_idx = _union_genre_idx(include_genres)



        # include_mode="must_any": HARD filter (OR) inside pool
        if inc_mode == "must_any":
            keep = np.array([], dtype=np.int64)

            if include_artists and inc_artist_idx.size:
                keep = inc_artist_idx if keep.size == 0 else np.union1d(keep, inc_artist_idx)

            if include_genres and inc_genre_idx.size:
                keep = inc_genre_idx if keep.size == 0 else np.union1d(keep, inc_genre_idx)

            # Se l'utente ha chiesto qualcosa ma non c'è match, torna vuoto (così Discovery può fare fallback)
            if (include_artists or include_genres) and keep.size == 0:
                return pd.DataFrame()

            if keep.size:
                idx = np.intersect1d(idx, keep)
                if idx.size == 0:
                    return pd.DataFrame()


        # include_mode="must": HARD filter inside pool
        if inc_mode == "must":
            if include_artists:
                idx = np.intersect1d(idx, inc_artist_idx)
                if idx.size == 0:
                    return pd.DataFrame()
            if include_genres:
                idx = np.intersect1d(idx, inc_genre_idx)
                if idx.size == 0:
                    return pd.DataFrame()

        # build user vector + request weights
        user_input = dict(user_input or {})
        u_scaled = self._user_vector_scaled(user_input)

        w_req = self.w.copy()
        if weight_overrides:
            for f, val in weight_overrides.items():
                if f in self._feat_idx:
                    w_req[self._feat_idx[f]] = float(val)
        if dontcare:
            for f, flag in dontcare.items():
                if flag and f in self._feat_idx:
                    w_req[self._feat_idx[f]] = 0.0

        # --- prefer (three-pass, hierarchical) ---
        artist_pref_mask = np.zeros(idx.size, dtype=bool)
        genre_pref_mask = np.zeros(idx.size, dtype=bool)

        if include_artists and inc_artist_idx.size:
            artist_pref_mask = np.isin(idx, inc_artist_idx)

        if include_genres and inc_genre_idx.size:
            genre_pref_mask = np.isin(idx, inc_genre_idx)

        if inc_mode == "prefer" and (include_artists or include_genres):
            # Priority:
            # 1) tracks matching included artists
            # 2) tracks matching included genres but NOT already in artist tier
            # 3) all the rest
            idx_artist_pref = idx[artist_pref_mask]
            idx_genre_pref = idx[~artist_pref_mask & genre_pref_mask]
            idx_rest = idx[~artist_pref_mask & ~genre_pref_mask]
        else:
            idx_artist_pref = np.array([], dtype=np.int64)
            idx_genre_pref = np.array([], dtype=np.int64)
            idx_rest = idx

        target_ranges = self._normalize_ranges(ranges or {})
        rows_inside = self._filter_by_ranges(idx, target_ranges) if target_ranges else idx

        def pick_from(
            local_idx: np.ndarray,
            need: int,
            already_picked: Optional[np.ndarray] = None,
            artist_bonus: float = 0.0,
            genre_bonus: float = 0.0,
        ) -> List[int]:
            if need <= 0 or local_idx.size == 0:
                return []
            if already_picked is not None and already_picked.size:
                local_idx = local_idx[~np.isin(local_idx, already_picked)]
                if local_idx.size == 0:
                    return []

            dloc = self._weighted_distance(self.X[local_idx], u_scaled, w_req)

            # SOFT: artist boost
            if artist_bonus > 0.0 and include_artists and inc_artist_idx.size:
                artist_hits = np.isin(local_idx, inc_artist_idx).astype(np.float32)
                dloc = dloc - (artist_hits * float(artist_bonus))

            # SOFT: genre boost
            if genre_bonus > 0.0 and include_genres and inc_genre_idx.size:
                genre_hits = np.isin(local_idx, inc_genre_idx).astype(np.float32)
                dloc = dloc - (genre_hits * float(genre_bonus))

            # SOFT: include keywords boost
            if include_keywords:
                blob = self._kw_blob.iloc[local_idx].to_numpy(dtype=str)
                hits = np.zeros(local_idx.size, dtype=np.float32)
                for kw in include_keywords:
                    if not kw:
                        continue
                    hits += (np.char.find(blob, kw) >= 0).astype(np.float32)

                dloc = dloc - (hits * KW_BONUS)


            if shuffle_within_top:
                rng = np.random.default_rng(random_state)
                dloc = dloc + rng.normal(loc=0.0, scale=1e-4, size=dloc.shape).astype(np.float32)

            def sample(pos: np.ndarray) -> np.ndarray:
                """Random draw among the closest tracks: the closer, the likelier."""
                if pos.size == 0:
                    return pos
                pool_size = min(len(pos), max(int(need) * self.config.pool_multiplier, self.config.min_pool))
                top = pos[self._topk_indices(dloc[pos], pool_size)]
                weights = np.exp(-dloc[top])
                weights = weights / weights.sum()
                rng = np.random.default_rng(random_state)
                return top[rng.choice(len(top), size=min(len(top), need * 3), replace=False, p=weights)]

            inside = np.isin(local_idx, rows_inside)
            order = np.concatenate([sample(np.flatnonzero(inside)), sample(np.flatnonzero(~inside))])

            return self._apply_constraints(
                local_idx[order],
                k=int(need),
                max_per_artist=int(max_per_artist),
                exclude_track_ids=set(exclude_track_ids),
                artist_caps=None,
            )

        selected: List[int] = []

        # Pass 1: included artists first
        picked1 = pick_from(
            idx_artist_pref,
            int(k),
            artist_bonus=ARTIST_PREF_BONUS,
            genre_bonus=GENRE_PREF_BONUS,   # nice extra if a track matches both
        )
        selected.extend(picked1)

        # Pass 2: included genres next
        remaining = int(k) - len(selected)
        if remaining > 0:
            picked2 = pick_from(
                idx_genre_pref,
                remaining,
                already_picked=np.asarray(selected, dtype=np.int64),
                artist_bonus=0.0,
                genre_bonus=GENRE_PREF_BONUS,
            )
            selected.extend(picked2)

        # Pass 3: everything else
        remaining = int(k) - len(selected)
        if remaining > 0:
            picked3 = pick_from(
                idx_rest,
                remaining,
                already_picked=np.asarray(selected, dtype=np.int64),
                artist_bonus=0.0,
                genre_bonus=0.0,
            )
            selected.extend(picked3)

        if not selected:
            return pd.DataFrame()

        cols = [
            c for c in [
                "track_id",
                "track_name",
                "artists",
                "album_name",
                "track_genre",
                "popularity",
                "genres_list",
                "genres_str",
                "tempo",
                "danceability",
                "energy",
                "valence",
                "acousticness",
                "instrumentalness",
                "speechiness",
                "liveness",
            ]
            if c in self.df.columns
        ]
        
        out = self.df.iloc[np.asarray(selected, dtype=np.int64)][cols].copy()

        if "artists" in out.columns:
            out["artists"] = out["artists"].apply(normalize_artists_field)
        out["track_genre"] = out.apply(two_genres_from_row, axis=1)

        if "tempo" in self.df.columns:
            sel = np.asarray(selected, dtype=np.int64)
            out["bpm"] = (
                pd.to_numeric(self.df.iloc[sel]["tempo"], errors="coerce")
                .round()
                .astype("Int64")
                .to_numpy()
            )

        # ---- MATCH (distance-based, 0..100) ----
        sel = np.asarray(selected, dtype=np.int64)

        d_all = self._weighted_distance(self.X[idx], u_scaled, w_req)

        # mappa global_index -> posizione in idx
        idx_pos = {int(g): i for i, g in enumerate(idx.tolist())}
        sel_pos = np.array([idx_pos[int(g)] for g in sel if int(g) in idx_pos], dtype=np.int64)

        d_sel = d_all[sel_pos]

        p10, p90 = np.percentile(d_all, [10, 90])
        den = (p90 - p10) if (p90 - p10) > 1e-9 else 1.0
        match = 100.0 * (1.0 - np.clip((d_sel - p10) / den, 0.0, 1.0))
        out["match"] = np.round(match, 2).astype(float)

        return out.reset_index(drop=True)


    # -----------------------------
    # Range engine + Controlled fallback (core)
    # -----------------------------
    @staticmethod
    def _clamp01(x: float) -> float:
        return float(max(0.0, min(1.0, x)))

    def _normalize_ranges(
        self,
        ranges: Dict[str, Tuple[Optional[float], Optional[float]]],
    ) -> Dict[str, Tuple[Optional[float], Optional[float]]]:
        out: Dict[str, Tuple[Optional[float], Optional[float]]] = {}
        for f, (mn, mx) in (ranges or {}).items():
            # Accept also non-audio hard filters like "year" (present in df but not in feature vector)
            if (f not in self._feat_idx) and (f not in self.df.columns):
                continue


            a = None if mn is None else float(mn)
            b = None if mx is None else float(mx)

            if (a is not None) and (b is not None) and (a > b):
                a, b = b, a

            if f in {"danceability", "energy", "valence", "acousticness", "instrumentalness", "speechiness", "liveness"}:
                if a is not None:
                    a = self._clamp01(a)
                if b is not None:
                    b = self._clamp01(b)

            out[f] = (a, b)

        out = {f: (a, b) for f, (a, b) in out.items() if (a is not None) or (b is not None)}
        return out

    def _expanded_range(
        self,
        f: str,
        target: Tuple[Optional[float], Optional[float]],
        step: float,
    ) -> Tuple[Optional[float], Optional[float]]:
        mn, mx = target
        if mn is None and mx is None:
            return (None, None)

        if mn is None:
            return (None, mx + step if mx is not None else None)
        if mx is None:
            return (mn - step if mn is not None else None, None)

        a = mn - step
        b = mx + step

        if f in {"danceability", "energy", "valence", "acousticness", "instrumentalness", "speechiness", "liveness"}:
            a = self._clamp01(a)
            b = self._clamp01(b)

        return (a, b)

    def _filter_by_ranges(
        self,
        idx: np.ndarray,
        ranges: Dict[str, Tuple[Optional[float], Optional[float]]],
    ) -> np.ndarray:
        idx = np.asarray(idx, dtype=np.int64)
        if idx.size == 0 or not ranges:
            return idx

        mask = np.ones(idx.size, dtype=bool)
        for f, (mn, mx) in ranges.items():
            if f not in self.df.columns:
                continue

            vals = pd.to_numeric(self.df.iloc[idx][f], errors="coerce").to_numpy(dtype=float)

            if mn is not None:
                mask &= (vals >= float(mn))
            if mx is not None:
                mask &= (vals <= float(mx))

            if not mask.any():
                return idx[:0]

        return idx[mask]

    def drop_artists_outside(self, idx: np.ndarray, artists: Optional[List[str]], ranges: Optional[dict]) -> np.ndarray:
        """idx without the tracks of the chosen artists that are outside the limits:
        an artist is a preference, the limits are what the slot must sound like."""
        idx = np.asarray(idx, dtype=np.int64)
        limits = self._normalize_ranges(ranges or {})
        if not artists or not limits or not idx.size:
            return idx
        theirs = np.isin(idx, np.concatenate([self._indices_by_artist_contains(a) for a in artists]))
        return idx[~theirs | np.isin(idx, self._filter_by_ranges(idx, limits))]

    def _make_finite_bounds(self, f: str, mn: Optional[float], mx: Optional[float]) -> Tuple[float, float]:
        col = f if f in self.df.columns else None
        if col is None:
            return (-np.inf, np.inf)

        vals = pd.to_numeric(self.df[col], errors="coerce").dropna()
        if vals.empty:
            return (-np.inf, np.inf)

        lo = float(vals.min()) if mn is None else float(mn)
        hi = float(vals.max()) if mx is None else float(mx)

        if lo > hi:
            lo, hi = hi, lo
        return (lo, hi)

    def _range_score_playlist_100(
        self,
        selected_indices: List[int],
        target_ranges: Dict[str, Tuple[Optional[float], Optional[float]]],
        expanded_ranges_finite: Dict[str, Tuple[float, float]],
    ) -> np.ndarray:
        sel = np.asarray(selected_indices, dtype=np.int64)
        if sel.size == 0 or not target_ranges:
            return np.zeros(sel.size, dtype=np.float32)

        feats = [f for f in target_ranges.keys() if f in self._feat_idx and f in self.df.columns]
        if not feats:
            return np.zeros(sel.size, dtype=np.float32)

        wsum = 0.0
        score = np.zeros(sel.size, dtype=np.float32)

        for f in feats:
            w = float(self.config.weights.get(f, 1.0))
            if w <= 0:
                continue

            mn_t, mx_t = target_ranges[f]
            lo_e, hi_e = expanded_ranges_finite.get(f, (-np.inf, np.inf))

            x = pd.to_numeric(self.df.iloc[sel][f], errors="coerce").fillna(np.nan).to_numpy(dtype=float)

            s_f = np.zeros(sel.size, dtype=np.float32)

            inside = np.ones(sel.size, dtype=bool)
            if mn_t is not None:
                inside &= (x >= float(mn_t))
            if mx_t is not None:
                inside &= (x <= float(mx_t))
            s_f[inside] = 1.0

            outside = ~inside & ~np.isnan(x)
            if outside.any():
                dist = np.zeros(sel.size, dtype=float)
                if mn_t is not None:
                    dist = np.where(x < float(mn_t), float(mn_t) - x, dist)
                if mx_t is not None:
                    dist = np.where(x > float(mx_t), x - float(mx_t), dist)

                room = np.zeros(sel.size, dtype=float)
                if mn_t is not None:
                    room = np.where(x < float(mn_t), float(mn_t) - float(lo_e), room)
                if mx_t is not None:
                    room = np.where(x > float(mx_t), float(hi_e) - float(mx_t), room)

                room = np.maximum(room, 1e-9)
                ratio = np.clip(dist / room, 0.0, 1.0)
                s_f = np.where(outside, (1.0 - ratio).astype(np.float32), s_f)

            score += (w * s_f)
            wsum += w

        if wsum <= 1e-9:
            return np.zeros(sel.size, dtype=np.float32)

        return (100.0 * (score / float(wsum))).astype(np.float32)

 

    def _filter_with_controlled_feature_expansion(
        self,
        *,
        idx: np.ndarray,
        target_ranges: Dict[str, Tuple[Optional[float], Optional[float]]],
        k: int,
        lock_tempo: bool = False,
        popularity_tier: str = "",
        popularity_genres: Optional[List[str]] = None,
    ) -> Tuple[np.ndarray, Dict[str, Tuple[float, float]]]:
        """
        Expand non-tempo first; tempo last (unless lock_tempo=True).
        If lock_tempo=True and tempo is too tight => you may still end up with <k results (by design).
        """
        idx = np.asarray(idx, dtype=np.int64)
        if idx.size == 0:
            exp_for_score = {f: self._make_finite_bounds(f, a, b) for f, (a, b) in target_ranges.items()}
            return idx, exp_for_score

        non_tempo = [f for f in target_ranges.keys() if f != "tempo"]
        tempo_in = "tempo" in target_ranges

        def step_for(f: str, i: int) -> float:
            steps = self.config.expand_steps.get(f, (0.0,))
            if i < len(steps):
                return float(steps[i])
            return float(steps[-1])

        base_ranges = dict(target_ranges)
        chosen_ranges = dict(base_ranges)

        max_len_non = 1
        for f in non_tempo:
            max_len_non = max(max_len_non, len(self.config.expand_steps.get(f, (0.0,))))

        best_non = None
        for i in range(max_len_non):
            expanded = dict(base_ranges)
            for f in non_tempo:
                expanded[f] = self._expanded_range(f, base_ranges[f], step_for(f, i))
            filtered = self._filter_by_ranges(idx, expanded)
            best_non = expanded
            if filtered.size >= int(k):
                exp_for_score = {f: self._make_finite_bounds(f, a, b) for f, (a, b) in expanded.items()}
                return filtered, exp_for_score

        if best_non is not None:
            chosen_ranges = best_non

        # If tempo not requested => done
        if not tempo_in:
            filtered = self._filter_by_ranges(idx, chosen_ranges)
            exp_for_score = {f: self._make_finite_bounds(f, a, b) for f, (a, b) in chosen_ranges.items()}
            return filtered, exp_for_score

        # Tempo is always hard: never expand it
        filtered = self._filter_by_ranges(idx, chosen_ranges)
        exp_for_score = {f: self._make_finite_bounds(f, a, b) for f, (a, b) in chosen_ranges.items()}
        return filtered, exp_for_score

    # -----------------------------
    # Bucket helpers (PATCHED ARTIST MATCH)
    # -----------------------------
    def _indices_by_artist_contains(self, artist_query: str) -> np.ndarray:
        """
        PATCH:
        - Exact-token match across ALL artists (so "rihanna" matches duets/features)
        - NO false positives like Mandrake / Nick Drake / Pete Drake
        - Soft fallback contains() only if exact-token yields zero rows
        """
        q = (artist_query or "").strip().lower()
        if not q:
            return np.arange(len(self.df), dtype=np.int64)

        needle = f"|{q}|"
        mask_any = self._artists_tokens_str.astype(str).str.contains(needle, regex=False)
        idx = np.flatnonzero(mask_any.to_numpy())

        if idx.size == 0 and "artists" in self.df.columns:
            s = self.df["artists"].astype(str).str.lower()
            idx = np.flatnonzero(s.str.contains(q, regex=False).to_numpy())

        return idx.astype(np.int64)

    def _indices_by_genre_contains(self, genre_query: str) -> np.ndarray:
        return self.store.get_row_indices_by_genre(genre_query)


    def _filter_explicit_indices(self, idx: np.ndarray, allow_explicit: bool) -> np.ndarray:
        if allow_explicit:
            return idx
        if "explicit" not in self.df.columns:
            return idx

        exp = pd.to_numeric(self.df["explicit"], errors="coerce").fillna(0).astype(int).to_numpy()
        idx = np.asarray(idx, dtype=np.int64)
        return idx[(exp[idx] == 0)]

    never = staticmethod(frozenset)  # returns the tracks the user never wants: set by the app

    @lru_cache(maxsize=32)
    def rows_of_tracks(self, track_ids: frozenset) -> np.ndarray:
        return np.flatnonzero(self.df["track_id"].isin(track_ids).to_numpy())

    def _apply_exclusions(
        self,
        idx: np.ndarray,
        *,
        exclude_artists: Optional[List[str]] = None,
        exclude_genres: Optional[List[str]] = None,
    ) -> np.ndarray:
        exclude_artists = [str(x).strip() for x in (exclude_artists or []) if str(x).strip()]
        exclude_genres = [str(x).strip() for x in (exclude_genres or []) if str(x).strip()]

        idx = np.asarray(idx, dtype=np.int64)
        never = self.never()
        if never:
            idx = idx[~np.isin(idx, self.rows_of_tracks(never))]
        if idx.size == 0:
            return idx

        # --- artist ban ---
        if exclude_artists:
            parts = [self._indices_by_artist_contains(a) for a in exclude_artists]
            ex_idx = np.unique(np.concatenate(parts).astype(np.int64)) if parts else np.array([], dtype=np.int64)
            if ex_idx.size:
                idx = idx[~np.isin(idx, ex_idx)]

        # --- genre ban ---
        if exclude_genres:
            parts = [self._indices_by_genre_contains(g) for g in exclude_genres]
            ex_idx = np.unique(np.concatenate(parts).astype(np.int64)) if parts else np.array([], dtype=np.int64)
            if ex_idx.size:
                idx = idx[~np.isin(idx, ex_idx)]

        return idx.astype(np.int64)


    def _normalize_region_inputs(self, regions: Optional[List[str]]) -> List[str]:
        return [str(x).strip().upper() for x in (regions or []) if str(x).strip()]


    def _slice_ranked_region_genres(
        self,
        ranked: List[tuple],
        *,
        popularity_tier: str = "",
        default_top_n: int = 50,
    ) -> List[str]:
        """
        Select a subset of ranked regional genres according to popularity tier.

        ranked: list of (genre, score/count), already sorted desc.
        """
        popularity_tier = (popularity_tier or "").strip().lower()
        ranked_genres = [g for g, _ in (ranked or []) if str(g).strip()]
        n = len(ranked_genres)

        if n == 0:
            return []

        if not popularity_tier:
            return ranked_genres[: int(default_top_n)]

        q1 = max(1, int(round(n * 0.25)))
        q2 = max(q1 + 1, int(round(n * 0.50)))
        q3 = max(q2 + 1, int(round(n * 0.75)))

        if popularity_tier == "mainstream":
            # top quartile, capped
            return ranked_genres[: min(q1, 40)]

        if popularity_tier == "balanced":
            # stable default
            return ranked_genres[: min(n, int(default_top_n))]

        if popularity_tier == "niche":
            # middle band
            out = ranked_genres[q1:q3]
            return out[:50]

        if popularity_tier in {"deep", "discovery"}:
            # lower-middle + tail, not just ultra-obscure bottom
            out = ranked_genres[q2:]
            return out[:50]

        return ranked_genres[: int(default_top_n)]


    def _get_region_genres_for_universe(
        self,
        *,
        iso: str,
        popularity_tier: str = "",
        default_top_n: int = 50,
    ) -> List[str]:
        """
        Regional genre policy for universe building.
        """
        payload = get_region_payload(iso=iso, top_n=120)
        if not payload.get("ok"):
            return []

        ranked = payload.get("expanded_genres_ranked", []) or []
        chosen = self._slice_ranked_region_genres(
            ranked,
            popularity_tier=popularity_tier,
            default_top_n=default_top_n,
        )

        # fallback on payload["genres"] if ranked is empty
        if not chosen:
            fallback = payload.get("genres", []) or []
            return [g for g in fallback[:default_top_n] if str(g).strip()]

        return chosen


    from .region_genres import get_region_payload
    def _get_region_genres_ranked(
        self,
        regions: Optional[List[str]],
        top_n_per_region: int = 10,
    ) -> Tuple[List[str], Dict[str, List[str]]]:
        regions = self._normalize_region_inputs(regions)
        if not regions:
            return [], {}

        merged: List[str] = []
        per_region: Dict[str, List[str]] = {}

        for iso in regions:
            payload = get_region_payload(iso=iso, top_n=120)
            if not payload.get("ok"):
                continue

            ranked = payload.get("expanded_genres_ranked", []) or []
            top_genres = [g for g, _c in ranked[:top_n_per_region]]
            per_region[iso] = top_genres

            for g in top_genres:
                if g not in merged:
                    merged.append(g)

        return merged, per_region


    def _resolve_popularity_focus_genres(
        self,
        *,
        region_genres: Optional[List[str]] = None,
        manual_genres: Optional[List[str]] = None,
        max_genres: int = 10,
        per_region: Optional[Dict[str, List[str]]] = None,
    ) -> List[str]:
        region_genres = [str(x).strip() for x in (region_genres or []) if str(x).strip()]
        manual_genres = [str(x).strip() for x in (manual_genres or []) if str(x).strip()]

        # If user manually selected genres, keep priority to those
        if manual_genres:
            if region_genres:
                region_set = {g.lower() for g in region_genres}
                manual_in_region = [g for g in manual_genres if g.lower() in region_set]
                if manual_in_region:
                    return manual_in_region
            return manual_genres  # all of them: the limit is for the genres of a region

        # NEW: balanced round-robin across regions
        if per_region:
            ordered_regions = list(per_region.keys())
            buckets = {
                iso: [str(g).strip() for g in (per_region.get(iso) or []) if str(g).strip()]
                for iso in ordered_regions
            }

            out: List[str] = []
            seen = set()
            depth = 0

            while len(out) < max_genres:
                added = False
                for iso in ordered_regions:
                    arr = buckets.get(iso, [])
                    if depth < len(arr):
                        g = arr[depth]
                        gl = g.lower()
                        if gl not in seen:
                            seen.add(gl)
                            out.append(g)
                            added = True
                            if len(out) >= max_genres:
                                break
                if not added:
                    break
                depth += 1

            if out:
                return out[:max_genres]

        return region_genres[:max_genres]


    def candidates_needed(self, tracks: int, popularity_tier: str = "") -> int:
        """How many candidates are enough to choose `tracks` songs, so that the
        limits are widened only when there are fewer. The margin leaves room for
        the cap on each artist and for the tracks a popularity tier discards."""
        low, high = self._tier_to_percentiles(popularity_tier)
        share = (high - low) if low is not None and high is not None else 1.0
        return int(np.ceil(self.CANDIDATE_MARGIN * int(tracks) / share))

    def _build_region_universe_indices(
        self,
        *,
        selected_regions: Optional[List[str]] = None,
        exclude_artists: Optional[List[str]] = None,
        exclude_genres: Optional[List[str]] = None,
        popularity_tier: str = "",
        default_top_n: int = 50,
    ) -> np.ndarray:
        t0_total = time.perf_counter()
        regions = tuple(sorted(self._normalize_region_inputs(selected_regions)))
        if not regions:
            return np.arange(len(self.df), dtype=np.int64)

        cache_key = ("region_universe", regions, (popularity_tier or "").strip().lower(), int(default_top_n))

        if not hasattr(self, "_region_universe_cache"):
            self._region_universe_cache = {}

        if cache_key in self._region_universe_cache:
            universe = self._region_universe_cache[cache_key].copy()
        else:
            region_genres_all: List[str] = []

            for iso in regions:
                chosen = self._get_region_genres_for_universe(
                    iso=iso,
                    popularity_tier=popularity_tier,
                    default_top_n=default_top_n,
                )
                region_genres_all.extend(chosen)

            region_genres_all = list(dict.fromkeys([g for g in region_genres_all if str(g).strip()]))

            if not region_genres_all:
                universe = np.arange(len(self.df), dtype=np.int64)
            else:
                universe = np.asarray(
                    self.store.get_row_indices_by_genres(region_genres_all),
                    dtype=np.int64,
                )

            self._region_universe_cache[cache_key] = universe.copy()

        universe = self._apply_exclusions(
            universe,
            exclude_artists=exclude_artists,
            exclude_genres=exclude_genres,
        )
        return universe.astype(np.int64)


    # -----------------------------
    # Internals: scaling + distance + constraints
    # -----------------------------
    def _user_vector_scaled(self, user_input: Dict[str, float]) -> np.ndarray:
        stdizer = self.store.standardizer
        mean = stdizer.mean.astype(np.float32)
        std = stdizer.std.astype(np.float32)

        raw = mean.copy()
        for f, v in (user_input or {}).items():
            if f in self._feat_idx and v is not None:
                raw[self._feat_idx[f]] = float(v)

        u = (raw - mean) / std
        return u.astype(np.float32)

    def _weighted_distance(self, Xcand: np.ndarray, u: np.ndarray, w: np.ndarray) -> np.ndarray:
        diff = Xcand - u

        if self.config.key_cyclic and "key" in self._feat_idx:
            ki = self._feat_idx["key"]
            stdizer = self.store.standardizer
            mean = float(stdizer.mean[ki])
            std = float(stdizer.std[ki])

            key_raw_cand = (Xcand[:, ki] * std + mean)
            key_raw_u = (u[ki] * std + mean)

            unknown_mask = (key_raw_cand < 0) | (key_raw_u < 0)

            a = np.mod(key_raw_cand, 12.0)
            b = np.mod(key_raw_u, 12.0)
            cyc = np.minimum(np.abs(a - b), 12.0 - np.abs(a - b))
            cyc_norm = (cyc / 6.0).astype(np.float32)
            diff[:, ki] = np.where(unknown_mask, 0.0, cyc_norm).astype(np.float32)

        diff_w = diff * w
        return np.sqrt(np.sum(diff_w * diff_w, axis=1)).astype(np.float32)

    @staticmethod
    def _topk_indices(d: np.ndarray, k: int) -> np.ndarray:
        if k >= len(d):
            return np.argsort(d)
        part = np.argpartition(d, kth=k - 1)[:k]
        return part[np.argsort(d[part])]

    def _apply_constraints(
        self,
        candidate_indices: np.ndarray,
        k: int,
        max_per_artist: int,
        exclude_track_ids: set,
        artist_caps: Optional[Dict[str, int]] = None,
    ) -> List[int]:
        selected: List[int] = []
        artist_counts: Dict[str, int] = {}

        tid_col = "track_id" if "track_id" in self.df.columns else ("id" if "id" in self.df.columns else None)

        for idx in candidate_indices:
            row = self.df.iloc[int(idx)]

            if tid_col is not None:
                tid = str(row.get(tid_col, "")).strip()
                if tid and tid in exclude_track_ids:
                    continue

            a = primary_artist_from_field(row.get("artists", ""))
            if a:
                cap = int(max_per_artist)
                if artist_caps and a in artist_caps:
                    cap = int(artist_caps[a])

                c = artist_counts.get(a, 0)
                if c >= cap:
                    continue
                artist_counts[a] = c + 1

            selected.append(int(idx))
            if len(selected) >= int(k):
                break

        return selected

    # -----------------------------
    # Universe builder + Pool builder (Planner foundation)
    # -----------------------------
    def build_universe_indices(
        self,
        *,
        selected_regions: Optional[List[str]] = None,
        include_artists: Optional[List[str]] = None,
        include_genres: Optional[List[str]] = None,
        exclude_artists: Optional[List[str]] = None,
        exclude_genres: Optional[List[str]] = None,
        popularity_tier: str = "",
    ) -> np.ndarray:
        include_artists = [str(x).strip() for x in (include_artists or []) if str(x).strip()]
        include_genres = [str(x).strip() for x in (include_genres or []) if str(x).strip()]
        exclude_artists = [str(x).strip() for x in (exclude_artists or []) if str(x).strip()]
        exclude_genres = [str(x).strip() for x in (exclude_genres or []) if str(x).strip()]

        selected_regions = self._normalize_region_inputs(selected_regions)

        if selected_regions:
            return self._build_region_universe_indices(
                selected_regions=selected_regions,
                exclude_artists=exclude_artists,
                exclude_genres=exclude_genres,
                popularity_tier=popularity_tier,
                default_top_n=50,
            )

        if not include_artists and not include_genres:
            universe = np.arange(len(self.df), dtype=np.int64)
        else:
            parts = []
            for a in include_artists:
                parts.append(self._indices_by_artist_contains(a))
            for g in include_genres:
                parts.append(self._indices_by_genre_contains(g))
            universe = (
                np.unique(np.concatenate(parts).astype(np.int64))
                if parts
                else np.arange(len(self.df), dtype=np.int64)
            )

        if exclude_artists:
            ex_parts = [self._indices_by_artist_contains(a) for a in exclude_artists]
            ex_idx = np.unique(np.concatenate(ex_parts).astype(np.int64)) if ex_parts else np.array([], dtype=np.int64)
            if ex_idx.size:
                universe = universe[~np.isin(universe, ex_idx)]

        if exclude_genres:
            ex_parts = [self._indices_by_genre_contains(g) for g in exclude_genres]
            ex_idx = np.unique(np.concatenate(ex_parts).astype(np.int64)) if ex_parts else np.array([], dtype=np.int64)
            if ex_idx.size:
                universe = universe[~np.isin(universe, ex_idx)]

        return universe.astype(np.int64)


    def _tier_to_percentiles(self, tier: str) -> Tuple[Optional[float], Optional[float]]:
        """
        Returns (p_low, p_high) in [0..1] percentiles.
        None means open bound.
        """
        t = (tier or "").strip().lower()

        if t == "mainstream":
            return (0.75, 1.00)   # top quartile

        if t == "balanced":
            return (0.50, 1.00)   # top half

        if t == "niche":
            return (0.25, 0.75)   # middle band

        if t in {"deep cuts", "deep", "discovery"}:
            return (0.00, 0.50)   # bottom half

        return (None, None)

    def _apply_popularity_tier(
        self,
        idx: np.ndarray,
        *,
        tier: str,
        pool_size: int,
        genres_manual: Optional[List[str]] = None,
        scoped: bool = False,
        selected_regions: Optional[List[str]] = None,
        region_focus_genres: Optional[List[str]] = None,
    ) -> np.ndarray:
        """
        Popularity filter:
        - If NO manual genres: ABSOLUTE thresholds on Spotify popularity [0..100].
        - If manual genres present: RELATIVE per-genre using percentiles within each genre slice,
          then quota-mix union of candidates, capped to a reasonable size.
        """
        idx = np.asarray(idx, dtype=np.int64)
        if idx.size == 0:
            return idx

        tier = (tier or "").strip().lower()
        if not tier:
            return idx

        if "popularity" not in self.df.columns:
            return idx

        pop_all = pd.to_numeric(self.df["popularity"], errors="coerce").fillna(0).to_numpy(dtype=float)

        # ----------------------------
        # ABSOLUTE mode (no manual genres)
        # ----------------------------
        selected_regions = self._normalize_region_inputs(selected_regions)
        focus_genres = [str(g).strip() for g in (region_focus_genres or []) if str(g).strip()]
        gman = focus_genres if focus_genres else [str(g).strip() for g in (genres_manual or []) if str(g).strip()]

        if not gman:

            # Se siamo dentro un preset/range (muro invalicabile),
            # la popolarità deve essere RELATIVA allo scope corrente (idx)
            if scoped:
                p_low, p_high = self._tier_to_percentiles(tier)
                if p_low is None and p_high is None:
                    return idx

                p = pop_all[idx]
                if p.size == 0:
                    return idx[:0]

                lo = np.quantile(p, p_low) if p_low is not None else -np.inf
                hi = np.quantile(p, p_high) if p_high is not None else np.inf

                keep = idx[(p >= lo) & (p <= hi)]
                if keep.size == 0:
                    return idx[:0]

                if selected_regions:
                    CAP = int(min(max(250, pool_size), 1000))
                else:
                    CAP = int(min(max(400, pool_size), 2000))
                order = np.argsort(-pop_all[keep])
                keep = keep[order][:CAP]
                return keep.astype(np.int64)

            # Se NON c'è scope (nessun preset/range), usa soglie ASSOLUTE
            abs_map = {
                "mainstream": (80, 100),
                "balanced":   (40, 100),
                "niche":      (15, 60),
                "deep":       (0, 25),
                "discovery":  (0, 25),
            }
            mn, mx = abs_map.get(tier, (None, None))
            if mn is None and mx is None:
                return idx

            p = pop_all[idx]
            mask = np.ones(idx.size, dtype=bool)
            if mn is not None:
                mask &= (p >= float(mn))
            if mx is not None:
                mask &= (p <= float(mx))
            return idx[mask]

        # ----------------------------
        # RELATIVE per-genre mode (manual genres)
        # Percentiles within each genre slice + quota mix + cap
        # ----------------------------
        p_low, p_high = self._tier_to_percentiles(tier)
        if p_low is None and p_high is None:
            return idx

        # IMPORTANT: cap the popularity-filter output
        # because build_pool often asks for 10k, but popularity tier should not explode.
        CAP = int(min(max(400, pool_size), 2000))  # 400..2000

        G = len(gman)
        # If user selected tons of genres, quota-mix becomes silly: just union-filter and cap.
        TOO_MANY_GENRES = 10
        use_quotas = (G <= TOO_MANY_GENRES)

        # Quotas sum to CAP (e.g. CAP=2000, G=3 => 666/666/668)
        if use_quotas:
            base = CAP // G
            rem = CAP - base * (G - 1)
            quotas = [base] * (G - 1) + [rem]
        else:
            quotas = None  # union-only

        picked = []
        seen = set()

        for i, g in enumerate(gman):
            g_idx = np.asarray(self.store.get_row_indices_by_genre(g), dtype=np.int64)
            if g_idx.size == 0:
                continue

            # intersect with incoming idx
            g_idx = g_idx[np.isin(g_idx, idx)]
            if g_idx.size == 0:
                continue

            gp = pop_all[g_idx]
            if gp.size == 0:
                continue

            # quantile bounds inside THIS genre slice
            lo = np.quantile(gp, p_low) if p_low is not None else -np.inf
            hi = np.quantile(gp, p_high) if p_high is not None else np.inf

            keep = g_idx[(gp >= lo) & (gp <= hi)]
            if keep.size == 0:
                continue

            # rank by original popularity (desc)
            order = np.argsort(-pop_all[keep])
            keep = keep[order]

            if use_quotas:
                quota = int(quotas[i])
                keep = keep[:quota]

            # dedup preserving order
            for x in keep.tolist():
                if x not in seen:
                    seen.add(x)
                    picked.append(x)

        if len(picked) > CAP:
            # Keep the most popular, whatever the order of the genres in the list
            picked = sorted(picked, key=lambda x: -pop_all[x])[:CAP]

        if picked:
            return np.asarray(picked, dtype=np.int64)

        # ----------------------------
        # Fallback: if per-genre yields nothing, do a global percentile filter inside idx, then cap
        # ----------------------------
        p = pop_all[idx]
        lo = np.quantile(p, p_low) if p_low is not None else -np.inf
        hi = np.quantile(p, p_high) if p_high is not None else np.inf
        keep = idx[(p >= lo) & (p <= hi)]
        if keep.size == 0:
            return idx

        order = np.argsort(-pop_all[keep])
        keep = keep[order][:CAP]
        return keep.astype(np.int64)


    def build_pool(
        self,
        *,
        user_input: Dict[str, float],
        universe_idx: Optional[np.ndarray] = None,
        pool_size: int = 10000,
        allow_explicit: bool = False,
        exclude_track_ids: Optional[set] = None,
        shuffle_within_top: bool = True,
        random_state: int = 42,
        dontcare: Optional[Dict[str, bool]] = None,
        weight_overrides: Optional[Dict[str, float]] = None,
        ranges: Optional[Dict[str, Tuple[Optional[float], Optional[float]]]] = None,
        lock_tempo: bool = False,
        popularity_tier: str = "",
        popularity_genres: Optional[List[str]] = None,
        selected_regions: Optional[List[str]] = None,
        manual_genres: Optional[List[str]] = None,
        tracks_needed: Optional[int] = None,
    ) -> pd.DataFrame:
        """
        tracks_needed: songs to choose from this pool. The ranges are widened only
        if they hold too few candidates for them (default: a full pool_size).

        Build a ranked candidate pool from the track universe.
        Contract: ALWAYS returns a DataFrame that includes a '_row_idx' column
        mapping each row back to the original self.df row index.
        """

        # -----------------------------
        # Helpers
        # -----------------------------
        def _empty_pool_df() -> pd.DataFrame:
            """
            Return an empty pool with the expected schema (at least _row_idx).
            This prevents downstream crashes when the pool is empty.
            """
            base_cols = [
                "track_id",
                "track_name",
                "artists",
                "album_name",
                "popularity",
                "genres_list",
                "genres_str",
                "tempo",
                "danceability",
                "energy",
                "valence",
                "acousticness",
                "instrumentalness",
                "speechiness",
                "liveness",
            ]
            # keep only columns that exist in self.df
            cols = [c for c in base_cols if c in self.df.columns]

            data = {}
            for c in cols:
                # preserve dtype where possible
                try:
                    data[c] = pd.Series(dtype=self.df[c].dtype)
                except Exception:
                    data[c] = pd.Series(dtype="object")

            # always present
            data["_row_idx"] = pd.Series(dtype="int64")
            data["match"] = pd.Series(dtype="float64")

            # optional columns that downstream UI may expect
            data["track_genre"] = pd.Series(dtype="object")
            data["bpm"] = pd.Series(dtype="Int64")

            return pd.DataFrame(data)

        # -----------------------------
        # Setup
        # -----------------------------
        exclude_track_ids = exclude_track_ids or set()
        pool_size = int(max(50, pool_size))

        # Universe indices
        if universe_idx is not None:
            idx = np.asarray(universe_idx, dtype=np.int64)
        else:
            idx = np.arange(len(self.df), dtype=np.int64)

        # Explicit filter (may shrink to empty)
        idx = self._filter_explicit_indices(idx, allow_explicit=allow_explicit)
        if idx.size == 0:
            return _empty_pool_df()

        # -----------------------------
        # Popularity tier: absolute OR relative per selected genres
        # -----------------------------

        if idx.size == 0:
            return _empty_pool_df()

        # -----------------------------
        # Range engine
        # -----------------------------
        ranges = ranges or {}
        target_ranges = self._normalize_ranges(ranges)

        selected_regions = self._normalize_region_inputs(selected_regions)

        n_regions = len(selected_regions)

        top_n_per_region = 4 if n_regions >= 4 else 6
        max_focus_genres = min(24, max(10, n_regions * top_n_per_region))

        region_top_genres, per_region = self._get_region_genres_ranked(
            selected_regions,
            top_n_per_region=top_n_per_region,
        )

        focus_genres = self._resolve_popularity_focus_genres(
            region_genres=region_top_genres if selected_regions else None,
            manual_genres=manual_genres if manual_genres is not None else popularity_genres,
            max_genres=max_focus_genres,
            per_region=per_region if selected_regions else None,
        )

        expanded_ranges_finite = None
        if target_ranges:
            idx, expanded_ranges_finite = self._filter_with_controlled_feature_expansion(
                idx=idx,
                target_ranges=target_ranges,
                k=pool_size if tracks_needed is None else self.candidates_needed(tracks_needed, popularity_tier),
                lock_tempo=lock_tempo,
            )
            if idx.size == 0:
                return _empty_pool_df()
        # Apply popularity AFTER preset/ranges (preset is a wall)
        if popularity_tier:
            idx = self._apply_popularity_tier(
                idx,
                tier=popularity_tier,
                pool_size=min(pool_size, 2000),
                genres_manual=popularity_genres,
                scoped=bool(target_ranges),
                selected_regions=selected_regions,
                region_focus_genres=focus_genres,
            )
            if idx.size == 0:
                return _empty_pool_df()

        # Build user vector: if full ranges are given, use midpoints
        user_input = dict(user_input or {})
        for f, (mn, mx) in target_ranges.items():
            if mn is not None and mx is not None:
                user_input[f] = float(0.5 * (mn + mx))

        u_scaled = self._user_vector_scaled(user_input)

        # Feature weights
        w = self.w.copy()
        if weight_overrides:
            for f, val in weight_overrides.items():
                if f in self._feat_idx:
                    w[self._feat_idx[f]] = float(val)

        if dontcare:
            for f, flag in dontcare.items():
                if flag and f in self._feat_idx:
                    w[self._feat_idx[f]] = 0.0

        # -----------------------------
        # Distance ranking
        # -----------------------------
        d = self._weighted_distance(self.X[idx], u_scaled, w)

        if shuffle_within_top:
            rng = np.random.default_rng(random_state)
            d = d + rng.normal(loc=0.0, scale=1e-4, size=d.shape).astype(np.float32)

        # top indices
        top_local = self._topk_indices(d, min(pool_size, len(d)))
        top_global = idx[top_local]
        if top_global.size == 0:
            return _empty_pool_df()

        # Exclude track ids
        if exclude_track_ids:
            tid_col = (
                "track_id"
                if "track_id" in self.df.columns
                else ("id" if "id" in self.df.columns else None)
            )
            if tid_col:
                tids = (
                    self.df.iloc[top_global][tid_col]
                    .astype(str)
                    .str.strip()
                    .to_numpy()
                )
                keep = ~np.isin(tids, list(exclude_track_ids))
                top_global = top_global[keep]
                if top_global.size == 0:
                    return _empty_pool_df()

        # -----------------------------
        # Output frame
        # -----------------------------
        cols = [
            c for c in [
                "track_id",
                "track_name",
                "artists",
                "album_name",
                "popularity",
                "genres_list",
                "genres_str",
                "tempo",
                "danceability",
                "energy",
                "valence",
                "acousticness",
                "instrumentalness",
                "speechiness",
                "liveness",
            ]
            if c in self.df.columns
        ]

        out = self.df.iloc[top_global][cols].copy()
        out["_row_idx"] = np.asarray(top_global, dtype=np.int64)

        # normalize artists display
        if "artists" in out.columns:
            out["artists"] = out["artists"].apply(normalize_artists_field)

        # genre display
        out["track_genre"] = out.apply(two_genres_from_row, axis=1)

        # BPM
        if "tempo" in self.df.columns:
            sel = np.asarray(top_global, dtype=np.int64)
            out["bpm"] = (
                pd.to_numeric(self.df.iloc[sel]["tempo"], errors="coerce")
                .round()
                .astype("Int64")
                .to_numpy()
            )

        # match score
        if target_ranges and expanded_ranges_finite is not None and len(top_global) > 0:
            match_range = self._range_score_playlist_100(
                list(top_global), target_ranges, expanded_ranges_finite
            )
            d_sel = d[top_local][: len(match_range)]
            dmin = float(np.min(d_sel)) if len(d_sel) else 0.0
            dmax = float(np.max(d_sel)) if len(d_sel) else 1.0
            denom = (dmax - dmin) if (dmax - dmin) > 1e-9 else 1.0
            match_dist = 100.0 * (1.0 - (d_sel - dmin) / denom)
            out["match"] = np.round(0.75 * match_range + 0.25 * match_dist, 2)
        else:
            out["match"] = 0.0

        # sort
        if "popularity" in out.columns:
            out["popularity"] = pd.to_numeric(out["popularity"], errors="coerce").fillna(0)
            out = out.sort_values(["match", "popularity"], ascending=[False, False])
        else:
            out = out.sort_values("match", ascending=False)

        # last line of defense: contract guarantee
        if "_row_idx" not in out.columns:
            out["_row_idx"] = out.index.to_numpy()

        return out.reset_index(drop=True)