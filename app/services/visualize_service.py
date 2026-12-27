# app/services/visualize_service.py
"""Data behind the Visualizer page: how many tracks are left after each choice.

The browser receives the numeric columns of the whole dataset once and applies
the ranges itself, so the counts follow the sliders. Everything that needs the
recommender (genres, regions, popularity, widening) is computed here."""
from __future__ import annotations

import base64
import time
from functools import cached_property
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from .flow import normalize_flow
from .planner_service import PlannerService
from .presets import PRESETS
from .recommender import PlaylistRecommender, normalize_artists_field
from .song_slots import SongFinder

PLAYLIST = 50  # tracks of a Discovery playlist
RANGES = ("tempo", "energy", "danceability", "valence", "loudness", "year")
MAX_NAMES = 60

# key, mode and time_signature say little about how a track feels
MAP_FEATURES = ["danceability", "energy", "valence", "acousticness", "instrumentalness",
                "speechiness", "liveness", "tempo", "loudness"]
LABELS = {
    "danceability": "ballabile", "energy": "energica", "valence": "solare", "acousticness": "acustica",
    "instrumentalness": "strumentale", "speechiness": "parlata", "liveness": "dal vivo", "tempo": "veloce",
    "loudness": "forte",
}


class SongMap:
    """PCA of the dataset: tracks that sound alike end up close to each other.

    Two axes cannot hold nine features: `explained` says how much they keep."""

    def __init__(self, df: pd.DataFrame):
        X = df[MAP_FEATURES].to_numpy(dtype=np.float64)
        std = X.std(axis=0)
        # Clipped, or a few extreme tracks would squeeze all the others together
        Z = np.clip((X - X.mean(axis=0)) / np.where(std < 1e-9, 1.0, std), -3, 3)
        Z -= Z.mean(axis=0)
        values, vectors = np.linalg.eigh(np.cov(Z, rowvar=False))
        axes = vectors[:, np.argsort(values)[::-1][:2]]
        for i, feature in enumerate(("energy", "danceability")):
            if axes[MAP_FEATURES.index(feature), i] < 0:
                axes[:, i] *= -1
        self.explained = float(np.sort(values)[::-1][:2].sum() / max(values.sum(), 1e-12))
        xy = Z @ axes
        scale = np.percentile(np.abs(xy), 99.9, axis=0)
        self.xy = np.clip(xy / np.where(scale < 1e-9, 1.0, scale), -1.15, 1.15).astype(np.float32)
        self.axes = [self._describe(axes[:, i]) for i in range(2)]

    @staticmethod
    def _describe(weights: np.ndarray) -> Dict[str, str]:
        def side(sign: int) -> str:
            order = np.argsort(-sign * weights)[:2]
            return " · ".join(LABELS[MAP_FEATURES[i]] for i in order if sign * weights[i] > 0.25)
        return {"low": side(-1), "high": side(1)}


class VisualizeService:
    def __init__(self, recommender: PlaylistRecommender):
        self.rec = recommender
        self.df = recommender.df
        self.version = time.time_ns() // 1000  # the page reloads when the dataset under it changes
        self.map = SongMap(self.df)
        self.n = len(self.df)
        self._columns = self._build_columns()

    # ---------- whole dataset ----------

    def _build_columns(self) -> List[Tuple[str, np.ndarray]]:
        df = self.df
        # The planner counts artists by this same string
        artist = df["artists"].map(normalize_artists_field).str.strip().str.lower()
        cols = [(f, df[f].to_numpy("<f4")) for f in RANGES if f != "year"]
        cols += [("x", self.map.xy[:, 0].astype("<f4")), ("y", self.map.xy[:, 1].astype("<f4")),
                 ("artist", pd.factorize(artist)[0].astype("<i4")),
                 ("year", df["year"].fillna(0).to_numpy("<i2")),
                 ("popularity", df["popularity"].fillna(0).clip(0, 100).to_numpy("u1"))]
        return cols

    def meta(self) -> dict:
        return {"version": self.version, "n": self.n, "axes": self.map.axes, "explained": round(self.map.explained, 3),
                "columns": [{"name": name, "dtype": col.dtype.str.lstrip("<|")} for name, col in self._columns]}

    def columns(self) -> bytes:
        return b"".join(col.tobytes() for _, col in self._columns)

    def rows_of(self, track_ids: List[str]) -> List[int]:
        at = {t: row for row, t in enumerate(self.df["track_id"])} if track_ids else {}
        return [at[t] for t in track_ids if t in at]

    @cached_property
    def finder(self) -> SongFinder:
        return SongFinder(self.df)

    def names(self, rows: List[int]) -> List[dict]:
        rows = [int(r) for r in rows[:MAX_NAMES] if 0 <= int(r) < self.n]
        return [{
            "row": row, "id": str(t.track_id), "name": str(t.track_name), "artists": normalize_artists_field(t.artists),
            "genres": list(t.genres_list)[:3], "year": int(t.year), "popularity": int(t.popularity or 0),
            "bpm": round(float(t.tempo)), "energy": round(float(t.energy), 3), "valence": round(float(t.valence), 3),
            "danceability": round(float(t.danceability), 3), "loudness": round(float(t.loudness), 1),
        } for row, t in zip(rows, self.df.iloc[rows].itertuples(index=False))]

    # ---------- one selection ----------

    def _request(self, discovery: Dict[str, Any]):
        return PlannerService(self.rec)._parse_discovery_payload(discovery)

    def _ranges(self, req) -> Dict[str, Tuple[Optional[float], Optional[float]]]:
        return {f: r for f, r in self.rec._normalize_ranges(req.ranges).items() if not req.dontcare.get(f)}

    def _universe(self, req) -> Tuple[np.ndarray, List[dict]]:
        """Everything but the numeric ranges, one choice at a time, as the generator does.

        Included keywords only move tracks up in the ranking, so they do not count here."""
        steps = [{"label": "Catalogo", "count": self.n}]

        def step(label: str, rows: np.ndarray, detail: str = "") -> np.ndarray:
            steps.append({"label": label, "detail": detail, "count": int(len(rows))})
            return rows

        idx = self.rec.build_universe_indices(
            selected_regions=req.selected_regions, include_artists=req.include_artists,
            include_genres=req.include_genres, popularity_tier=req.popularity_tier)
        if req.selected_regions:
            step("Regioni", idx, ", ".join(req.selected_regions))
        elif req.include_genres or req.include_artists:
            label = "Generi e artisti" if req.include_genres and req.include_artists else "Generi" if req.include_genres else "Artisti"
            step(label, idx, ", ".join(req.include_genres + req.include_artists))
        if req.exclude_artists or req.exclude_genres or self.rec.never():
            idx = step("Esclusioni", self.rec._apply_exclusions(
                idx, exclude_artists=req.exclude_artists, exclude_genres=req.exclude_genres),
                ", ".join(req.exclude_genres + req.exclude_artists))
        if req.exclude_keywords:
            text = self.rec._kw_blob.iloc[idx]
            keep = np.ones(len(idx), dtype=bool)
            for word in req.exclude_keywords:
                keep &= ~text.str.contains(word.lower(), regex=False).to_numpy()
            idx = step("Parole escluse", idx[keep], ", ".join(req.exclude_keywords))
        if not req.allow_explicit:
            idx = step("Senza testi espliciti", self.rec._filter_explicit_indices(idx, allow_explicit=False))
        # Rare filters that have no chart of their own
        other = {f: r for f, r in self._ranges(req).items() if f not in RANGES}
        if other:
            idx = step("Altre caratteristiche", self.rec._filter_by_ranges(idx, other), ", ".join(other))
        return np.asarray(idx, dtype=np.int64), steps

    def universe(self, discovery: Dict[str, Any]) -> dict:
        req = self._request(discovery)
        idx, steps = self._universe(req)
        mask = np.zeros(self.n, dtype=bool)
        mask[idx] = True
        return {"version": self.version, "steps": steps, "tier": req.popularity_tier,
                "flow": normalize_flow(discovery.get("flow"), PRESETS.get(str(discovery.get("preset") or ""))),
                "genres": req.include_genres, "allow_explicit": bool(req.allow_explicit),
                "ranges": {f: list(r) for f, r in self._ranges(req).items() if f in RANGES},
                "mask": base64.b64encode(np.packbits(mask, bitorder="little").tobytes()).decode()}

    def pool(self, discovery: Dict[str, Any]) -> dict:
        """What the generator really starts from: ranges it widened, then popularity."""
        req = self._request(discovery)
        idx, _ = self._universe(req)
        ranges = self._ranges(req)
        out: Dict[str, Any] = {"version": self.version, "strict": None, "wide": None, "widened": {}}

        def with_tier(rows: np.ndarray) -> np.ndarray:
            if not req.popularity_tier or not rows.size:
                return rows
            return self.rec._apply_popularity_tier(
                rows, tier=req.popularity_tier, pool_size=2000, genres_manual=req.include_genres,
                scoped=bool(ranges), selected_regions=self.rec._normalize_region_inputs(req.selected_regions))

        strict = self.rec._filter_by_ranges(idx, ranges)
        if req.popularity_tier:
            out["strict"] = [int(i) for i in with_tier(strict)]
        if ranges:
            wide, used = self.rec._filter_with_controlled_feature_expansion(
                idx=idx, target_ranges=ranges, k=self.rec.candidates_needed(PLAYLIST, req.popularity_tier), lock_tempo=req.lock_tempo)
            for f, (lo, hi) in ranges.items():
                a, b = used[f]
                new = [None if lo is None else round(float(a), 3), None if hi is None else round(float(b), 3)]
                if new != [None if v is None else round(float(v), 3) for v in (lo, hi)]:
                    out["widened"][f] = new
            out["wide"] = int(len(with_tier(wide)))
        return out


def service_for(app) -> VisualizeService:
    """One service per loaded dataset: rebuilt after the Extender reloads it."""
    rec = app.config["RECOMMENDER"]
    current: Optional[VisualizeService] = app.config.get("VISUALIZE_SERVICE")
    if current is None or current.rec is not rec:
        current = app.config["VISUALIZE_SERVICE"] = VisualizeService(rec)
    return current
