# app/services/planner_service.py
from __future__ import annotations

import copy
import math
import hashlib
import json
from collections import Counter
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from functools import cached_property
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd

from app.services.flow import normalize_flow, order_playlist
from app.services.italian import CLASSIC_YEARS, ITALIAN_GENRES, closest_first, parse_share
from app.services.presets import PRESETS
from app.services.recommender import PlaylistRecommender, normalize_artists_field


# ----------------------------
# small utils
# ----------------------------

VALID_WEEKDAYS = {0, 1, 2, 3, 4, 5, 6}
DEFAULT_WEEKDAYS = [1, 2, 3, 4, 5]


def _dayiso_to_date(s: str) -> date:
    return datetime.strptime(s, "%Y-%m-%d").date()


def _stable_int_seed(*parts: str, mod: int = 2_147_483_647) -> int:
    """
    Deterministic seed from strings, stable across processes.
    """
    h = hashlib.sha256("|".join(parts).encode("utf-8")).hexdigest()
    return int(h[:12], 16) % mod


def _draw(popularity: pd.Series, seed: int) -> np.ndarray:
    """Random order (lowest first) where known tracks are likelier to come early."""
    weight = (popularity.to_numpy(dtype=float) + 5) ** 2
    return np.random.default_rng(seed).exponential(size=len(weight)) / weight


def _as_bool(v: Any, default: bool = False) -> bool:
    if v is None:
        return bool(default)
    if isinstance(v, bool):
        return v
    if isinstance(v, (int, float)):
        return bool(v)
    s = str(v).strip().lower()
    if not s:
        return bool(default)
    return s in {"1", "true", "yes", "on"}


def _as_list_str(x: Any) -> List[str]:
    if x is None:
        return []
    if isinstance(x, list):
        return [str(v).strip() for v in x if str(v).strip()]
    if isinstance(x, tuple):
        return [str(v).strip() for v in x if str(v).strip()]

    s = str(x).strip()
    if not s:
        return []

    if "," in s:
        return [p.strip() for p in s.split(",") if p.strip()]

    return [s]


def _clean_range_pair(v: Any) -> Tuple[Optional[float], Optional[float]]:
    """
    Accepts:
      - [min,max] or (min,max)
      - {"min":..,"max":..}
      - single numeric (treated as midpoint -> no hard bounds)
    Returns (mn, mx) as floats or None.
    """
    if v is None:
        return (None, None)

    if isinstance(v, dict):
        mn = v.get("min", None)
        mx = v.get("max", None)
        try:
            mn = None if mn is None or mn == "" else float(mn)
        except Exception:
            mn = None
        try:
            mx = None if mx is None or mx == "" else float(mx)
        except Exception:
            mx = None
        return (mn, mx)

    if isinstance(v, (list, tuple)) and len(v) >= 2:
        a, b = v[0], v[1]
        try:
            a = None if a is None or a == "" else float(a)
        except Exception:
            a = None
        try:
            b = None if b is None or b == "" else float(b)
        except Exception:
            b = None
        return (a, b)

    return (None, None)


def _midpoint(a: Optional[float], b: Optional[float]) -> Optional[float]:
    if a is None and b is None:
        return None
    if a is None:
        return float(b)
    if b is None:
        return float(a)
    return (float(a) + float(b)) / 2.0


def _normalize_weekdays(values: Any) -> List[int]:
    out: List[int] = []
    if not isinstance(values, list):
        values = DEFAULT_WEEKDAYS

    for x in values:
        try:
            v = int(x)
            if v in VALID_WEEKDAYS:
                out.append(v)
        except Exception:
            continue

    out = sorted(set(out))
    return out or DEFAULT_WEEKDAYS.copy()


def _compute_day_isos(window_start: date, weeks: int, weekdays: List[int], cols: int = 14) -> List[str]:
    """
    Compute actual slot dates inside the visible planner window.
    JS weekdays convention:
      Mon=1 .. Sat=6, Sun=0
    """
    day_isos: List[str] = []
    weekday_set = set(_normalize_weekdays(weekdays))

    for c in range(cols):
        d = window_start + timedelta(days=c)
        week_index = (c // 7) + 1
        if week_index > int(weeks):
            continue

        js_day = (d.weekday() + 1) % 7
        if js_day not in weekday_set:
            continue

        day_isos.append(d.isoformat())

    return day_isos


def _df_to_tracks_payload(df: pd.DataFrame, minutes: pd.Series) -> List[Dict[str, Any]]:
    """
    Frontend-friendly payload for planner slots.
    Includes summary-friendly audio features.
    minutes: length of each track, by track_id.
    """
    if df is None or df.empty:
        return []

    out: List[Dict[str, Any]] = []
    for _, r in df.iterrows():
        bpm_val = r.get("bpm", r.get("tempo", None))
        match_val = r.get("match", None)
        popularity_val = r.get("popularity", None)

        energy_val = r.get("energy", None)
        valence_val = r.get("valence", None)
        danceability_val = r.get("danceability", None)

        out.append({
            "track_id": str(r.get("track_id", "") or "").strip(),
            "title": str(r.get("track_name", "") or "").strip(),
            "artist": str(r.get("artists", "") or "").strip(),
            "genre": str(r.get("track_genre", "") or "").strip(),

            "bpm": None if pd.isna(bpm_val) else float(bpm_val),
            "match": None if pd.isna(match_val) else float(match_val),
            "popularity": None if pd.isna(popularity_val) else float(popularity_val),

            "energy": None if pd.isna(energy_val) else float(energy_val),
            "valence": None if pd.isna(valence_val) else float(valence_val),
            "danceability": None if pd.isna(danceability_val) else float(danceability_val),
            "seconds": round(60 * float(minutes.get(r.get("track_id"), TYPICAL_MINUTES))),
        })
    return out

def _extract_genres_from_row(row: pd.Series) -> List[str]:
    def _split_genres(value: Any) -> List[str]:
        """
        Split robustly on both:
        - "|"  (internal genres_str separator)
        - ","  (display / compact genre separator)

        Example:
          "canzone d'autore, classic italian pop"
          -> ["canzone d'autore", "classic italian pop"]
        """
        s = str(value or "").strip()
        if not s:
            return []

        out_parts: List[str] = []

        # first split on pipe
        for chunk in s.split("|"):
            chunk = chunk.strip()
            if not chunk:
                continue

            # then split each chunk on comma
            for sub in chunk.split(","):
                g = sub.strip()
                if g:
                    out_parts.append(g)

        return out_parts

    out: List[str] = []

    gl = row.get("genres_list", None)
    if isinstance(gl, list):
        for x in gl:
            out.extend(_split_genres(x))

    if not out:
        gs = str(row.get("genres_str", "") or "").strip()
        if gs:
            out.extend(_split_genres(gs))

    if not out:
        tg = str(row.get("track_genre", "") or "").strip()
        if tg:
            out.extend(_split_genres(tg))

    seen = set()
    cleaned: List[str] = []
    for g in out:
        g2 = g.strip()
        g2l = g2.lower()
        if g2 and g2l not in seen:
            seen.add(g2l)
            cleaned.append(g2)

    return cleaned


def _bridge_genres_from_results(
    playlist_df: pd.DataFrame,
    *,
    exclude_genres: List[str],
    already_included_genres: List[str],
    top_n: int = 25,
) -> List[str]:
    if playlist_df is None or playlist_df.empty:
        return []

    ex = {g.strip().lower() for g in (exclude_genres or []) if g and g.strip()}
    already = {g.strip().lower() for g in (already_included_genres or []) if g and g.strip()}

    cnt: Dict[str, int] = {}
    for _, row in playlist_df.iterrows():
        for g in _extract_genres_from_row(row):
            gl = g.lower()
            if gl in ex or gl in already:
                continue
            cnt[g] = cnt.get(g, 0) + 1

    if not cnt:
        return []

    return [g for g, _ in sorted(cnt.items(), key=lambda kv: kv[1], reverse=True)[:top_n]]


# Enough candidates to cover a slot even with short tracks: the playlist is then cut by real length
SHORT_TRACK_MINUTES = 3.0
TYPICAL_MINUTES = 3.7
FAMILIAR = 35  # popularity from which a track is worth playing instead of a repetition
MAX_TRACKS_PER_SLOT = 300


def _compute_k_from_slot_duration(
    start_hhmm: str,
    end_hhmm: str,
    *,
    avg_track_minutes: float = SHORT_TRACK_MINUTES,
    k_min: int = 5,
    k_max: int = 50,
) -> int:
    def _time_to_min(t: str) -> int:
        hh, mm = t.split(":")
        return int(hh) * 60 + int(mm)

    start_min = _time_to_min(start_hhmm)
    end_min = _time_to_min(end_hhmm)

    duration = max(0, end_min - start_min)
    if duration <= 0:
        return k_min

    k = math.ceil(duration / float(avg_track_minutes))
    return max(k_min, min(int(k), k_max))



# ----------------------------
# Planner request model
# ----------------------------

@dataclass
class PlannerRequest:
    """
    Canonical form used by PlannerService. Built from a Discovery payload.
    """
    user_input: Dict[str, float]
    ranges: Dict[str, Tuple[Optional[float], Optional[float]]]

    selected_regions: List[str]

    include_artists: List[str]
    include_genres: List[str]
    include_keywords: List[str]
    include_mode: str  # "must" | "must_any" | "prefer"

    allow_explicit: bool

    exclude_artists: List[str]
    exclude_genres: List[str]
    exclude_keywords: List[str]

    dontcare: Dict[str, bool]
    weight_overrides: Dict[str, float]

    strict_semantics: bool
    lock_tempo: bool
    pool_size: int

    popularity_tier: str


# ----------------------------
# Planner Service
# ----------------------------

class PlannerService:
    """
    Planner behavior:
      - strict semantics always ON
      - tempo lock honored only if tempo range exists
      - a single slot is generated from one global master pool
      - total tracks = number of actual slot occurrences * k
      - distribution across days uses popularity buckets
    """

    def __init__(self, recommender: PlaylistRecommender):
        self.rec = recommender

    @classmethod
    def from_app(cls, app) -> "PlannerService":
        rec = app.config.get("RECOMMENDER", None)
        if rec is None:
            raise RuntimeError("Missing app.config['RECOMMENDER']")
        if not isinstance(rec, PlaylistRecommender):
            if not hasattr(rec, "recommend_from_pool"):
                raise RuntimeError("RECOMMENDER is not a PlaylistRecommender-like object")
        return cls(rec)

    # ---------- payload parsing ----------

    def _parse_discovery_payload(self, payload: Dict[str, Any]) -> PlannerRequest:
        p = dict(payload or {})

        if "discovery" in p and isinstance(p["discovery"], dict):
            base = {k: v for k, v in p.items() if k != "discovery"}
            base.update(p["discovery"])
            p = base

        preset = (p.get("preset") or p.get("preset_name") or "").strip()
        if preset and preset in PRESETS:
            preset_payload = copy.deepcopy(PRESETS[preset])
            if isinstance(preset_payload, dict):
                preset_payload.update({k: v for k, v in p.items() if k not in {"preset", "preset_name"}})
                p = preset_payload

        # UI alias: mood -> valence
        if "mood_min" in p and "valence_min" not in p:
            p["valence_min"] = p.get("mood_min")
        if "mood_max" in p and "valence_max" not in p:
            p["valence_max"] = p.get("mood_max")
        if "dc_mood" in p and "dc_valence" not in p:
            p["dc_valence"] = p.get("dc_mood")

        # explicit user_input
        user_input: Dict[str, float] = {}
        if isinstance(p.get("user_input"), dict):
            for k, v in p["user_input"].items():
                try:
                    if v is None or v == "":
                        continue
                    user_input[str(k)] = float(v)
                except Exception:
                    continue

        # canonical ranges
        ranges_raw = p.get("ranges") or p.get("feature_ranges") or p.get("filters") or {}
        ranges: Dict[str, Tuple[Optional[float], Optional[float]]] = {}
        if isinstance(ranges_raw, dict):
            for f, v in ranges_raw.items():
                mn, mx = _clean_range_pair(v)
                if mn is None and mx is None:
                    continue
                ranges[str(f)] = (mn, mx)

        # fallback from flat form fields
        if not ranges:
            features = [
                "danceability",
                "energy",
                "valence",
                "tempo",
                "loudness",
                "instrumentalness",
                "acousticness",
                "speechiness",
                "liveness",
                "year",
            ]
            for f in features:
                mn_key = f"{f}_min"
                mx_key = f"{f}_max"
                if mn_key in p or mx_key in p:
                    try:
                        mn = p.get(mn_key, None)
                        mx = p.get(mx_key, None)
                        mn = None if mn is None or mn == "" else float(mn)
                        mx = None if mx is None or mx == "" else float(mx)
                        if mn is not None or mx is not None:
                            ranges[f] = (mn, mx)
                    except Exception:
                        continue

        # derive midpoint user_input from ranges when missing
        if not user_input:
            for f, (mn, mx) in ranges.items():
                if f == "year":
                    continue
                m = _midpoint(mn, mx)
                if m is not None:
                    user_input[f] = float(m)

        include_artists = _as_list_str(
            p.get("include_artists") or p.get("artists_include") or p.get("artists") or []
        )
        include_genres = _as_list_str(
            p.get("include_genres") or p.get("genres_include") or p.get("genres") or []
        )

        selected_regions = [
            str(x).strip().upper()
            for x in _as_list_str(p.get("region_isos") or p.get("selected_regions") or [])
            if str(x).strip()
        ]

        include_keywords = _as_list_str(
            p.get("include_keywords") or p.get("keywords_include") or p.get("keywords") or []
        )

        exclude_artists = _as_list_str(p.get("exclude_artists") or p.get("artists_exclude") or [])
        exclude_genres = _as_list_str(p.get("exclude_genres") or p.get("genres_exclude") or [])
        exclude_keywords = _as_list_str(p.get("exclude_keywords") or p.get("keywords_exclude") or [])

        include_mode = (p.get("include_mode") or "prefer").strip().lower()
        if include_mode not in {"must", "must_any", "prefer"}:
            include_mode = "prefer"

        allow_explicit = _as_bool(p.get("allow_explicit", 0), default=False)

        dontcare: Dict[str, bool] = {}
        if isinstance(p.get("dontcare"), dict):
            for f, flag in p["dontcare"].items():
                dontcare[str(f)] = _as_bool(flag, default=False)

        for f in [
            "danceability",
            "energy",
            "loudness",
            "valence",
            "tempo",
            "instrumentalness",
            "acousticness",
            "speechiness",
            "liveness",
            "year",
        ]:
            kdc = f"dc_{f}"
            if kdc in p and f not in dontcare:
                dontcare[f] = _as_bool(p.get(kdc), default=False)

        weight_overrides: Dict[str, float] = {}
        if isinstance(p.get("weight_overrides"), dict):
            for f, w in p["weight_overrides"].items():
                try:
                    weight_overrides[str(f)] = float(w)
                except Exception:
                    continue

        # Planner policy: always strict. No semantic widening circus.
        strict_semantics = True

        # lock_tempo only matters if tempo range exists
        lock_tempo = _as_bool(p.get("lock_tempo", True), default=True)
        if "tempo" not in ranges:
            lock_tempo = False

        pool_size = int(p.get("pool_size", 10000) or 10000)
        pool_size = max(2000, min(pool_size, 50000))

        popularity_tier = str(p.get("popularity_tier", "") or "").strip().lower()

        return PlannerRequest(
            user_input=user_input,
            ranges=ranges,
            selected_regions=selected_regions,
            include_artists=include_artists,
            include_genres=include_genres,
            include_keywords=include_keywords,
            include_mode=include_mode,
            allow_explicit=allow_explicit,
            exclude_artists=exclude_artists,
            exclude_genres=exclude_genres,
            exclude_keywords=exclude_keywords,
            dontcare=dontcare,
            weight_overrides=weight_overrides,
            strict_semantics=strict_semantics,
            lock_tempo=lock_tempo,
            pool_size=pool_size,
            popularity_tier=popularity_tier,
        )

    # ---------- pool building ----------
    def _build_master_pool(
        self,
        req: PlannerRequest,
        *,
        total_needed: int,
        random_state: int,
        exclude_track_ids: Set[str],
        by_hand: Optional[Set[str]] = None,
    ) -> pd.DataFrame:
        """
        by_hand: tracks taken whatever their genre, if they respect the limits.

        Build one global candidate pool for the whole slot.

        Logic:
          - strict pool first
          - if no regions are selected: bootstrap bridge genres from a small strict seed
          - build a wider fallback pool
          - merge strict-ranked pool first, then fallback-ranked pool
        """
        strict_universe_idx = self.rec.build_universe_indices(
            selected_regions=req.selected_regions,
            include_artists=req.include_artists,
            include_genres=req.include_genres,
            exclude_artists=req.exclude_artists,
            exclude_genres=req.exclude_genres,
            popularity_tier=req.popularity_tier,
        )

        target_pool_size = max(int(total_needed) * 4, req.pool_size, 2000)
        target_pool_size = min(target_pool_size, 50000)

        strict_pool = self.rec.build_pool(
            tracks_needed=int(total_needed) + len(exclude_track_ids),
            user_input=req.user_input,
            universe_idx=strict_universe_idx,
            pool_size=target_pool_size,
            allow_explicit=req.allow_explicit,
            exclude_track_ids=exclude_track_ids,
            shuffle_within_top=True,
            random_state=int(random_state),
            dontcare=req.dontcare,
            weight_overrides=req.weight_overrides,
            ranges=req.ranges,
            lock_tempo=req.lock_tempo,
            popularity_tier=req.popularity_tier,
            popularity_genres=req.include_genres,
            selected_regions=req.selected_regions,
            manual_genres=req.include_genres,
        )

        if strict_pool is None or strict_pool.empty or "_row_idx" not in strict_pool.columns:
            return pd.DataFrame()

        strict_pool_idx = strict_pool["_row_idx"].to_numpy()

        strict_ranked = self.rec.recommend_from_pool(
            user_input=req.user_input,
            ranges=req.ranges,
            pool_idx=strict_pool_idx,
            k=min(len(strict_pool_idx), target_pool_size),
            max_per_artist=999999,
            exclude_track_ids=set(exclude_track_ids),
            allow_explicit=req.allow_explicit,
            shuffle_within_top=False,
            random_state=int(random_state),
            weight_overrides=req.weight_overrides,
            dontcare=req.dontcare,
            include_artists=req.include_artists,
            include_genres=req.include_genres,
            include_mode=req.include_mode,
            exclude_artists=req.exclude_artists,
            exclude_genres=req.exclude_genres,
            include_keywords=req.include_keywords,
            exclude_keywords=req.exclude_keywords,
        )

        if strict_ranked is None:
            strict_ranked = pd.DataFrame()

        bridge_genres_seed: List[str] = []

        if (not req.selected_regions) and (strict_ranked is not None) and (not strict_ranked.empty):
            seed_k = min(30, max(10, total_needed // 10))
            seed_k = min(seed_k, len(strict_ranked))
            seed_df = strict_ranked.head(seed_k).copy()

            bridge_genres_seed = _bridge_genres_from_results(
                seed_df,
                exclude_genres=req.exclude_genres,
                already_included_genres=req.include_genres,
                top_n=25,
            )

        if req.selected_regions:
            wide_artists = []
            wide_genres = []
        else:
            wide_artists = req.include_artists
            wide_genres = []
            seen_wide = set()

            for g in (req.include_genres + bridge_genres_seed):
                gs = str(g).strip()
                gl = gs.lower()
                if gs and gl not in seen_wide:
                    seen_wide.add(gl)
                    wide_genres.append(gs)

        wide_universe_idx = self.rec.build_universe_indices(
            selected_regions=req.selected_regions,
            include_artists=wide_artists,
            include_genres=wide_genres,
            exclude_artists=req.exclude_artists,
            exclude_genres=req.exclude_genres,
            popularity_tier=req.popularity_tier,
        )

        wide_pool = self.rec.build_pool(
            tracks_needed=int(total_needed) + len(exclude_track_ids),
            user_input=req.user_input,
            universe_idx=wide_universe_idx,
            pool_size=target_pool_size,
            allow_explicit=req.allow_explicit,
            exclude_track_ids=exclude_track_ids,
            shuffle_within_top=True,
            random_state=int(random_state) + 1,
            dontcare=req.dontcare,
            weight_overrides=req.weight_overrides,
            ranges=req.ranges,
            lock_tempo=req.lock_tempo,
            popularity_tier="",
            popularity_genres=[],
            selected_regions=req.selected_regions,
            manual_genres=req.include_genres,
        )

        if wide_pool is None or wide_pool.empty or "_row_idx" not in wide_pool.columns:
            pool2 = strict_ranked.copy()
        else:
            wide_pool_idx = wide_pool["_row_idx"].to_numpy()

            wide_ranked = self.rec.recommend_from_pool(
                user_input=req.user_input,
                ranges=req.ranges,
                pool_idx=wide_pool_idx,
                k=min(len(wide_pool_idx), target_pool_size),
                max_per_artist=999999,
                exclude_track_ids=set(exclude_track_ids),
                allow_explicit=req.allow_explicit,
                shuffle_within_top=False,
                random_state=int(random_state) + 1,
                weight_overrides=req.weight_overrides,
                dontcare=req.dontcare,
                include_artists=req.include_artists,
                include_genres=req.include_genres,
                include_mode="prefer",
                exclude_artists=req.exclude_artists,
                exclude_genres=req.exclude_genres,
                include_keywords=req.include_keywords,
                exclude_keywords=req.exclude_keywords,
            )

            if wide_ranked is None:
                wide_ranked = pd.DataFrame()

            pool2 = pd.concat([strict_ranked, wide_ranked], ignore_index=True)

        if pool2 is None or pool2.empty:
            return pd.DataFrame()

        if "track_id" in pool2.columns:
            pool2 = pool2.drop_duplicates(subset=["track_id"], keep="first").copy()

        if "popularity" in pool2.columns:
            pool2["popularity"] = pd.to_numeric(pool2["popularity"], errors="coerce").fillna(0.0)
        else:
            pool2["popularity"] = 0.0

        if "match" in pool2.columns:
            pool2["match"] = pd.to_numeric(pool2["match"], errors="coerce").fillna(0.0)
        else:
            pool2["match"] = 0.0

        # What was asked comes first, then what comes closest to it. A chosen genre
        # weighs more than a limit: widened limits are used before other genres.
        #   0 everything asked for      1 only the popularity differs
        #   2 right genre, wider limits 3 right limits, other genre    4 the rest
        rows = [p["_row_idx"].to_numpy(dtype=np.int64)
                for p in (strict_pool, wide_pool) if p is not None and "_row_idx" in p.columns]
        in_range = self.rec._filter_by_ranges(np.unique(np.concatenate(rows)), self.rec._normalize_ranges(req.ranges))
        track_ids = self.rec.df["track_id"]
        allowed = self.rec.drop_artists_outside(np.unique(np.concatenate(rows)), req.include_artists, req.ranges)
        pool2 = pool2[pool2["track_id"].isin(track_ids.iloc[allowed])]
        ranged = pool2["track_id"].isin(track_ids.iloc[in_range])
        asked = pool2["track_id"].isin(track_ids.iloc[rows[0]])
        right_genre = pool2["track_id"].isin(track_ids.iloc[strict_universe_idx])
        pool2["level"] = np.select([ranged & asked, ranged & right_genre, right_genre, ranged], [0, 1, 2, 3], 4)
        hand = self._by_hand_rows(req, by_hand, exclude_track_ids)
        if hand.size:
            chosen = self.rec.recommend_from_pool(user_input=req.user_input, ranges=req.ranges, pool_idx=hand, k=len(hand), max_per_artist=999999,
                                                  allow_explicit=req.allow_explicit, shuffle_within_top=False, dontcare=req.dontcare)
            chosen["level"] = 0
            pool2 = pd.concat([chosen, pool2[~pool2["track_id"].isin(chosen["track_id"])]], ignore_index=True)
        pool2 = pool2.sort_values(["level", "match", "popularity"], ascending=[True, False, False]).reset_index(drop=True)
        return pool2

    def _any_genre(self, req: PlannerRequest, favorites: Set[str]) -> Set[str]:
        """The favourites for which the genre does not count: genres belong to the artist,
        not to the song. Artists and words excluded from the slot still do."""
        if not favorites:
            return set()
        rows = self.rec._apply_exclusions(self.rec.rows_of_tracks(frozenset(favorites)), exclude_artists=req.exclude_artists)
        text, words = self.rec._kw_blob.iloc[rows], [w.lower() for w in req.exclude_keywords]
        return {t for t, blob in zip(self.rec.df["track_id"].iloc[rows], text) if not any(w in blob for w in words)}

    def _by_hand_rows(self, req: PlannerRequest, by_hand: Optional[Set[str]], exclude_track_ids: Set[str]) -> np.ndarray:
        wanted = frozenset(by_hand or ()) - set(exclude_track_ids)
        rows = self.rec.rows_of_tracks(wanted) if wanted else np.array([], dtype=np.int64)
        rows = self.rec._filter_explicit_indices(rows, allow_explicit=req.allow_explicit)
        return self.rec._filter_by_ranges(rows, self.rec._normalize_ranges(req.ranges))

    def _split_popularity_buckets(self, pool_df: pd.DataFrame) -> Dict[str, pd.DataFrame]:
        """
        Split the master pool into ranked popularity buckets.
        """
        if pool_df is None or pool_df.empty:
            return {
                "top_seed": pd.DataFrame(),
                "mid_high": pd.DataFrame(),
                "mid": pd.DataFrame(),
                "deep": pd.DataFrame(),
            }

        df = pool_df.copy()
        df["popularity"] = pd.to_numeric(df.get("popularity", 0), errors="coerce").fillna(0.0)

        # Keep match first, popularity second.
        if "plays" in df.columns:
            df = df.sort_values(["plays", "match", "popularity"], ascending=[True, False, False]).reset_index(drop=True)
        else:
            df = df.sort_values(["match", "popularity"], ascending=[False, False]).reset_index(drop=True)

        n = len(df)
        if n <= 4:
            return {
                "top_seed": df.iloc[:1].copy(),
                "mid_high": df.iloc[1:2].copy(),
                "mid": df.iloc[2:3].copy(),
                "deep": df.iloc[3:].copy(),
            }

        b1 = max(1, int(n * 0.15))
        b2 = max(b1 + 1, int(n * 0.40))
        b3 = max(b2 + 1, int(n * 0.70))

        return {
            "top_seed": df.iloc[:b1].copy(),
            "mid_high": df.iloc[b1:b2].copy(),
            "mid": df.iloc[b2:b3].copy(),
            "deep": df.iloc[b3:].copy(),
        }

    def _bucket_quota_for_k(self, k: int) -> List[Tuple[str, int]]:
        """
        Quotas sum to k. Scaled from 10/15/15/10 for k=50.
        """
        k = int(max(1, k))
        ratios = [
            ("top_seed", 0.20),
            ("mid_high", 0.30),
            ("mid", 0.30),
            ("deep", 0.20),
        ]

        quotas: List[Tuple[str, int]] = []
        running = 0
        for i, (name, r) in enumerate(ratios):
            if i < len(ratios) - 1:
                q = int(round(k * r))
                quotas.append((name, q))
                running += q
            else:
                quotas.append((name, max(0, k - running)))

        # tiny correction in case rounding overshoots
        total = sum(q for _, q in quotas)
        if total > k:
            extra = total - k
            fixed: List[Tuple[str, int]] = []
            for name, q in reversed(quotas):
                if extra > 0 and q > 0:
                    dec = min(extra, q)
                    q -= dec
                    extra -= dec
                fixed.append((name, q))
            quotas = list(reversed(fixed))

        return quotas


    def _snake_day_order(self, day_isos: List[str]) -> List[str]:
        day_isos = [str(d).strip() for d in (day_isos or []) if str(d).strip()]
        if len(day_isos) <= 2:
            return day_isos

        out: List[str] = []
        left = 0
        right = len(day_isos) - 1

        while left <= right:
            out.append(day_isos[left])
            left += 1
            if left <= right:
                out.append(day_isos[right])
                right -= 1

        return out



    def _distribute_pool_across_days(
        self,
        pool_df: pd.DataFrame,
        *,
        day_isos: List[str],
        k: int,
        max_per_artist: int,
        flow: str = "rise",
        minutes: Optional[int] = None,
        exclude_by_day: Optional[Dict[str, Set[str]]] = None,
    ) -> Dict[str, List[Dict[str, Any]]]:
        """
        flow: playing order inside the slot (see flow.py).
        minutes: stop as soon as a day has this much music.
        exclude_by_day: tracks already playing that day in other slots.

        Distribute one master pool across all slot days.
        No track reuse inside the slot plan.
        Popularity buckets are spread across days in snake / seeded order.
        """
        day_isos = [str(d).strip() for d in (day_isos or []) if str(d).strip()]
        day_isos = sorted(dict.fromkeys(day_isos))

        if pool_df is None or pool_df.empty:
            return {d: [] for d in day_isos}

        # The rest of the pool only fills what is still missing, in pass 2
        first = pool_df[pool_df["level"] == 0] if "level" in pool_df.columns else pool_df
        # A drawn pool is already in the right order: no quota for each popularity
        buckets = {} if "luck" in pool_df.columns else self._split_popularity_buckets(first)
        bucket_order = self._bucket_quota_for_k(k)

        excluded = exclude_by_day or {}
        used_track_ids: Set[str] = set()
        playlists_by_day: Dict[str, List[Dict[str, Any]]] = {d: [] for d in day_isos}
        artist_counts_by_day: Dict[str, Dict[str, int]] = {d: {} for d in day_isos}

        snake_days = self._snake_day_order(day_isos)

        def rows_of(df: pd.DataFrame) -> List[Dict[str, Any]]:
            rows = df.to_dict("records")
            for row in rows:
                row["_tid"] = str(row.get("track_id", "") or "").strip()
                row["_artist"] = str(row.get("artists", "") or "").strip().lower()
            return rows

        def can_take(day_iso: str, row: Dict[str, Any]) -> bool:
            return (bool(row["_tid"])
                    and row["_tid"] not in used_track_ids
                    and row["_tid"] not in excluded.get(day_iso, ())
                    and artist_counts_by_day[day_iso].get(row["_artist"], 0) < int(max_per_artist))

        def take_row(day_iso: str, row: Dict[str, Any]) -> None:
            playlists_by_day[day_iso].append(row)
            used_track_ids.add(row["_tid"])
            counts = artist_counts_by_day[day_iso]
            counts[row["_artist"]] = counts.get(row["_artist"], 0) + 1

        def take_next(day_iso: str, rows: List[Dict[str, Any]], cursors: Dict[str, int]) -> bool:
            """First suitable row. One refused for a day stays refused: never look back."""
            for i in range(cursors.get(day_iso, 0), len(rows)):
                if can_take(day_iso, rows[i]):
                    take_row(day_iso, rows[i])
                    cursors[day_iso] = i + 1
                    return True
            cursors[day_iso] = len(rows)
            return False

        # pass 1: seeded bucket distribution across days
        for bucket_name, quota in bucket_order:
            bucket_rows = rows_of(buckets.get(bucket_name, pd.DataFrame()))
            cursors: Dict[str, int] = {}
            for round_idx in range(quota if bucket_rows else 0):
                for day_iso in (snake_days if round_idx % 2 == 0 else reversed(snake_days)):
                    if len(playlists_by_day[day_iso]) < int(k):
                        take_next(day_iso, bucket_rows, cursors)

        # pass 2: fill remaining gaps from whole pool, also in snake order
        all_rows, cursors = rows_of(pool_df), {}
        waiting = [d for d in snake_days if len(playlists_by_day[d]) < int(k)]
        while waiting:
            waiting = [d for d in waiting if take_next(d, all_rows, cursors) and len(playlists_by_day[d]) < int(k)]

        out: Dict[str, List[Dict[str, Any]]] = {}
        for day_iso in day_isos:
            day_df = pd.DataFrame(playlists_by_day[day_iso])
            if minutes and not day_df.empty:
                # Enough music to cover the slot, by the real length of the tracks
                played = day_df["track_id"].map(self._minutes).cumsum()
                day_df = day_df.iloc[:int((played < minutes).sum()) + 1]
            out[day_iso] = _df_to_tracks_payload(order_playlist(day_df, flow), self._minutes)

        return out

    # ---------- Italian share ----------

    @cached_property
    def _italian_rows(self) -> np.ndarray:
        return np.asarray(self.rec.store.get_row_indices_by_genres(ITALIAN_GENRES), dtype=np.int64)

    def _italian_pool(
        self,
        req: PlannerRequest,
        exclude_track_ids: Set[str],
        exclude_by_day: Optional[Dict[str, Set[str]]],
        plays: Counter,
        variation: Optional[int] = None,
        starred: Optional[Set[str]] = None,
        by_hand: Optional[Set[str]] = None,
    ) -> pd.DataFrame:
        """Italian tracks for this slot: inside the limits first, then the closest ones."""
        df = self.rec.df
        rows = self.rec._filter_explicit_indices(self._italian_rows, allow_explicit=req.allow_explicit)
        rows = self.rec._apply_exclusions(rows, exclude_artists=req.exclude_artists, exclude_genres=req.exclude_genres)
        if req.exclude_keywords and len(rows):
            text = self.rec._kw_blob.iloc[rows]
            bad = np.logical_or.reduce([text.str.contains(w.lower(), regex=False).to_numpy() for w in req.exclude_keywords])
            rows = rows[~bad]
        rows = np.union1d(rows, np.intersect1d(self._by_hand_rows(req, by_hand, exclude_track_ids), self._italian_rows))
        rows, excess = closest_first(df, rows, self.rec._normalize_ranges(req.ranges))

        pool = df.iloc[rows].copy()
        pool["track_genre"] = [", ".join(g[:2]) for g in pool["genres_list"]]
        pool["artists"] = pool["artists"].map(normalize_artists_field)
        pool["match"] = (100 - 200 * excess).round(1)
        pool["bpm"] = pd.to_numeric(pool["tempo"], errors="coerce").round()  # as the other pools: the order needs it
        pool["plays"] = pool["track_id"].map(plays).fillna(0)
        pool["step"] = np.ceil(excess / 0.05)  # equally close, within 5 points
        pool.loc[(pool["step"] == 0) & pool["track_id"].isin(starred or set()), "plays"] = -1
        pool = pool[~pool["track_id"].isin(exclude_track_ids)]
        pool["luck"] = -pool["popularity"].astype(float)
        if variation is not None:
            inside = pool["step"] == 0
            pool.loc[inside, "luck"] = _draw(pool.loc[inside, "popularity"], variation + 1)
        return pool.sort_values(["step", "plays", "luck"], kind="stable").reset_index(drop=True)

    def _distribute_with_italian_share(
        self,
        pool_df: pd.DataFrame,
        italian_df: pd.DataFrame,
        *,
        share: float,
        classic_share: float = 0.0,
        day_isos: List[str],
        k: int,
        max_per_artist: int,
        flow: str,
        minutes: Optional[int],
        exclude_by_day: Optional[Dict[str, Set[str]]],
    ) -> Dict[str, List[Dict[str, Any]]]:
        """One track per day at a time, Italian or not, so that every day keeps the
        share and gets tracks of the same quality. No track is used twice in the slot.

        classic_share: part of the Italian tracks that must come from CLASSIC_YEARS."""
        italian_ids = set(self.rec.df["track_id"].iloc[self._italian_rows])
        other = pool_df if pool_df is None or pool_df.empty else pool_df[~pool_df["track_id"].isin(italian_ids)]
        old = italian_df["year"].between(*CLASSIC_YEARS) if classic_share else pd.Series(False, index=italian_df.index)
        frames = {"classic": italian_df[old], "it": italian_df[~old], "other": other}
        sources = {name: [] if df is None or df.empty else df.to_dict("records") for name, df in frames.items()}
        excluded = exclude_by_day or {}
        used: Set[str] = set()
        days = {d: {"tracks": [], "it": 0, "classic": 0, "minutes": 0.0, "artists": Counter(), "at": dict.fromkeys(sources, 0)} for d in day_isos}

        def take(day_iso: str, name: str) -> bool:
            day, rows = days[day_iso], sources[name]
            for i in range(day["at"][name], len(rows)):
                row = rows[i]
                tid, artist = str(row["track_id"]), str(row["artists"]).strip().lower()
                if tid in used or tid in excluded.get(day_iso, ()) or day["artists"][artist] >= max_per_artist:
                    continue
                used.add(tid)
                day["artists"][artist] += 1
                day["tracks"].append(row)
                day["minutes"] += float(self._minutes.get(tid, TYPICAL_MINUTES))
                day["it"] += name != "other"
                day["classic"] += name == "classic"
                day["at"][name] = i + 1
                return True
            day["at"][name] = len(rows)
            return False

        def is_open(day_iso: str) -> bool:
            day = days[day_iso]
            return day["minutes"] < minutes if minutes else len(day["tracks"]) < k

        waiting = self._snake_day_order(day_isos)
        while waiting:
            still = []
            for day_iso in waiting:
                day = days[day_iso]
                italian_next = day["it"] < share * (len(day["tracks"]) + 1) - 0.5 + 1e-9
                classic_next = day["classic"] < classic_share * (day["it"] + 1) - 0.5 + 1e-9
                italian = ["classic", "it"] if classic_next else ["it", "classic"]
                order = italian + ["other"] if italian_next else ["other"] + italian
                if is_open(day_iso) and any(take(day_iso, name) for name in order) and is_open(day_iso):
                    still.append(day_iso)
            waiting = still

        out: Dict[str, List[Dict[str, Any]]] = {}
        for day_iso in day_isos:
            tracks = _df_to_tracks_payload(order_playlist(pd.DataFrame(days[day_iso]["tracks"]), flow), self._minutes)
            for track in tracks:
                track["italian"] = track["track_id"] in italian_ids
            out[day_iso] = tracks
        return out

    @cached_property
    def _minutes(self) -> pd.Series:
        """Length of each track, in minutes."""
        df = self.rec.df
        ms = df["duration_ms"] if "duration_ms" in df.columns else pd.Series(0, index=df.index)
        minutes = pd.to_numeric(ms, errors="coerce").fillna(0) / 60000
        typical = minutes[minutes > 0].median() if (minutes > 0).any() else TYPICAL_MINUTES
        return minutes.where(minutes > 0, typical).set_axis(df["track_id"])

    def get_candidates_for_discovery_payload(
        self,
        *,
        discovery_payload: Dict[str, Any],
        day_iso: str,
        k: int = 100,
        exclude_track_ids_global: Optional[Set[str]] = None,
        seed: int = 42,
        slot_id: str = "slot",
        by_hand: Optional[Set[str]] = None,
        favorites: Optional[Set[str]] = None,
    ) -> Dict[str, Any]:
        """
        k: how many tracks the pool is prepared for, not how many are returned.

        Returns a candidate list for one selected slot/day, without distributing
        tracks across multiple days.

        Output:
          {
            "tracks": [...],
            "report": {...}
          }
        """
        exclude_track_ids_global = exclude_track_ids_global or set()

        req = self._parse_discovery_payload(discovery_payload)

        total_needed = int(k)
        rs = _stable_int_seed(str(seed), slot_id, str(day_iso), "candidates")
        by_hand = set(by_hand or ()) | self._any_genre(req, set(favorites or ()))

        master_pool = self._build_master_pool(
            req,
            total_needed=total_needed,
            random_state=rs,
            exclude_track_ids=exclude_track_ids_global,
            by_hand=by_hand,
        )

        if master_pool is None or master_pool.empty:
            return {
                "tracks": [],
                "report": {
                    "day": str(day_iso),
                    "slot_id": str(slot_id),
                    "k": int(k),
                    "candidate_pool_size": 0,
                    "reason": "empty_master_pool",
                },
            }

        # All those that respect limits and genres, best match first: the page searches in them
        candidate_df = master_pool[master_pool["level"].isin([0, 1])].sort_values("match", ascending=False, kind="stable")
        tracks = _df_to_tracks_payload(candidate_df, self._minutes)

        report: Dict[str, Any] = {
            "day": str(day_iso),
            "slot_id": str(slot_id),
            "k": int(k),
            "candidate_pool_size": int(len(candidate_df)),
            "master_pool_size": int(len(master_pool)),
            "strict_semantics": bool(req.strict_semantics),
            "lock_tempo": bool(req.lock_tempo),
            "include_mode": req.include_mode,
            "popularity_tier": req.popularity_tier,
            "include_artists": req.include_artists,
            "include_genres": req.include_genres,
            "selected_regions": req.selected_regions,
            "exclude_artists": req.exclude_artists,
            "exclude_genres": req.exclude_genres,
            "exclude_keywords": req.exclude_keywords,
            "ranges": req.ranges,
        }

        return {
            "tracks": tracks,
            "report": report,
        }

    # ---------- public generation ----------

    def generate_for_discovery_payload(
        self,
        *,
        discovery_payload: Dict[str, Any],
        day_isos: List[str],
        k: int = 50,
        max_per_artist: int = 2,
        cooldown_days: int = 2,
        exclude_track_ids_global: Optional[Set[str]] = None,
        seed: int = 42,
        slot_id: str = "slot",
        minutes: Optional[int] = None,
        exclude_by_day: Optional[Dict[str, Set[str]]] = None,
        recent: Optional[Set[str]] = None,
        favorites: Optional[Set[str]] = None,
        by_hand: Optional[Set[str]] = None,
        variation: Optional[int] = None,
    ) -> Dict[str, Any]:
        """
        Generate playlists for multiple days for a single slot.

        recent: tracks of the plan being replaced, used only when the others are over.
        by_hand: tracks put in this slot by the user, first of all if they respect the limits.
        favorites: first of all where they respect the limits, whatever their genre, unless the plan
        already plays them in another slot.
        variation: another number, other tracks. None: always the same, best match first.

        New behavior:
          - build ONE global master pool
          - total_needed = len(day_isos) * k
          - distribute across days using popularity buckets
          - no reuse of tracks inside this slot generation
        """
        exclude_track_ids_global = set(exclude_track_ids_global or set())
        day_isos = [str(d).strip() for d in (day_isos or []) if str(d).strip()]
        day_isos = sorted(dict.fromkeys(day_isos))

        req = self._parse_discovery_payload(discovery_payload)

        # Tracks of other slots can sit in this pool too: ask for as many more
        busy = set().union(recent or (), *(exclude_by_day or {}).values())
        total_needed = len(day_isos) * int(k)
        rs = _stable_int_seed(str(seed), slot_id, "master_pool")

        plays = Counter(t for ids in (exclude_by_day or {}).values() for t in ids)
        fresh = set(favorites or ()) - set(plays)
        starred = fresh | set(by_hand or ())
        by_hand = set(by_hand or ()) | self._any_genre(req, fresh)

        master_pool = self._build_master_pool(
            req,
            total_needed=total_needed + len(busy),
            random_state=rs,
            exclude_track_ids=exclude_track_ids_global,
            by_hand=by_hand,
        )

        # Within a level, tracks that never play in the other slots of the plan come first,
        # then they are drawn. Outside the limits (2 and 4) the closest still come first.
        # Levels 0 and 1 differ only in popularity: a new track of level 1 beats one already
        # heard, unless few people know it.
        plays.update(recent or ())
        if master_pool is not None and not master_pool.empty:
            master_pool["plays"] = master_pool["track_id"].map(plays).fillna(0)
            familiar = (master_pool["level"] == 0) | ((master_pool["level"] == 1) & (master_pool["popularity"] >= FAMILIAR))
            master_pool["block"] = master_pool["level"].where(~familiar, 0)
            wanted = master_pool["level"].isin([0, 1]) & master_pool["track_id"].isin(starred)
            master_pool.loc[wanted, ["block", "plays"]] = -1
            keys = ["block", "plays", "level"]
            if variation is not None:
                inside = master_pool["level"].isin([0, 1, 3])
                master_pool["luck"] = -master_pool["match"].astype(float)
                master_pool.loc[inside, "luck"] = _draw(master_pool.loc[inside, "popularity"], variation)
                keys.append("luck")
            master_pool = master_pool.sort_values(keys, kind="stable").reset_index(drop=True)

        preset = PRESETS.get(str(discovery_payload.get("preset") or discovery_payload.get("preset_name") or "").strip())
        flow = normalize_flow(discovery_payload.get("flow"), preset)
        share = parse_share(discovery_payload.get("italian_share"))
        classic = parse_share(discovery_payload.get("italian_classic_share"))
        if share:
            playlists_by_day = self._distribute_with_italian_share(
                master_pool,
                self._italian_pool(req, exclude_track_ids_global, exclude_by_day, plays, variation, starred, by_hand),
                share=share,
                classic_share=classic,
                day_isos=day_isos,
                k=int(k),
                max_per_artist=int(max_per_artist),
                flow=flow,
                minutes=minutes,
                exclude_by_day=exclude_by_day,
            )
        else:
            playlists_by_day = self._distribute_pool_across_days(
                master_pool,
                day_isos=day_isos,
                k=int(k),
                max_per_artist=int(max_per_artist),
                flow=flow,
                minutes=minutes,
                exclude_by_day=exclude_by_day,
            )

        report: Dict[str, Any] = {
            "k": int(k),
            "flow": flow,
            "italian_share": share or None,
            "italian_classic_share": (share and classic) or None,
            "max_per_artist": int(max_per_artist),
            "cooldown_days": int(cooldown_days),  # kept for compatibility; not active in slot-global mode
            "strict_semantics": bool(req.strict_semantics),
            "lock_tempo": bool(req.lock_tempo),
            "include_mode": req.include_mode,
            "popularity_tier": req.popularity_tier,
            "days": day_isos,
            "num_days": int(len(day_isos)),
            "tracks_per_day": int(k),
            "total_needed": int(total_needed),
            "master_pool_size": int(len(master_pool)) if master_pool is not None else 0,
            "include_artists": req.include_artists,
            "include_genres": req.include_genres,
            "selected_regions": req.selected_regions,
            "exclude_artists": req.exclude_artists,
            "exclude_genres": req.exclude_genres,
            "exclude_keywords": req.exclude_keywords,
            "ranges": req.ranges,
        }

        return {
            "playlistsByDay": playlists_by_day,
            "report": report,
        }

    def generate_for_preset_occurrences(
        self,
        preset_name: str,
        *,
        day_isos: List[str],
        k: int = 50,
        max_per_artist: int = 2,
        cooldown_days: int = 2,
        exclude_track_ids_global: Optional[Set[str]] = None,
        seed: int = 42,
        slot_id: str = "slot",
    ) -> Dict[str, Any]:
        preset_name = (preset_name or "").strip()
        if preset_name not in PRESETS:
            return {
                "playlistsByDay": {},
                "report": {"error": "invalid_preset", "preset": preset_name},
            }

        payload = copy.deepcopy(PRESETS[preset_name])
        if not isinstance(payload, dict):
            payload = {"preset": preset_name}

        payload.setdefault("preset", preset_name)

        return self.generate_for_discovery_payload(
            discovery_payload=payload,
            day_isos=day_isos,
            k=k,
            max_per_artist=max_per_artist,
            cooldown_days=cooldown_days,
            exclude_track_ids_global=exclude_track_ids_global,
            seed=seed,
            slot_id=slot_id,
        )

    # ---------- one-shot plan preparation ----------

    def prepare_plan(
        self,
        *,
        discovery_payload: Dict[str, Any],
        rule: Dict[str, Any],
        k: int = 50,
        max_per_artist: int = 2,
        cooldown_days: int = 2,
        window_start_iso: Optional[str] = None,
        exclude_by_day: Optional[Dict[str, Set[str]]] = None,
        exclude_track_ids_global: Optional[Set[str]] = None,
        recent: Optional[Set[str]] = None,
        favorites: Optional[Set[str]] = None,
        by_hand: Optional[Set[str]] = None,
        variation: Optional[int] = None,
    ) -> Dict[str, Any]:
        """
        recent, favorites, variation: see generate_for_discovery_payload.
        exclude_by_day: {"YYYY-MM-DD": track ids of the other slots of that day}

        Build a complete planner slot package for the frontend.

        Returns:
          {
            startDateISO,
            slots: {
              rule_id: {
                ...slot metadata...,
                playlistsByDay,
                report
              }
            },
            report
          }
        """

        START_DAY = "10:00"
        END_DAY = "24:00"
        STEP_MIN = 30

        def _time_to_min(t: str) -> int:
            hh, mm = t.split(":")
            return int(hh) * 60 + int(mm)

        def _clamp_step(m: int) -> int:
            return int(round(m / STEP_MIN) * STEP_MIN)

        def _monday_of(d: date) -> date:
            return d - timedelta(days=d.weekday())

        if window_start_iso:
            try:
                window_start = _dayiso_to_date(window_start_iso)
            except Exception:
                window_start = _monday_of(date.today())
        else:
            window_start = _monday_of(date.today())

        startDateISO = window_start.isoformat()

        start_min = _time_to_min(START_DAY)
        end_min = _time_to_min(END_DAY)
        rows = max(0, int((end_min - start_min) / STEP_MIN))

        name = str(rule.get("name") or "Slot").strip() or "Slot"
        color = str(rule.get("color") or "#FFD403").strip() or "#FFD403"
        slot_start = str(rule.get("start") or "10:00").strip() or "10:00"
        slot_end = str(rule.get("end") or "11:00").strip() or "11:00"
        if slot_end == "00:00":
            slot_end = END_DAY  # a time field writes midnight like this


        computed_k = _compute_k_from_slot_duration(
        slot_start,
        slot_end,
        k_min=5,
        k_max=MAX_TRACKS_PER_SLOT,
        )
        slot_minutes = _time_to_min(slot_end) - _time_to_min(slot_start)

        weeks = int(rule.get("weeks", 2) or 2)
        weeks = max(1, min(weeks, 4))  # what the calendar shows

        weekdays = _normalize_weekdays(rule.get("weekdays") or DEFAULT_WEEKDAYS)

        day_isos = _compute_day_isos(window_start, weeks, weekdays, cols=7 * weeks)

        # stable fingerprint
        disc_fingerprint = hashlib.sha256(
            json.dumps(discovery_payload, sort_keys=True, ensure_ascii=False, default=str).encode("utf-8")
        ).hexdigest()[:10]

        rule_id = (
            f"r_{slot_start.replace(':', '')}_{slot_end.replace(':', '')}"
            f"_w{weeks}_d{''.join(map(str, weekdays))}_{disc_fingerprint}"
        )

        gen = self.generate_for_discovery_payload(
            discovery_payload=discovery_payload,
            day_isos=day_isos,
            k=int(computed_k),
            max_per_artist=int(max_per_artist),
            cooldown_days=int(cooldown_days),
            exclude_track_ids_global=exclude_track_ids_global,
            minutes=slot_minutes if slot_minutes > 0 else None,
            exclude_by_day=exclude_by_day,
            recent=recent,
            favorites=favorites,
            by_hand=by_hand,
            variation=variation,
            seed=_stable_int_seed("plan", rule_id, startDateISO),
            slot_id=rule_id,
        )

        playlistsByDay = gen.get("playlistsByDay", {}) or {}
        report = gen.get("report", {}) or {}

        # optional grid-like placement logic kept local for parity with current planner math
        a = _clamp_step(_time_to_min(slot_start))
        b = _clamp_step(_time_to_min(slot_end))
        a = max(start_min, min(a, end_min))
        b = max(start_min, min(b, end_min))

        # We do not return grid/rows/cols because the current frontend rebuilds them locally.
        # But the math is kept here for future expansion and sanity.
        _ = rows
        if b <= a:
            report["warning"] = "slot_end_not_after_slot_start"

        slot_payload = {
            "id": rule_id,
            "name": name,
            "color": color,
            "start": slot_start,
            "end": slot_end,
            "weeks": weeks,
            "weekdays": weekdays,
            "k": int(computed_k),
            "flow": report.get("flow"),
            "max_per_artist": int(max_per_artist),
            "cooldown_days": int(cooldown_days),
            "discovery": discovery_payload,
            "playlistsByDay": playlistsByDay,
            "report": report,
        }

        return {
            "startDateISO": startDateISO,
            "slots": {rule_id: slot_payload},
            "report": report,
        }