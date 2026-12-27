# app/services/genre_rules.py
"""The genres the user adds to the calendar slots, or takes away from them.

calendar.py holds the starting lists. The choices made in the Planner are kept in
data/genre_rules.json and applied on top. A choice for one slot beats one for all."""
from __future__ import annotations

import json
import os
import threading
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set

import numpy as np

ALL = "*"
ACTIONS = ("add", "exclude", "allow")  # allow: no longer one of those never wanted, without asking for it
OPPOSITES = {"add": ("exclude",), "allow": ("exclude",), "exclude": ("add", "allow")}
KNOWN = 50  # popularity from which a track left out is worth showing


def slot_key(rule: Dict[str, Any]) -> str:
    """The same as slotKey in planner.js."""
    return f"{rule['name']}|{rule['start']}|{''.join(str(d) for d in rule['weekdays'])}"


def _split(value: Any) -> List[str]:
    return [x.strip().lower() for x in str(value or "").split(",") if x.strip()]


class GenreRules:
    def __init__(self, path: Path):
        self.path = Path(path)
        self._lock = threading.Lock()
        self._stamp: Optional[int] = None
        # {"add" | "exclude": {scope: [genres]}}
        self._rules: Dict[str, Dict[str, List[str]]] = {a: {} for a in ACTIONS}
        self._read()

    def _read(self) -> None:
        """Takes the file again if somebody else wrote it, so that no choice is lost."""
        try:
            stamp = self.path.stat().st_mtime_ns
            if stamp == self._stamp:
                return
            saved = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return
        self._stamp = stamp
        if isinstance(saved, dict):
            self._rules = {a: dict(saved.get(a) or {}) for a in ACTIONS}

    @staticmethod
    def _clean(value: str) -> str:
        return value.strip().lower()

    def choose(self, action: str, genre: str, scope: str = ALL) -> None:
        """The last choice wins: it cancels the opposite one, everywhere if it is for all."""
        genre = self._clean(genre)
        if action not in ACTIONS or not genre or "," in genre:
            raise ValueError("Scelta non valida.")
        with self._lock:
            self._read()
            for opposite in OPPOSITES[action]:
                for s in list(self._rules[opposite]) if scope == ALL else [scope]:
                    self._drop(opposite, genre, s)
            mine = self._rules[action].setdefault(scope, [])
            if genre not in mine:
                mine.append(genre)
            self._save()

    def undo(self, action: str, genre: str, scope: str = ALL) -> None:
        with self._lock:
            self._read()
            self._drop(action, self._clean(genre), scope)
            self._save()

    def _drop(self, action: str, genre: str, scope: str) -> None:
        left = [g for g in self._rules[action].get(scope, []) if g != genre]
        if left:
            self._rules[action][scope] = left
        else:
            self._rules[action].pop(scope, None)

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self._rules, ensure_ascii=False, indent=1), encoding="utf-8")
        os.replace(tmp, self.path)
        self._stamp = self.path.stat().st_mtime_ns

    def choices(self) -> List[Dict[str, str]]:
        with self._lock:
            self._read()
        return [{"action": a, "genre": g, "scope": s} for a in ACTIONS for s, genres in self._rules[a].items() for g in genres]

    def apply(self, slots: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """The calendar with the choices inside each slot, and the name they go by."""
        with self._lock:
            self._read()
        out = []
        for slot in slots:
            key, discovery = slot_key(slot["rule"]), slot["discovery"]
            add, exclude, allow = ([self._rules[a].get(s, []) for s in (ALL, key)] for a in ACTIONS)
            # an added genre also stops being one of those never wanted
            back = {g for genres in add + allow for g in genres}
            banned = [g for g in _split(discovery["exclude_genres"]) + exclude[0] if g not in back] + exclude[1]
            genres = _split(discovery["genres"]) + add[0] + add[1]
            out.append({**slot, "discovery": {**discovery, "slot_key": key, "genres": ",".join(dict.fromkeys(genres)),
                                              "exclude_genres": ",".join(dict.fromkeys(banned))}})
        return out


# ---------- What a genre brings or costs ----------

def _limits(planner, discovery: Dict[str, Any], rows: np.ndarray) -> np.ndarray:
    """rows that respect everything in the slot but the genres asked for."""
    rec, req = planner.rec, planner._parse_discovery_payload(discovery)
    rows = rec._filter_explicit_indices(rows, allow_explicit=req.allow_explicit)
    rows = rec._filter_by_ranges(rows, rec._normalize_ranges(req.ranges))
    rows = rec._apply_exclusions(rows, exclude_artists=req.exclude_artists, exclude_genres=req.exclude_genres)
    text = rec._kw_blob.iloc[rows]
    for word in req.exclude_keywords:
        text = text[~text.str.contains(word.lower(), regex=False)]
    return rows[rec._kw_blob.index[rows].isin(text.index)] if req.exclude_keywords else rows


def _in_genre(planner, discovery: Dict[str, Any], rows: np.ndarray) -> np.ndarray:
    genres = _split(discovery.get("genres"))
    if not genres:
        return rows
    asked = planner.rec.store.get_row_indices_by_genres(genres)
    if float(discovery.get("italian_share") or 0) > 0:
        asked = np.union1d(asked, planner._italian_rows)
    return rows[np.isin(rows, asked)]


def _genres_of(planner, row: int) -> List[str]:
    genres = planner.rec.df["genres_list"].iloc[row]
    return list(dict.fromkeys(str(g).lower() for g in genres)) if isinstance(genres, list) else []


def left_out(planner, discoveries: Iterable[Dict[str, Any]], limit: int = 14) -> Dict[str, Any]:
    """The genres that keep out most of the well-known tracks that respect the limits.
    With more slots, only the tracks that play in none of them."""
    out: Set[int] = set()
    inside: Set[int] = set()
    everything = np.arange(len(planner.rec.df), dtype=np.int64)
    popularity = planner.rec.df["popularity"].to_numpy(dtype=float)
    for discovery in discoveries:
        rows = _limits(planner, discovery, everything)
        good = _in_genre(planner, discovery, rows)
        inside.update(good.tolist())
        out.update(rows[popularity[rows] >= KNOWN].tolist())
    out -= inside

    genres = {i: _genres_of(planner, i) for i in out}
    totals = Counter(g for gs in genres.values() for g in gs)
    waiting, found = dict(genres), []
    while waiting and len(found) < limit:  # not "latin", "latin pop" and "tropical" for the same songs
        counts = Counter(g for gs in waiting.values() for g in gs)
        if not counts:
            break
        genre = max(counts, key=lambda g: (counts[g], totals[g]))
        rows = [i for i, gs in genres.items() if genre in gs]
        found.append({"genre": genre, "count": totals[genre], "examples": examples(planner, rows)})
        waiting = {i: gs for i, gs in waiting.items() if genre not in gs}
    return {"total": len(out), "genres": found}


def examples(planner, rows: Iterable[int], n: int = 3) -> List[str]:
    """The best known tracks, one for each artist."""
    from .recommender import normalize_artists_field
    df, seen, out = planner.rec.df, set(), []
    for i in sorted(rows, key=lambda i: -float(df["popularity"].iloc[i])):
        artist = str(normalize_artists_field(df["artists"].iloc[i])).split(";")[0].strip()
        if artist not in seen:
            seen.add(artist)
            out.append(f"{df['track_name'].iloc[i]} ({artist})")
        if len(out) == n:
            break
    return out


def cost_of_genres(planner, discoveries: Iterable[Dict[str, Any]], track_id: str) -> Optional[Dict[str, Any]]:
    """For each genre of the track, how many tracks would go with it."""
    df = planner.rec.df
    at = np.flatnonzero((df["track_id"] == track_id).to_numpy())
    if not at.size:
        return None
    everything = np.arange(len(df), dtype=np.int64)
    fit: Set[int] = set()
    for discovery in discoveries:
        fit.update(_in_genre(planner, discovery, _limits(planner, discovery, everything)).tolist())
    rows = np.array(sorted(fit), dtype=np.int64)
    out = []
    for genre in _genres_of(planner, int(at[0])):
        lost = rows[np.isin(rows, planner.rec.store.get_row_indices_by_genre(genre))]
        others = [i for i in lost.tolist() if i != int(at[0])]
        out.append({"genre": genre, "count": int(lost.size), "examples": examples(planner, others)})
    return {"total": int(rows.size), "genres": sorted(out, key=lambda g: g["count"])}
