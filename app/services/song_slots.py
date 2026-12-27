# app/services/song_slots.py
"""One song against the calendar: the slots where it fits, and why not in the others."""
from __future__ import annotations

import re
import unicodedata
from typing import Any, Dict, List

import numpy as np

from .genre_rules import _genres_of, _in_genre

TRACK_ID = re.compile(r"\b[A-Za-z0-9]{22}\b")
LIMITS = (("tempo", "BPM", 1, ""), ("energy", "Energia", 100, "%"), ("danceability", "Danceability", 100, "%"), ("valence", "Mood", 100, "%"))


def plain(text: str) -> str:
    """Without accents, capitals and curly apostrophes."""
    text = unicodedata.normalize("NFD", str(text))
    return re.sub(r"[\u0300-\u036f]", "", text).translate({0x2019: "'", 0x2018: "'", 0x60: "'"}).lower()


class SongFinder:
    def __init__(self, df):
        self.ids = df["track_id"]
        self.text = [plain(f"{t} {a}") for t, a in zip(df["track_name"], df["artists"])]
        self.order = np.argsort(-df["popularity"].fillna(0).to_numpy(dtype=float), kind="stable")

    def find(self, query: str, limit: int = 8) -> List[int]:
        """Rows with every word in title or artist, the best known first. A Spotify link works too."""
        linked = TRACK_ID.search(query)
        if linked:
            rows = np.flatnonzero((self.ids == linked.group()).to_numpy())
            if len(rows):
                return rows[:limit].tolist()
        words, found = plain(query).split(), []
        for row in self.order if words else ():
            if all(w in self.text[row] for w in words):
                found.append(int(row))
                if len(found) == limit:
                    break
        return found


def _shown(value: float, limit: float, scale: int) -> str:
    """Enough decimals to tell the value from the limit."""
    for digits in (0, 1, 2):
        a, b = f"{value * scale:.{digits}f}", f"{limit * scale:.{digits}f}"
        if float(a) != float(b):
            break
    return a.replace(".", ",")


def _why_not(planner, discovery: Dict[str, Any], row: int) -> List[Dict[str, str]]:
    rec, req = planner.rec, planner._parse_discovery_payload(discovery)
    rows, song, why = np.array([row]), rec.df.iloc[row], []
    if not len(rec._filter_explicit_indices(rows, allow_explicit=req.allow_explicit)):
        why.append({"kind": "words", "text": "Testo esplicito"})
    ranges = rec._normalize_ranges(req.ranges)
    for field, label, scale, unit in LIMITS:
        low, high = ranges.get(field, (None, None))
        value = float(song[field])
        for limit, out, word in ((low, low is not None and value < low, "minimo"), (high, high is not None and value > high, "massimo")):
            if out:
                why.append({"kind": field, "text": f"{label} {_shown(value, limit, scale)}{unit}, {word} {limit * scale:g}{unit}"})
    if not len(_in_genre(planner, discovery, rows)):
        why.append({"kind": "genre", "text": "Nessuno dei suoi generi è nella fascia"})
    banned = [g for g in req.exclude_genres if row in rec._indices_by_genre_contains(g)]
    if banned:
        why.append({"kind": "banned", "genres": banned, "text": f"Genere escluso: {', '.join(banned)}"})
    if any(row in rec._indices_by_artist_contains(a) for a in req.exclude_artists):
        why.append({"kind": "artist", "text": "Artista escluso"})
    words = [w for w in req.exclude_keywords if w.lower() in rec._kw_blob.iloc[row]]
    if words:
        why.append({"kind": "keyword", "text": f"Titolo escluso: contiene “{words[0].strip(' -(,')}”"})
    return why


SKIPPED = {"genre", "banned", "artist", "keyword"}  # what a song put in by hand can ignore


def slots_of(planner, slots: List[Dict[str, Any]], row: int, songs, starred: bool = False) -> Dict[str, Any]:
    """hand: "add" or "exclude" if the user chose for this song in this slot; can_add: only genres and exclusions keep it out; any_genre: it fits because it is a favourite."""
    rows, out, track_id = np.array([row]), [], planner.rec.df["track_id"].iloc[row]
    everywhere = track_id in songs.everywhere()
    for slot in slots:
        discovery = slot["discovery"]
        put, kept_out = songs.for_slot(discovery)
        why = _why_not(planner, discovery, row)
        can_add = {w["kind"] for w in why} <= SKIPPED
        any_genre = starred and bool(why) and {w["kind"] for w in why} <= {"genre", "banned"}
        if starred:
            why = [w for w in why if w["kind"] not in ("genre", "banned")]
        hand = "exclude" if track_id in kept_out else "add" if track_id in put and can_add else None
        if hand == "exclude":
            why = [{"kind": "hand", "text": "Esclusa da te"}] + why
        elif hand == "add":
            why = []
        out.append({"rule": slot["rule"], "discovery": discovery, "fits": not why, "why": why, "hand": hand, "any_genre": any_genre and not hand, "can_add": can_add and bool(why) and not hand})
    return {"genres": _genres_of(planner, row), "slots": out, "everywhere": everywhere}
