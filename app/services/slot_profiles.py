# app/services/slot_profiles.py
"""The time slots as search profiles, for adding songs that fit one of them.

A preset is the matching weekday slot of the calendar: same limits, plus its genres."""
from __future__ import annotations

from typing import Any, Dict, List

import numpy as np

from .calendar import rules_calendar
from .italian import ITALIAN_GENRES
from .planner_service import PlannerService
from .presets import PRESETS

FEATURES = ("tempo", "energy", "danceability", "valence")
_DAYS = {1: "Lun", 2: "Mar", 3: "Mer", 4: "Gio", 5: "Ven", 6: "Sab", 0: "Dom"}

PRESET_SLOTS = {
    "Warm-up Daytime": "Warm-up", "Lunch Orders (Variety)": "Pranzo · ordini",
    "Lunch Consumption (Slow Down)": "Pranzo · consumo", "Afternoon Walk-in (Upsell)": "Walk-in",
    "Aperitivo (High Spend Push)": "Aperitivo", "Dinner Orders (Efficiency)": "Cena 1 · ordini",
    "Dinner Consumption (Stability)": "Cena 1 · consumo", "Closing / Soft Exit": "Chiusura",
}


def _split(value: Any) -> List[str]:
    return [x.strip().lower() for x in str(value or "").split(",") if x.strip()]


def _profile(key: str, label: str, group: str, discovery: Dict[str, Any], limits: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "id": key, "label": label, "group": group,
        "ranges": {f: [limits[f"{f}_min"], limits[f"{f}_max"]] for f in FEATURES},
        "genres": _split(discovery["genres"]),
        "exclude_genres": _split(discovery["exclude_genres"]),
        "exclude_artists": _split(discovery["exclude_artists"]),
        "exclude_words": _split(discovery["exclude_keywords"]),
        "discovery": {**discovery, **{f"{f}_{m}": limits[f"{f}_{m}"] for f in FEATURES for m in ("min", "max")}},
    }


def slot_profiles(genre_rules=None) -> Dict[str, Dict[str, Any]]:
    """genre_rules: the choices made in the Planner (GenreRules)."""
    slots = genre_rules.apply(rules_calendar()) if genre_rules else rules_calendar()
    weekday = {s["rule"]["name"]: s["discovery"] for s in slots if 1 in s["rule"]["weekdays"]}
    out = [_profile(f"preset:{name}", name, "Preset", weekday[slot], PRESETS[name]) for name, slot in PRESET_SLOTS.items()]
    for i, s in enumerate(slots):
        rule, days = s["rule"], s["rule"]["weekdays"]
        when = _DAYS[days[0]] + (f"–{_DAYS[days[-1]]}" if len(days) > 1 else "")
        out.append(_profile(f"slot:{i}", f"{when} {rule['start']}–{rule['end']} · {rule['name']}", "Calendario", s["discovery"], s["discovery"]))
    return {p["id"]: p for p in out}


def tracks_in_dataset(rec, profile: Dict[str, Any], italian_only: bool = False) -> int:
    """How many songs of the loaded dataset fit the profile today."""
    req = PlannerService(rec)._parse_discovery_payload(profile["discovery"])
    rows = rec.build_universe_indices(include_genres=ITALIAN_GENRES if italian_only else req.include_genres)
    rows = rec._apply_exclusions(rows, exclude_artists=req.exclude_artists, exclude_genres=req.exclude_genres)
    rows = rec._filter_explicit_indices(rows, allow_explicit=False)
    rows = rec._filter_by_ranges(rows, {f: tuple(r) for f, r in profile["ranges"].items()})
    if not len(rows):
        return 0
    text = rec._kw_blob.iloc[rows]
    bad = np.zeros(len(rows), dtype=bool)
    for word in req.exclude_keywords:
        bad |= text.str.contains(word.lower(), regex=False).to_numpy()
    return int((~bad).sum())
