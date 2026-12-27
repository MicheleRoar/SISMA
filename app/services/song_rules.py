# app/services/song_rules.py
"""Single songs put into a calendar slot, or kept out of it, by hand.

Same rules as the genres (genre_rules.py), kept in data/song_rules.json. A song put
in by hand skips genres and exclusions, never the limits of the slot (BPM, energy,
danceability, mood). Excluded for ALL, it disappears from the whole of SISMA."""
from __future__ import annotations

from typing import Any, Dict, FrozenSet, Set, Tuple

from .genre_rules import ALL, GenreRules


class SongRules(GenreRules):
    @staticmethod
    def _clean(value: str) -> str:
        return value.strip()

    def for_slot(self, discovery: Dict[str, Any]) -> Tuple[Set[str], Set[str]]:
        """(put in, kept out) of this slot."""
        key = str((discovery or {}).get("slot_key") or "")
        with self._lock:
            self._read()
            get = lambda action, scope: set(self._rules[action].get(scope, ()))
            return get("add", key) - get("exclude", ALL), get("exclude", ALL) | get("exclude", key)

    def everywhere(self) -> FrozenSet[str]:
        with self._lock:
            self._read()
            return frozenset(self._rules["exclude"].get(ALL, ()))
