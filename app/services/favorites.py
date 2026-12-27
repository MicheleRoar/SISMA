# app/services/favorites.py
"""The tracks starred by the user, kept in data/favorites.json.

The Planner plays them first in the slots whose limits they respect, whatever their genre
(genres belong to the artist, not to the song), once per calendar."""
from __future__ import annotations

import json
import os
import threading
from pathlib import Path
from typing import List, Optional


class Favorites:
    def __init__(self, path: Path):
        self.path = Path(path)
        self._lock = threading.Lock()
        self._stamp: Optional[int] = None
        self._ids: List[str] = []

    def _read(self) -> None:
        """Takes the file again if somebody else wrote it."""
        try:
            stamp = self.path.stat().st_mtime_ns
            if stamp == self._stamp:
                return
            saved = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return
        self._stamp = stamp
        if isinstance(saved, list):
            self._ids = list(dict.fromkeys(str(t) for t in saved))

    def ids(self) -> List[str]:
        """The last starred first."""
        with self._lock:
            self._read()
            return self._ids[::-1]

    def set(self, track_id: str, starred: bool) -> None:
        with self._lock:
            self._read()
            ids = [t for t in self._ids if t != track_id] + ([track_id] if starred else [])
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(json.dumps(ids, indent=1), encoding="utf-8")
            os.replace(tmp, self.path)
            self._ids, self._stamp = ids, self.path.stat().st_mtime_ns
