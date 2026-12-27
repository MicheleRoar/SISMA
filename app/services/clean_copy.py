# app/services/clean_copy.py
"""data/clean: the dataset as one tidy file, and the list of the extensions already inside."""
from __future__ import annotations

import json
from pathlib import Path
from typing import List, Optional, Set


class CleanCopy:
    def __init__(self, folder: Path):
        self.folder = Path(folder)
        self.tracks, self.artists = self.folder / "tracks.csv", self.folder / "artists.csv"
        self.info = json.loads((self.folder / "info.json").read_text(encoding="utf-8"))
        self.merged: List[str] = self.info["merged"]

    @classmethod
    def open(cls, folder: Path) -> Optional["CleanCopy"]:
        """None if it was never built, or built before it kept track of the extensions."""
        try:
            copy = cls(folder)
        except (OSError, ValueError, KeyError):
            return None
        return copy if copy.tracks.is_file() and copy.artists.is_file() else None

    def left_out(self) -> Set[str]:
        """Ids filtered or repeated: the Extender doesn't propose them again."""
        path = self.folder / "left_out.txt"
        return set(path.read_text(encoding="utf-8").split()) if path.is_file() else set()
