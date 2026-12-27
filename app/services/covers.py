# app/services/covers.py
"""Album covers of the tracks on screen, from Spotify's public oEmbed (no login).

https://developer.spotify.com/documentation/embeds/reference/oembed
Only the image addresses are kept, in data/covers.json; the pictures stay on Spotify."""
from __future__ import annotations

import json
import os
import re
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional
from urllib.parse import urlparse

import requests

OEMBED = "https://open.spotify.com/oembed"
WORKERS = 5
TRACK_ID = re.compile(r"[A-Za-z0-9]{22}")
IMAGE_HOSTS = (".scdn.co", ".spotifycdn.com")


def _is_spotify_image(url) -> bool:
    if not isinstance(url, str):
        return False
    parts = urlparse(url)
    return parts.scheme == "https" and (parts.hostname or "").endswith(IMAGE_HOSTS)


class Covers:
    def __init__(self, cache_path: Path):
        self.path = Path(cache_path)
        self._lock = threading.Lock()
        self._none = set()  # answered without a cover: not asked again until a restart
        try:
            saved = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            saved = {}
        self._urls: Dict[str, str] = saved if isinstance(saved, dict) else {}

    def get(self, track_ids: List[str]) -> Dict[str, str]:
        """{track_id: image url}, without the tracks whose cover is not available."""
        ids = [t for t in dict.fromkeys(track_ids) if TRACK_ID.fullmatch(t)]
        missing = [t for t in ids if t not in self._urls and t not in self._none]
        if missing:
            stop = threading.Event()  # offline or refused: don't insist with the others
            with ThreadPoolExecutor(WORKERS) as pool:
                found = {t: u for t, u in zip(missing, pool.map(lambda t: self._ask(t, stop), missing)) if u}
            if found:
                self._save(found)
        return {t: self._urls[t] for t in ids if t in self._urls}

    def _ask(self, track_id: str, stop: threading.Event) -> Optional[str]:
        if stop.is_set():
            return None
        try:
            r = requests.get(OEMBED, params={"url": f"https://open.spotify.com/track/{track_id}"}, timeout=6)
            if r.status_code == 200:
                url = r.json().get("thumbnail_url")
                if _is_spotify_image(url):
                    return url
            elif r.status_code not in (400, 404):
                stop.set()
                return None
            self._none.add(track_id)
        except (requests.RequestException, ValueError, AttributeError):
            stop.set()
        return None

    def _save(self, found: Dict[str, str]) -> None:
        with self._lock:
            self._urls.update(found)
            try:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                tmp = self.path.with_suffix(".tmp")
                tmp.write_text(json.dumps(self._urls), encoding="utf-8")
                os.replace(tmp, self.path)
            except OSError:
                pass  # they stay in memory
