# app/services/reccobeats.py
"""
ReccoBeats client: audio features for tracks the local catalog does not have.

Free, no key (https://reccobeats.com/docs/documentation/terms-of-service).
Only public Spotify track ids are sent. Values are ReccoBeats' own analysis, not
Spotify's: scripts/compare_reccobeats.py measures how far apart they are.
"""
from __future__ import annotations

import re
import time
from typing import Dict, Iterable, List

import requests

from .extensions import FEATURE_COLS

API = "https://api.reccobeats.com/v1"
BATCH = 40  # larger requests are rejected
MAX_RETRY_AFTER = 30
MAX_RETRIES = 4

# ReccoBeats does not provide time_signature.
PROVIDED = [c for c in FEATURE_COLS if c != "time_signature"]
_TRACK_ID = re.compile(r"track/([A-Za-z0-9]{22})")


class ReccoBeatsError(RuntimeError):
    pass


def _get(path: str, ids: List[str]) -> List[dict]:
    for _ in range(MAX_RETRIES):
        try:
            r = requests.get(f"{API}/{path}", params={"ids": ",".join(ids)}, timeout=20)
        except requests.RequestException as e:
            raise ReccoBeatsError(f"ReccoBeats non raggiungibile ({type(e).__name__}).") from e
        if r.status_code == 429:
            try:
                wait = max(1, int(r.headers.get("Retry-After") or 5))
            except ValueError:
                wait = 5
            if wait > MAX_RETRY_AFTER:
                break
            time.sleep(wait)
            continue
        if r.status_code == 404:
            return []
        if not r.ok:
            raise ReccoBeatsError(f"Errore ReccoBeats {r.status_code}.")
        try:
            return r.json().get("content") or []
        except (ValueError, AttributeError) as e:
            raise ReccoBeatsError("Risposta ReccoBeats non valida.") from e
    raise ReccoBeatsError("Limite di richieste ReccoBeats raggiunto: riprova più tardi.")


def _by_spotify_id(path: str, ids: Iterable[str]) -> Dict[str, dict]:
    ids = list(dict.fromkeys(ids))
    out: Dict[str, dict] = {}
    for i in range(0, len(ids), BATCH):
        batch = ids[i:i + BATCH]
        wanted = set(batch)
        for row in _get(path, batch):
            # Rows carry ReccoBeats' own id, in any order: href holds the Spotify one.
            for sid in _TRACK_ID.findall(str(row.get("href") or "")):
                if sid in wanted:
                    out[sid] = row
    return out


def audio_features(ids: Iterable[str]) -> Dict[str, dict]:
    """Spotify id -> features. Unknown or incomplete tracks are left out."""
    out = {}
    for sid, row in _by_spotify_id("audio-features", ids).items():
        feats = {c: row.get(c) for c in PROVIDED}
        core = [v for c, v in feats.items() if c not in ("key", "mode")]
        if all(isinstance(v, (int, float)) for v in core) and feats["tempo"] > 0:
            out[sid] = feats
    return out


def popularity(ids: Iterable[str]) -> Dict[str, int]:
    return {
        sid: int(row["popularity"])
        for sid, row in _by_spotify_id("track", ids).items()
        if isinstance(row.get("popularity"), (int, float))
    }
