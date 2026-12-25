# app/services/spotify_client.py
"""Minimal read-only Spotify client used by the Extender."""
from __future__ import annotations

import re
import time
from typing import List, Optional

import requests

API = "https://api.spotify.com/v1"
MAX_RETRY_AFTER = 30
MAX_RETRIES = 4


class SpotifyError(RuntimeError):
    def __init__(self, message: str, status: Optional[int] = None):
        super().__init__(message)
        self.status = status


_MESSAGES = {
    401: "Sessione Spotify scaduta: ricollega l'account.",
    403: "Spotify ha negato l'accesso (permessi mancanti, app non abilitata o playlist non leggibile).",
    404: "Risorsa non trovata su Spotify.",
}


def parse_playlist_id(value: str) -> Optional[str]:
    """Accepts a playlist URL, a spotify:playlist: URI or a bare id."""
    value = (value or "").strip()
    m = re.search(r"playlist[/:]([A-Za-z0-9]{22})(?![A-Za-z0-9])", value)
    if m:
        return m.group(1)
    return value if re.fullmatch(r"[A-Za-z0-9]{22}", value) else None


class SpotifyClient:
    def __init__(self, token: str):
        self.token = token

    def _get(self, url: str, params: Optional[dict] = None) -> dict:
        if not url.startswith("http"):
            url = API + url
        for _ in range(MAX_RETRIES):
            try:
                r = requests.get(
                    url, params=params, timeout=20,
                    headers={"Authorization": f"Bearer {self.token}"},
                )
            except requests.RequestException as e:
                raise SpotifyError(f"Spotify non raggiungibile ({type(e).__name__}).") from e
            if r.status_code == 429:
                wait = int(r.headers.get("Retry-After") or 5)
                if wait > MAX_RETRY_AFTER:
                    raise SpotifyError(f"Limite di richieste Spotify raggiunto: riprova tra {wait} secondi.", 429)
                time.sleep(wait)
                continue
            if not r.ok:
                raise SpotifyError(_MESSAGES.get(r.status_code, f"Errore Spotify {r.status_code}."), r.status_code)
            return r.json()
        raise SpotifyError("Limite di richieste Spotify raggiunto: riprova più tardi.", 429)

    def _pages(self, url: str, params: dict):
        while url:
            data = self._get(url, params)
            yield from (data.get("items") or [])
            url, params = data.get("next"), None

    def playlists(self) -> List[dict]:
        me = self._get("/me").get("id")
        out = []
        for p in self._pages("/me/playlists", {"limit": 50}):
            if not p:
                continue
            owner = p.get("owner") or {}
            # "tracks" was renamed "items" in the 2026 API.
            contents = p.get("items") or p.get("tracks") or {}
            out.append({
                "id": p["id"],
                "name": p.get("name") or "(senza nome)",
                "owner": owner.get("display_name") or owner.get("id") or "",
                "mine": owner.get("id") == me,
                "total": contents.get("total"),
            })
        return out

    def artist_genres(self, artist_ids: List[str]) -> dict:
        out = {}
        for i in range(0, len(artist_ids), 50):
            data = self._get("/artists", {"ids": ",".join(artist_ids[i:i + 50])})
            for a in data.get("artists") or []:
                if a and a.get("genres"):
                    out[a["id"]] = a["genres"]
        return out

    def playlist_tracks(self, playlist_id: str) -> List[dict]:
        try:
            rows = list(self._pages(f"/playlists/{playlist_id}/items", {"limit": 50}))
        except SpotifyError as e:
            if e.status not in (403, 404):
                raise
            # Apps still on the pre-2026 endpoints.
            rows = list(self._pages(f"/playlists/{playlist_id}/tracks", {"limit": 50}))
        out = []
        for row in rows:
            t = (row or {}).get("item") or (row or {}).get("track")
            if t and t.get("type") == "track" and t.get("id"):
                out.append(t)
        return out
