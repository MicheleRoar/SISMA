# app/services/extender_service.py
"""Turns raw candidates (Spotify playlists or catalog search) into a reviewable
preview, and a reviewed preview into a batch on disk."""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Callable, Dict, List, Optional, Set

import pandas as pd

from scripts.deduplicate_tracks_and_artists import normalize_text

from . import cleaning, reccobeats
from .catalog import Catalog
from .extensions import ARTIST_COLUMNS, FEATURE_COLS, SOURCE_COLUMN, TRACK_COLUMNS, load_active, write_batch
from .genre_builder import parse_list
from .italian import ITALIAN_GENRES
from .spotify_client import SpotifyClient, SpotifyError

# Above this Spotify considers a track to be made almost entirely of spoken words.
SPEECH_THRESHOLD = 0.66
MAX_RESULTS = 5000

# DataStore has neutral defaults for the others (unknown key, 4/4).
REQUIRED_FEATURES = [c for c in FEATURE_COLS if c not in ("key", "mode", "time_signature")]

Progress = Callable[[str], None]


def track_key(name: str, artist_id: str) -> tuple:
    """Same song, same main artist -> same key (remasters, single vs album...)."""
    # normalize_text only keeps latin characters, so fall back to the raw title.
    return (normalize_text(name) or str(name).strip().lower(), artist_id)


class ExtenderService:
    def __init__(self, catalog: Catalog, ext_dir: Path):
        self.catalog = catalog
        self.ext_dir = Path(ext_dir)

    # ---------- what is already in the dataset ----------

    def _dataset(self, store) -> pd.DataFrame:
        """Tracks usable today: those loaded in the app plus active batches not loaded yet.
        Archive tracks dropped for lack of genres are deliberately not included, so they
        can be recovered if the catalog knows their genres."""
        cols = ["track_id", "track_name", "id_artists"]
        base = store.get_df()[cols]
        ext, _, _ = load_active(self.ext_dir, skip=store.clean_copy.merged if store.clean_copy else ())
        if len(ext):
            ext = ext.rename(columns={"id": "track_id", "name": "track_name"})[cols]
            base = pd.concat([base, ext], ignore_index=True)
        return base

    # ---------- candidate sources ----------

    def preview_catalog(self, store, filters: dict, progress: Progress) -> dict:
        progress("Leggo il dataset attuale…")
        dataset = self._dataset(store)
        limit = max(1, min(int(filters.pop("limit", 500)), MAX_RESULTS))
        progress("Cerco nel catalogo locale…")
        # Over-fetch: duplicates of the same song are dropped afterwards.
        found = self.catalog.search_tracks(
            limit=limit * 3, **filters,
            # Tracks the cleaning removed must not come back through a generic search.
            exclude_ids=set(dataset["track_id"].astype(str)) | store.cleaned_out_ids)
        return self._build_preview(dataset, found, [], progress, source="Catalogo locale", limit=limit)

    def preview_slot(self, store, profile: dict, *, italian_only: bool, year_from: Optional[int], year_to: Optional[int],
                     min_popularity: int, limit: int, progress: Progress, in_dataset: Optional[int] = None) -> dict:
        """New songs of the local catalog that fit a time slot: its limits, genres and exclusions."""
        progress("Cerco gli artisti con i generi della fascia…")
        banned = set(profile["exclude_genres"])
        artists = self.catalog.artists_with_genres(ITALIAN_GENRES if italian_only else profile["genres"])
        mains = [a for a, genres in artists.items() if not self._unwanted(genres, banned)]

        progress(f"Cerco tra i brani di {len(mains):,} artisti…".replace(",", "."))
        dataset = self._dataset(store)
        limit = max(1, min(int(limit), MAX_RESULTS))
        found = self.catalog.tracks_in_ranges(
            artist_ids=mains, ranges=profile["ranges"], min_popularity=min_popularity,
            exclude_words=profile["exclude_words"], exclude_artists=profile["exclude_artists"],
            exclude_ids=set(dataset["track_id"].astype(str)) | store.cleaned_out_ids,
            max_speechiness=SPEECH_THRESHOLD, limit=max(3 * limit, MAX_RESULTS))

        if len(found):
            progress("Cerco l'anno della prima uscita…")
            found["clean_year"] = self._first_years(found)
            if year_from or year_to:
                found = found[found["clean_year"].between(year_from or 1, year_to or 9999)]

        source = f"Catalogo per {profile['label']}" + (" (italiana)" if italian_only else "")
        preview = self._build_preview(dataset, found, [], progress, source=source)
        # Guests count too: SISMA gives a track the genres of all its artists.
        fits = [not self._unwanted([g for a in ids for g in preview["artists"][a]["genres"]], banned)
                for ids in preview["tracks"]["id_artists"]]
        preview["tracks"] = preview["tracks"][pd.Series(fits, dtype=bool)].head(limit).reset_index(drop=True)
        preview["summary"].update(new=len(preview["tracks"]), in_dataset=in_dataset)
        return preview

    @staticmethod
    def _unwanted(genres: List[str], banned: Set[str]) -> bool:
        return any(g in banned or cleaning.KIDS_NOISE_GENRES.search(g) or cleaning.SPOKEN_GENRES.search(g) for g in genres)

    def _first_years(self, tracks: pd.DataFrame) -> pd.Series:
        """Year of the first edition: a 2013 remaster of a 1977 song counts as 1977."""
        main = tracks["id_artists"].map(lambda ids: ids[0] if ids else "")
        editions, _ = cleaning.catalog_editions(
            self.catalog.tracks_parquet, set(main) - {""}, set(), tracks["id"],
            titles=pd.DataFrame({"main": main, "name": tracks["name"]}))
        keys = pd.Series([cleaning.song_key(n, a) for n, a in zip(tracks["name"], main)], index=tracks.index)
        own = cleaning.release_year(tracks["release_date"])
        years = pd.concat([keys.map(editions["year"]), own.where(own > 0)], axis=1).min(axis=1)
        return years.fillna(0).astype(int)

    def preview_playlists(self, store, client: SpotifyClient, playlist_ids: List[str], progress: Progress,
                          use_reccobeats: bool = True) -> dict:
        raw: Dict[str, dict] = {}
        failed = []
        for i, pid in enumerate(playlist_ids, 1):
            progress(f"Leggo la playlist {i} di {len(playlist_ids)}…")
            try:
                for t in client.playlist_tracks(pid):
                    raw.setdefault(t["id"], t)
            except Exception as e:
                # An expired session fails for every playlist: stop at once.
                if getattr(e, "status", None) not in (403, 404):
                    raise
                failed.append(pid)

        dataset = self._dataset(store)
        present = set(dataset["track_id"].astype(str))
        wanted = [i for i in raw if i not in present]
        progress(f"Cerco {len(wanted)} tracce nel catalogo locale…")
        found = self.catalog.tracks_by_id(wanted)
        found[SOURCE_COLUMN] = "catalog"
        found = found[found[REQUIRED_FEATURES].notna().all(axis=1)]
        warning = None
        if use_reccobeats:
            lacking = [raw[i] for i in wanted if i not in set(found["id"])]
            if lacking:
                progress(f"Chiedo a ReccoBeats le features di {len(lacking)} tracce…")
                try:
                    found = pd.concat([found, self._from_reccobeats(lacking)], ignore_index=True)
                except reccobeats.ReccoBeatsError as e:
                    warning = str(e)
        in_catalog = set(found["id"])
        missing = [
            {
                "id": i,
                "name": raw[i].get("name") or "",
                "artists": [a.get("name") or "" for a in raw[i].get("artists") or []],
            }
            for i in wanted if i not in in_catalog
        ]
        preview = self._build_preview(
            dataset, found, missing, progress,
            source=f"Spotify ({len(playlist_ids) - len(failed)} playlist)")
        preview["summary"].update(
            read=len(raw), present=len(raw) - len(wanted), playlists_failed=len(failed),
            reccobeats=int((preview["tracks"][SOURCE_COLUMN] == "reccobeats").sum()), warning=warning)

        # Artists newer than the catalog: Spotify may know their genres.
        unknown = [a for a, v in preview["artists"].items() if not v["genres"]]
        if unknown:
            try:
                for aid, genres in client.artist_genres(unknown).items():
                    preview["artists"][aid]["genres"] = genres
            except SpotifyError:
                pass  # not available to every app: they can be typed in by hand
        return preview

    @staticmethod
    def _from_reccobeats(raw: List[dict]) -> pd.DataFrame:
        feats = reccobeats.audio_features(t["id"] for t in raw)
        raw = [t for t in raw if t["id"] in feats]
        # Some Spotify apps no longer receive popularity.
        pop = reccobeats.popularity(t["id"] for t in raw if t.get("popularity") is None)
        rows = []
        for t in raw:
            artists = [a for a in t.get("artists") or [] if a.get("id")]
            rows.append({
                "id": t["id"], "name": t.get("name") or "",
                "popularity": t["popularity"] if t.get("popularity") is not None else pop.get(t["id"], 0),
                "duration_ms": t.get("duration_ms") or 0,
                "explicit": int(bool(t.get("explicit"))),
                "artists": [a.get("name") or "" for a in artists],
                "id_artists": [a["id"] for a in artists],
                "release_date": (t.get("album") or {}).get("release_date") or "",
                **feats[t["id"]],
                SOURCE_COLUMN: "reccobeats",
            })
        return pd.DataFrame(rows, columns=TRACK_COLUMNS + [SOURCE_COLUMN])

    def preview_csv(self, store, found: pd.DataFrame, filename: str, progress: Progress) -> dict:
        """`found` comes from exportify.read_csv."""
        dataset = self._dataset(store)
        new = found[~found["id"].isin(set(dataset["track_id"].astype(str)))].reset_index(drop=True)

        progress("Riconosco gli artisti…")
        ids = self.catalog.artist_ids_by_name(a for names in new["artists"] for a in names)

        def artist_id(name: str) -> str:
            key = name.strip().lower()
            # Artists newer than the catalog get a stable made-up id, as long as a real one.
            return ids.get(key) or "_" + hashlib.sha1(key.encode()).hexdigest()[:21]

        new["id_artists"] = new["artists"].map(lambda names: [artist_id(n) for n in names])
        preview = self._build_preview(
            dataset, new.drop(columns="csv_genres"), [], progress, source=f"Exportify: {filename}")
        preview["summary"].update(read=len(found), present=len(found) - len(new))

        # The file's genres are a fallback: the archive ones match SISMA's filters better.
        artists = preview["artists"]
        for artist_ids, genres in zip(new["id_artists"], new["csv_genres"]):
            if genres and not any(artists.get(a, {}).get("genres") for a in artist_ids):
                if artist_ids and artist_ids[0] in artists:
                    artists[artist_ids[0]]["genres"] = genres
        return preview

    # ---------- preview ----------

    def _build_preview(self, dataset, tracks, missing, progress, *, source, limit: Optional[int] = None) -> dict:
        if SOURCE_COLUMN not in tracks:
            tracks = tracks.assign(**{SOURCE_COLUMN: "catalog"})
        no_features = tracks[REQUIRED_FEATURES].isna().any(axis=1)
        missing = missing + [
            {"id": r.id, "name": r.name_, "artists": r.artists}
            for r in tracks[no_features].rename(columns={"name": "name_"}).itertuples()
        ]
        tracks = tracks[~no_features].sort_values("popularity", ascending=False, kind="stable")

        progress("Escludo i doppioni…")
        main = tracks["id_artists"].map(lambda ids: ids[0] if ids else "")
        main_ids = set(main)
        # id_artists is "['<22 chars>', ...]" in the dataset.
        ds_main = dataset["id_artists"].astype(str).str.slice(2, 24)
        mask = ds_main.isin(main_ids)
        seen: Set[tuple] = {
            track_key(n, a) for n, a in zip(dataset.loc[mask, "track_name"], ds_main[mask])
        }
        keep, duplicates = [], 0
        for name, artist in zip(tracks["name"], main):
            key = track_key(name, artist)
            dup = key in seen
            seen.add(key)
            duplicates += dup
            keep.append(not dup)
        tracks = tracks[pd.Series(keep, index=tracks.index, dtype=bool)]
        if limit is not None:
            tracks = tracks.head(limit)
        tracks = tracks.reset_index(drop=True)

        progress("Cerco i generi degli artisti…")
        artists = self.catalog.artists_by_id({a for ids in tracks["id_artists"] for a in ids})
        _, ext_artists, _ = load_active(self.ext_dir)
        if len(ext_artists):
            for aid, genres in zip(ext_artists["id"], ext_artists["genres"].map(parse_list)):
                if aid in artists and genres and not artists[aid]["genres"]:
                    artists[aid]["genres"] = genres
        for ids, names in zip(tracks["id_artists"], tracks["artists"]):
            for aid, name in zip(ids, names):
                artists.setdefault(aid, {
                    "id": aid, "name": name, "followers": 0.0, "popularity": 0, "genres": []})

        return {
            "source": source,
            "tracks": tracks,
            "artists": artists,
            "missing": missing,
            "summary": {
                "new": len(tracks),
                "duplicates": duplicates,
                "missing": len(missing),
            },
        }

    @staticmethod
    def preview_json(preview: dict) -> dict:
        artists = preview["artists"]
        rows = []
        for t in preview["tracks"].itertuples(index=False):
            genres = list(dict.fromkeys(g for a in t.id_artists for g in artists[a]["genres"]))
            rows.append({
                "id": t.id, "name": t.name, "artists": t.artists, "id_artists": t.id_artists,
                "release_date": str(getattr(t, "clean_year", 0) or t.release_date or ""), "popularity": int(t.popularity or 0),
                "tempo": round(float(t.tempo), 1), "energy": round(float(t.energy), 2),
                "valence": round(float(t.valence), 2), "genres": genres,
                "features_source": getattr(t, SOURCE_COLUMN),
                "speech": bool(t.speechiness > SPEECH_THRESHOLD),
            })
        # Only artists that hold a track back need the user's attention.
        blocked = {a for r in rows if not r["genres"] for a in r["id_artists"]}
        return {
            "source": preview["source"],
            "summary": preview["summary"],
            "tracks": rows,
            "artists_without_genres": [
                {"id": a, "name": artists[a]["name"]}
                for a in sorted(blocked, key=lambda a: artists[a]["name"].lower())
            ],
            "missing": preview["missing"][:500],
        }

    # ---------- apply ----------

    def apply(self, preview: dict, track_ids: List[str], manual_genres: Dict[str, List[str]]) -> dict:
        genres = {aid: a["genres"] for aid, a in preview["artists"].items()}
        for aid, gs in manual_genres.items():
            clean = list(dict.fromkeys(g.strip().lower() for g in gs if g.strip()))
            if aid in genres and clean:
                genres[aid] = clean

        tracks = preview["tracks"]
        tracks = tracks[tracks["id"].isin(set(track_ids))]
        # DataStore silently drops tracks without genres: do not write them at all.
        has_genre = tracks["id_artists"].map(lambda ids: any(genres[a] for a in ids)).astype(bool)
        skipped = int((~has_genre).sum())
        tracks = tracks[has_genre]
        if tracks.empty:
            raise ValueError("Nessuna traccia utilizzabile: quelle selezionate non hanno un genere.")

        used = sorted({a for ids in tracks["id_artists"] for a in ids})
        rows = [{**preview["artists"][a], "genres": genres[a]} for a in used if genres[a]]
        batch = write_batch(
            self.ext_dir, tracks[TRACK_COLUMNS + [SOURCE_COLUMN] + [c for c in ("clean_year",) if c in tracks]],
            pd.DataFrame(rows, columns=ARTIST_COLUMNS), preview["source"])
        return {"batch": batch, "skipped_no_genre": skipped}
