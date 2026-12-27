# app/services/catalog.py
"""
Read-only access to the big local catalog (data/processed), via DuckDB.

It provides what the Spotify API does not give this app: audio features,
popularity and artist genres.
"""
from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import duckdb
import pandas as pd

from .extensions import TRACK_COLUMNS
from .genre_builder import parse_list


# Genres written by hand for artists that Spotify has not classified yet. Same columns as artists.csv.
HAND_GENRES_CSV = Path(__file__).with_name("artist_genres.csv")


class CatalogError(RuntimeError):
    pass


def _artists_csv(path: Path) -> str:
    p = str(path).replace("'", "''")
    return (
        f"read_csv('{p}', header=true, all_varchar=true, delim=',', quote='\"', escape='\"', "
        "columns={'id':'VARCHAR','followers':'VARCHAR','genres':'VARCHAR','name':'VARCHAR','popularity':'VARCHAR'})"
    )


class Catalog:
    def __init__(self, tracks_parquet: Path, artists_csv: Path, archive_artists_csv: Path):
        self.tracks_parquet = Path(tracks_parquet)
        self.artists_csv = Path(artists_csv)
        self.archive_artists_csv = Path(archive_artists_csv)

    def available(self) -> bool:
        return self.tracks_parquet.is_file() and self.artists_csv.is_file()

    def _connect(self) -> duckdb.DuckDBPyConnection:
        if not self.available():
            raise CatalogError(
                "Catalogo locale non trovato: servono "
                f"{self.tracks_parquet.name} e {self.artists_csv.name} in data/processed."
            )
        con = duckdb.connect()
        con.execute("SET preserve_insertion_order = false")
        return con

    @property
    def _tracks(self) -> str:
        return "read_parquet('" + str(self.tracks_parquet).replace("'", "''") + "')"

    @staticmethod
    def _to_tracks(df: pd.DataFrame) -> pd.DataFrame:
        df = df[TRACK_COLUMNS].copy()
        for c in ("artists", "id_artists"):
            df[c] = df[c].map(lambda v: [str(x) for x in json.loads(v)] if isinstance(v, str) else [])
        # tempo 0 is Spotify's "analysis failed" value, not a measurement.
        df["tempo"] = df["tempo"].where(df["tempo"] > 0)
        return df.drop_duplicates("id").reset_index(drop=True)

    def tracks_by_id(self, ids: Iterable[str]) -> pd.DataFrame:
        ids = sorted(set(ids))
        if not ids:
            return pd.DataFrame(columns=TRACK_COLUMNS)
        with self._connect() as con:
            con.register("wanted", pd.DataFrame({"id": ids}))
            df = con.execute(f"SELECT t.* FROM {self._tracks} t SEMI JOIN wanted USING (id)").df()
        return self._to_tracks(df)

    def artists_by_id(self, ids: Iterable[str]) -> Dict[str, dict]:
        """
        id -> {id, name, followers, popularity, genres}.

        Genres in the 2021 archive win over the catalog's: Spotify has since
        replaced its genre vocabulary, and regions/filters use the archive one.
        """
        ids = sorted(set(ids))
        if not ids:
            return {}
        out: Dict[str, dict] = {}
        with self._connect() as con:
            con.register("wanted", pd.DataFrame({"id": ids}))
            for path in (HAND_GENRES_CSV, self.artists_csv, self.archive_artists_csv):
                rows = con.execute(
                    "SELECT id, name, try_cast(followers AS DOUBLE), try_cast(popularity AS INTEGER), genres "
                    f"FROM {_artists_csv(path)} SEMI JOIN wanted USING (id)"
                ).fetchall()
                for aid, name, followers, popularity, genres in rows:
                    prev = out.get(aid, {})
                    out[aid] = {
                        "id": aid,
                        "name": prev.get("name") or name or "",
                        "followers": prev.get("followers") or followers or 0.0,
                        "popularity": prev.get("popularity") or popularity or 0,
                        "genres": parse_list(genres) or prev.get("genres", []),
                    }
        return out

    def _artist_ids_for_genres(self, con, genres: List[str]) -> List[str]:
        ids = set()
        for path in (HAND_GENRES_CSV, self.artists_csv, self.archive_artists_csv):
            # Genres are stored as a python-repr list, so match whole quoted tokens.
            cond = " OR ".join(["contains(genres, ?) OR contains(genres, ?)"] * len(genres))
            params = [p for g in genres for p in (f"'{g}'", f'"{g}"')]
            ids.update(r[0] for r in con.execute(
                f"SELECT id FROM {_artists_csv(path)} WHERE {cond}", params).fetchall())
        return sorted(ids)

    def artists_with_genres(self, genres: List[str]) -> Dict[str, List[str]]:
        """Artist id -> genres, for artists with one of these. As everywhere in SISMA, an
        artist known to the archive has the archive's genres and not the catalog's."""
        cond = " OR ".join(["contains(genres, ?) OR contains(genres, ?)"] * len(genres))
        params = [p for g in genres for p in (f"'{g}'", f'"{g}"')]
        archive, catalog = _artists_csv(self.archive_artists_csv), _artists_csv(self.artists_csv)
        with self._connect() as con:
            rows = con.execute(f"SELECT id, genres FROM {_artists_csv(HAND_GENRES_CSV)} WHERE {cond}", params).fetchall()
            rows += con.execute(f"SELECT id, genres FROM {archive} WHERE {cond}", params).fetchall()
            rows += con.execute(
                f"""SELECT id, genres FROM {catalog} WHERE ({cond})
                    AND id NOT IN (SELECT id FROM {archive} WHERE id IS NOT NULL AND genres <> '[]')""", params).fetchall()
        return {aid: parse_list(g) for aid, g in rows}

    def tracks_in_ranges(
        self,
        *,
        artist_ids: Iterable[str],
        ranges: Dict[str, List[float]],
        min_popularity: int,
        exclude_words: Iterable[str] = (),
        exclude_artists: Iterable[str] = (),
        exclude_ids: Iterable[str] = (),
        max_speechiness: float = 1.0,
        limit: int = 3000,
    ) -> pd.DataFrame:
        """Most popular non-explicit tracks by these main artists, inside the ranges."""
        where, params = ["t.popularity >= ?", "t.explicit = 0", "t.speechiness <= ?"], [int(min_popularity), float(max_speechiness)]
        for feature, (low, high) in ranges.items():
            if feature not in TRACK_COLUMNS:
                raise ValueError(feature)
            where.append(f"t.{feature} BETWEEN ? AND ?")
            params += [float(low), float(high)]
        for word in exclude_words:
            where.append("NOT contains(lower(t.name), ?)")
            params.append(word)
        for name in exclude_artists:
            where.append("NOT contains(lower(t.artists), ?)")
            params.append(name)
        with self._connect() as con:
            con.execute("SET memory_limit = '2GB'")
            con.execute("SET temp_directory = '" + tempfile.gettempdir().replace("'", "''") + "/sisma_duckdb'")
            con.register("mains", pd.DataFrame({"id": sorted(set(artist_ids))}, dtype="object"))
            con.register("excluded", pd.DataFrame({"id": list(exclude_ids)}, dtype="object"))
            df = con.execute(
                f"""SELECT t.* FROM {self._tracks} t
                    WHERE {' AND '.join(where)}
                      AND substr(t.id_artists, 3, 22) IN (SELECT id FROM mains)
                      AND NOT EXISTS (SELECT 1 FROM excluded e WHERE e.id = t.id)
                    ORDER BY t.popularity DESC, t.id LIMIT ?""", params + [int(limit)]).df()
        return self._to_tracks(df)

    def artist_ids_by_name(self, names: Iterable[str]) -> Dict[str, str]:
        """lower-case name -> id of the most followed artist with that name."""
        names = sorted({n.strip().lower() for n in names if n.strip()})
        if not names:
            return {}
        with self._connect() as con:
            con.register("wanted_names", pd.DataFrame({"n": names}))
            return dict(con.execute(
                f"""SELECT w.n, arg_max(id, coalesce(try_cast(followers AS DOUBLE), 0))
                    FROM {_artists_csv(self.artists_csv)} a
                    JOIN wanted_names w ON lower(trim(a.name)) = w.n GROUP BY w.n""").fetchall())

    def _artist_ids_for_names(self, _con, names: List[str]) -> List[str]:
        return list(self.artist_ids_by_name(names).values())

    def search_tracks(
        self,
        *,
        genres: Optional[List[str]] = None,
        artists: Optional[List[str]] = None,
        year_from: Optional[int] = None,
        year_to: Optional[int] = None,
        min_popularity: int = 40,
        limit: int = 1000,
        exclude_ids: Iterable[str] = (),
    ) -> pd.DataFrame:
        """Most popular matching tracks. Genres and artists are combined with AND."""
        genres = [g.strip().lower() for g in genres or [] if g.strip()]
        artists = [a.strip().lower() for a in artists or [] if a.strip()]

        where, params = ["t.popularity >= ?", "t.tempo > 0"], [int(min_popularity)]
        if year_from:
            where.append("try_cast(substr(t.release_date, 1, 4) AS INTEGER) >= ?")
            params.append(int(year_from))
        if year_to:
            where.append("try_cast(substr(t.release_date, 1, 4) AS INTEGER) <= ?")
            params.append(int(year_to))

        with self._connect() as con:
            for name, wanted, resolve in (
                ("by_genre", genres, self._artist_ids_for_genres),
                ("by_name", artists, self._artist_ids_for_names),
            ):
                if not wanted:
                    continue
                con.register(name, pd.DataFrame({"id": resolve(con, wanted)}, dtype="object"))
                where.append(
                    f"list_has_any(from_json(t.id_artists, '[\"VARCHAR\"]'), "
                    f"(SELECT coalesce(list(id::VARCHAR), []) FROM {name}))"
                )
            con.register("excluded", pd.DataFrame({"id": list(exclude_ids)}, dtype="object"))
            df = con.execute(
                f"""SELECT t.* FROM {self._tracks} t
                    WHERE {' AND '.join(where)}
                      AND NOT EXISTS (SELECT 1 FROM excluded e WHERE e.id = t.id)
                    ORDER BY t.popularity DESC, t.id LIMIT ?""",
                params + [int(limit)],
            ).df()
        return self._to_tracks(df)
