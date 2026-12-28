# app/services/cleaning.py
"""
Rules that decide which archive tracks SISMA uses.

Nothing is deleted: build_decisions() labels every archive track, the labels are
saved to data/working/cleaning/decisions.csv (scripts/clean_dataset.py) and
DataStore keeps the rows labelled "keep". Set SISMA_CLEAN=0 to load everything.
"""
from __future__ import annotations

import re
import tempfile
from pathlib import Path
from typing import Dict, List, Optional

import duckdb
import numpy as np
import pandas as pd

from scripts.deduplicate_tracks_and_artists import normalize_text

from .genre_builder import parse_list

MIN_POPULARITY = 15    # below this a track is always dropped
KNOWN_POPULARITY = 30  # from here on it is always kept
MIN_GENRE_PERCENTILE = 40
MIN_GENRE_SIZE = 50
SPEECH_THRESHOLD = 0.66  # above this Spotify considers a track spoken word

SPEECH_IN_COMEDY = 0.33  # comedians also record songs
SAME_RECORDING_MS = 3000
BLOCKS = 16

SPOKEN_GENRES = re.compile(
    r"hoerspiel|horspiel|audiobook|barnsagor|barnasogur|cuento infantile|histoire pour enfants|children's story"
    r"|^(?:spoken word|reading|oratory|guidance|guided meditation|german literature)$")
# Only their mostly spoken tracks are dropped.
COMEDY_GENRES = re.compile(
    r"^(?:poetry|slam poetry|experimental poetry|drama"
    r"|(?:(?:new|deep|black|clean|british|canadian|latino|australian) )?comedy)$")
KIDS_NOISE_GENRES = re.compile(
    r"children's (?:music|folk|choir)|kindermusik|kinderchor|kinderlied|barnmusik|barnemusikk|barnalog"
    r"|pour enfant|voor kinderen|infantil|kids dance|nursery|lullaby"
    r"|^(?:sleep|asmr|white noise|black noise|environmental|water|sound|binaural|brain waves|sound effects)$")
RAP_GENRES = re.compile(r"\b(?:hip hop|rap|trap|drill|grime)\b")
ITALIAN_GENRES = re.compile(r"\bitalian|italiano|italiana")
# Here the main artist is usually the composer: performers tell versions apart.
CLASSICAL_GENRES = re.compile(
    r"^(?:.* )?(?:classical(?: era| performance| piano)?|baroque|renaissance|opera|romanticism|impressionism"
    r"|(?:early |late |post-)?romantic era|early modern classical)$")

_ALTERNATE = re.compile(r"\b(?:live|karaoke|instrumental|acoustic|acustica|demo|session|unplugged|dal vivo|en vivo|ao vivo)\b", re.I)
_REMIX = re.compile(r"\b(?:remix|rmx|mixed|\w+ mix|rework|bootleg|mashup)\b", re.I)
_PART = re.compile(r"\b(?:pt|part|parte|teil|act|op|no|nr|vol|episode|chapter)\b\.?\s*(\d+|[ivx]+)\b", re.I)

# Titles that normalisation leaves alone: most of them, so worth a shortcut.
_PLAIN = re.compile(r"[a-z']+(?: [a-z']+)*")
_SPECIAL = re.compile(
    r"\b(?:feat|ft|featuring|remix|rmx|mixed|mix|rework|bootleg|mashup|pt|part|parte|teil|act|op|no|nr|vol|episode|chapter)\b")


def song_key(name: str, artist: str) -> str:
    """Same song by the same artist -> same key, whatever the edition.

    Covers by other artists get another key, and so do remixes and numbered parts.
    """
    name = str(name)
    raw = " ".join(name.split()).lower()
    if _PLAIN.fullmatch(raw) and not _SPECIAL.search(raw):
        return f"{raw}#|{artist}"
    title = raw if _REMIX.search(name) else (normalize_text(name) or raw)
    parts = ",".join(p.lower() for p in _PART.findall(name))
    return f"{title}#{parts}|{artist}"


class SongIndex:
    """Songs already present, found by title and by any artist in common.

    The catalog lists the artists of a song in no particular order, so the first one is not enough.
    """

    def __init__(self) -> None:
        self._ids: set = set()
        self._artists: Dict[str, List[set]] = {}

    def add(self, track_id: str, name: str, artist_ids: List[str]) -> None:
        self._ids.add(track_id)
        self._artists.setdefault(song_key(name, ""), []).append(set(artist_ids))

    def has(self, track_id: str, name: str, artist_ids: List[str], composers: set = frozenset()) -> bool:
        if track_id in self._ids:
            return True
        wanted = set(artist_ids)
        if wanted & composers:  # classical: other performers are another recording
            return wanted in self._artists.get(song_key(name, ""), [])
        return any(wanted & a for a in self._artists.get(song_key(name, ""), []))

    def has_same(self, track_id: str, name: str, artist_ids: List[str]) -> bool:
        """The same title by exactly the same artists."""
        return track_id in self._ids or set(artist_ids) in self._artists.get(song_key(name, ""), [])


def _key_artist(ids: List[str], composers: set) -> str:
    if not ids:
        return ""
    return "+".join(sorted(ids)) if ids[0] in composers else ids[0]


def catalog_editions(catalog_parquet: Path, main_artists, composers: set, ids, titles: Optional[pd.DataFrame] = None):
    """
    titles: columns main (artist id) and name. With it, only the songs that start like
    one of these are read: much faster than whole discographies.

    What the catalog knows about every song by the given artists, by song key:
    popularity (best edition), year (first release), live_id/live_ms (id and
    duration of the most popular studio edition).
    Also returns the current popularity of the given track ids.
    """
    path = str(catalog_parquet).replace("'", "''")
    con = duckdb.connect()
    # Pandas needs the rest; beyond this DuckDB spills to a temporary folder.
    con.execute("SET memory_limit = '1GB'")
    con.execute("SET temp_directory = '" + tempfile.gettempdir().replace("'", "''") + "/sisma_duckdb'")
    con.execute("SET preserve_insertion_order = false")
    con.register("mains", pd.DataFrame({"main": sorted(main_artists)}))
    con.register("composers", pd.DataFrame({"main": sorted(composers)}, dtype="object"))
    con.register("wanted", pd.DataFrame({"id": list(ids)}))
    same_start = ""
    if titles is not None:
        con.register("titles", titles[["main", "name"]])
        same_start = "SEMI JOIN (SELECT main, lower(substr(trim(name), 1, 4)) AS start FROM titles) s ON c.main = s.main AND lower(substr(trim(c.name), 1, 4)) = s.start"
    con.execute(f"""
        CREATE TEMP TABLE t AS SELECT *, hash(artist, name) AS k FROM (
        SELECT id, name, popularity::UTINYINT AS popularity, duration_ms,
               CASE WHEN main IN (SELECT main FROM composers) THEN id_artists ELSE main END AS artist,
               CASE WHEN y BETWEEN 1900 AND 2100 THEN y::SMALLINT END AS y
        FROM (SELECT *, substr(id_artists, 3, 22) AS main,
                     try_cast(substr(release_date, 1, 4) AS INTEGER) AS y
              FROM read_parquet('{path}') WHERE popularity >= 1 AND name IS NOT NULL) c
        SEMI JOIN mains USING (main) {same_start})""")
    own = con.execute("SELECT id, popularity FROM t SEMI JOIN wanted USING (id)").df()
    # Aggregate on integers only (title hash, row number): with strings this
    # needs several GB of memory.
    con.execute("CREATE TEMP TABLE best AS SELECT k, max(popularity) AS popularity, count(*) AS n, "
                "min(y) AS y1, arg_max(rowid, popularity) AS r FROM t GROUP BY k")
    con.execute("CREATE TEMP TABLE years AS SELECT k, count(*) FILTER (WHERE y = y1) AS same, "
                "min(y) FILTER (WHERE y > y1) AS later FROM t JOIN best USING (k) GROUP BY k")
    con.execute("CREATE TEMP TABLE songs AS "
                "SELECT t.artist, t.name, b.popularity, b.n, t.id AS live_id, t.duration_ms AS live_ms, "
                "b.y1, CASE WHEN same >= 2 THEN b.y1 ELSE later END AS y2 "
                "FROM best b JOIN years USING (k) JOIN t ON t.rowid = b.r")
    for table in ("t", "best", "years"):
        con.execute(f"DROP TABLE {table}")
    # A song belongs to one artist, so artists can be processed in blocks.
    blocks = [
        _merge_editions(con.execute(f"SELECT * FROM songs WHERE hash(artist) % {BLOCKS} = {b}").df())
        for b in range(BLOCKS)
    ]
    con.close()
    return pd.concat(blocks), own.drop_duplicates("id").set_index("id")["popularity"]


def _merge_editions(df: pd.DataFrame) -> pd.DataFrame:
    """One row per title -> one row per song key."""
    artists = [a if len(a) == 22 else "+".join(sorted(re.findall(r'"([^"]+)"', a))) for a in df["artist"]]
    df["key"] = [song_key(n, a) for n, a in zip(df["name"], artists)]

    out = df.groupby("key").agg(popularity=("popularity", "max"), n=("n", "sum"), oldest=("y1", "min"))
    # One wrong date in the catalog must not move a song: with three or more
    # editions the second oldest decides.
    years = pd.concat([df[["key", "y1"]].rename(columns={"y1": "y"}), df[["key", "y2"]].rename(columns={"y2": "y"})])
    years = years.dropna().sort_values(["key", "y"])
    second = years[years.groupby("key").cumcount() == 1].set_index("key")["y"]
    out["year"] = second.reindex(out.index).where(out["n"] >= 3).fillna(out["oldest"])

    studio = df[~df["name"].map(lambda n: bool(_ALTERNATE.search(n))).astype(bool)]
    studio = studio.sort_values("popularity", ascending=False).drop_duplicates("key").set_index("key")
    return out[["popularity", "year"]].join(studio[["live_id", "live_ms"]])


def release_year(dates: pd.Series) -> pd.Series:
    """Year of "1985", "1985-03" and "1985-03-21"; 0 if unknown."""
    return pd.to_numeric(dates.astype(str).str[:4], errors="coerce").fillna(0).astype(int)


def build_decisions(tracks: pd.DataFrame, artists: pd.DataFrame, catalog_parquet: Optional[Path]) -> pd.DataFrame:
    """
    Labels each track: no_genre, spoken, kids_noise, duplicate, unknown or keep.
    Also gives the 2025 popularity and the year of the oldest edition of the song.
    """
    genres: Dict[str, List[str]] = {
        a: gs for a, gs in zip(artists["id"].astype(str), artists["genres"].map(parse_list)) if gs}

    def matching(pattern) -> set:
        return {a for a, gs in genres.items() if any(pattern.search(g.lower()) for g in gs)}

    spoken, kids, rap = matching(SPOKEN_GENRES), matching(KIDS_NOISE_GENRES), matching(RAP_GENRES)
    comedy = matching(COMEDY_GENRES)
    italian, composers = matching(ITALIAN_GENRES), matching(CLASSICAL_GENRES)

    df = tracks[["id", "name", "artists", "id_artists", "duration_ms"]].copy().reset_index(drop=True)
    df["name"] = df["name"].fillna("").astype(str)
    ids = df["id_artists"].map(parse_list)
    main = ids.map(lambda x: x[0] if x else "")
    df["original_year"] = release_year(tracks["release_date"]).to_numpy()
    df["original_popularity"] = pd.to_numeric(tracks["popularity"], errors="coerce").fillna(0).astype(int).to_numpy()
    df["song"] = [song_key(n, _key_artist(i, composers)) for n, i in zip(df["name"], ids)]

    if catalog_parquet is not None:
        editions, own = catalog_editions(
            catalog_parquet, set(main) - {""}, composers & set(main), df["id"])
        # Not in the 2025 catalog above popularity 0: nobody plays it any more.
        df["popularity"] = df["song"].map(editions["popularity"]).fillna(0).astype(int)
        catalog_year = df["song"].map(editions["year"])
        own = df["id"].map(own).fillna(0)
        same = (df["song"].map(editions["live_ms"]) - pd.to_numeric(df["duration_ms"])).abs() <= SAME_RECORDING_MS
        df["use_id"] = df["song"].map(editions["live_id"]).where((own == 0) & same).fillna(df["id"])
    else:
        df["popularity"] = df["original_popularity"]
        catalog_year = pd.Series(np.nan, index=df.index)
        own = df["original_popularity"]
        df["use_id"] = df["id"]
    alive = (own > 0) | (df["use_id"] != df["id"])

    archive_year = df["original_year"].where(df["original_year"] > 0)
    oldest = archive_year.groupby(df["song"]).transform("min")
    year = catalog_year.fillna(oldest)
    df["year"] = pd.concat([year, archive_year], axis=1).min(axis=1).fillna(0).astype(int)

    track_genres = ids.map(lambda x: {g for a in x for g in genres.get(a, [])})
    speechiness = pd.to_numeric(tracks["speechiness"], errors="coerce").reset_index(drop=True)
    is_rap = ids.map(lambda x: any(a in rap for a in x)).astype(bool)

    df["status"] = "keep"
    def label(mask, status):
        df.loc[mask & (df["status"] == "keep"), "status"] = status

    label(track_genres.map(len) == 0, "no_genre")
    talking = (speechiness > SPEECH_THRESHOLD) & ~is_rap & (df["popularity"] < 50)  # e.g. a cappella hits
    label(main.isin(spoken) | (main.isin(comedy) & (speechiness > SPEECH_IN_COMEDY)) | talking, "spoken")
    label(main.isin(kids), "kids_noise")

    # One edition per song: studio versions first, then those still played today.
    live = df[df["status"] == "keep"].assign(
        alt=df["name"].map(lambda n: bool(_ALTERNATE.search(n))), dead=~alive, own=own)
    live = live.sort_values(["alt", "dead", "own", "original_popularity", "id"], ascending=[True, True, False, False, True])
    label(df.index.isin(live.index[live.duplicated("song")]), "duplicate")

    # Between the two thresholds popularity is relative to the genre: a track
    # passes if it does in any of its genres.
    kept = df[df["status"] == "keep"]
    overall = kept["popularity"].rank(pct=True) * 100
    by_genre = pd.DataFrame({"p": kept["popularity"], "g": track_genres[kept.index].map(sorted)}).explode("g")
    grouped = by_genre.groupby("g")["p"]
    pct = (grouped.rank(pct=True) * 100)[(grouped.transform("size") >= MIN_GENRE_SIZE).to_numpy()]
    best = pct.groupby(level=0).max().reindex(kept.index).fillna(overall)
    df["genre_percentile"] = best.round(1)
    known = (kept["popularity"] >= MIN_POPULARITY) & (
        (kept["popularity"] >= KNOWN_POPULARITY) | (best >= MIN_GENRE_PERCENTILE) | main[kept.index].isin(italian))
    label(df.index.isin(kept.index[~known]), "unknown")

    return df[["id", "use_id", "status", "name", "artists", "popularity", "original_popularity",
               "year", "original_year", "genre_percentile"]]


def apply_decisions(tracks: pd.DataFrame, decisions: pd.DataFrame) -> pd.DataFrame:
    """Rows to use, with current id and popularity and a clean_year column. Tracks
    without a decision (added after the last cleaning) are kept as they are."""
    d = decisions.drop_duplicates("id").set_index("id")
    status = tracks["id"].map(d["status"])
    out = tracks[status.isna() | (status == "keep")].copy()
    out["popularity"] = out["id"].map(d["popularity"]).fillna(pd.to_numeric(out["popularity"], errors="coerce"))
    out["clean_year"] = out["id"].map(d["year"])
    out["id"] = out["id"].map(d["use_id"]).fillna(out["id"])
    return out
