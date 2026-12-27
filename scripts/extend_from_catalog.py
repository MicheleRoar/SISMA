# scripts/extend_from_catalog.py
"""
Adds the recent tracks of the local catalog to SISMA, with the cleaning rules.

    python scripts/extend_from_catalog.py --dry-run
    python scripts/extend_from_catalog.py

Songs already in SISMA are skipped. Recent songs get more plays, so the thresholds are higher
than for the archive: 55 gives about as many well-known songs per year. The result is an extension batch, listed in
the Extender page, where it can be switched off. Run clean_dataset.py first.
"""
import argparse
import json
import sys
import tempfile
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import duckdb
import pandas as pd

from app.services import cleaning
from app.services.catalog import HAND_GENRES_CSV, Catalog, _artists_csv
from app.services.extensions import ARTIST_COLUMNS, SOURCE_COLUMN, TRACK_COLUMNS, load_active, write_batch
from app.services.genre_builder import parse_list

DATA = PROJECT_ROOT / "data"
CATALOG = DATA / "processed" / "tracks_sisma.parquet"
CATALOG_ARTISTS = DATA / "processed" / "artists.csv"
ARCHIVE = DATA / "archive"
DECISIONS = DATA / "working" / "cleaning" / "decisions.csv"
EXTENSIONS = ARCHIVE / "extensions"


def _connect():
    con = duckdb.connect()
    con.execute("SET memory_limit = '1GB'")
    con.execute("SET temp_directory = '" + tempfile.gettempdir().replace("'", "''") + "/sisma_duckdb'")
    con.execute("SET preserve_insertion_order = false")
    return con


def candidates(year_from: int, year_to: int, min_popularity: int, italian_min: int):
    """(tracks, artists with genres) released in the period and popular enough."""
    path = str(CATALOG).replace("'", "''")
    con = _connect()
    # The archive genres win: regions and filters use that vocabulary.
    con.execute(f"""CREATE TEMP TABLE genres AS
        SELECT id, arg_min(genres, src) AS genres FROM (
            SELECT id, genres, 0 AS src FROM {_artists_csv(ARCHIVE / 'artists.csv')} WHERE genres <> '[]'
            UNION ALL SELECT id, genres, 1 FROM {_artists_csv(CATALOG_ARTISTS)} WHERE genres <> '[]'
            UNION ALL SELECT id, genres, 2 FROM {_artists_csv(HAND_GENRES_CSV)})
        GROUP BY id""")
    con.execute(f"""CREATE TEMP TABLE c AS
        SELECT id, name, id_artists, popularity, release_date, speechiness, duration_ms, substr(id_artists, 3, 22) AS main
        FROM read_parquet('{path}')
        WHERE popularity >= {min(min_popularity, italian_min)} AND tempo > 0 AND name IS NOT NULL
          AND try_cast(substr(release_date, 1, 4) AS INTEGER) BETWEEN {year_from} AND {year_to}""")
    tracks = con.execute(f"""SELECT c.* EXCLUDE (main) FROM c LEFT JOIN genres g ON g.id = c.main
        WHERE popularity >= {min_popularity} OR regexp_matches(g.genres, '{cleaning.ITALIAN_GENRES.pattern}')""").df()
    tracks["id_artists"] = tracks["id_artists"].map(lambda v: str(json.loads(v)))
    con.execute("DROP TABLE c")
    ids = pd.DataFrame({"id": pd.unique(tracks["id_artists"].map(parse_list).explode().dropna())})
    con.register("ids", ids)
    artists = con.execute("SELECT id, genres FROM genres SEMI JOIN ids USING (id)").df()
    con.close()
    return tracks, artists


def existing_songs() -> cleaning.SongIndex:
    decisions = pd.read_csv(DECISIONS, usecols=["id", "use_id", "status"])
    kept = decisions[decisions["status"] == "keep"].set_index("id")["use_id"]
    base = pd.read_csv(ARCHIVE / "tracks.csv", usecols=["id", "name", "id_artists"])
    base = base[base["id"].isin(kept.index)]
    base["id"] = base["id"].map(kept)
    ext, _, _ = load_active(EXTENSIONS)
    if len(ext):
        base = pd.concat([base, ext[["id", "name", "id_artists"]]])
    index = cleaning.SongIndex()
    for track_id, name, ids in zip(base["id"], base["name"], base["id_artists"]):
        index.add(track_id, name, parse_list(ids))
    return index


def select(args) -> pd.DataFrame:
    tracks, artists = candidates(args.year_from, args.year_to, args.min_popularity, args.italian_min)
    tracks = tracks.reset_index(drop=True)
    print(f"{len(tracks):,} candidati nel catalogo", flush=True)
    decisions = cleaning.build_decisions(tracks.assign(artists=""), artists, CATALOG)
    composers = {a for a, g in zip(artists["id"], artists["genres"].map(parse_list))
                 if any(cleaning.CLASSICAL_GENRES.search(x.lower()) for x in g)}
    base_artists = pd.read_csv(ARCHIVE / "artists.csv", usecols=["id", "genres"])
    base_artists = base_artists[base_artists["genres"] != "[]"]
    composers |= {a for a, g in zip(base_artists["id"], base_artists["genres"].map(parse_list))
                  if any(cleaning.CLASSICAL_GENRES.search(x.lower()) for x in g)}
    index = existing_songs()
    present = pd.Series([index.has(u, n, parse_list(i), composers) for u, n, i in
                         zip(decisions["use_id"], tracks["name"], tracks["id_artists"])], index=decisions.index)
    decisions.loc[present & (decisions["status"] == "keep"), "status"] = "present"
    # The same song can also appear twice among the new ones, with its artists in another order.
    keep = decisions[decisions["status"] == "keep"].sort_values("popularity", ascending=False)
    fresh = cleaning.SongIndex()
    for row, use_id, name, ids in zip(keep.index, keep["use_id"], tracks.loc[keep.index, "name"], tracks.loc[keep.index, "id_artists"]):
        ids = parse_list(ids)
        if fresh.has(use_id, name, ids, composers):
            decisions.loc[row, "status"] = "duplicate"
        else:
            fresh.add(use_id, name, ids)
    return decisions


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--from", dest="year_from", type=int, default=2021)
    p.add_argument("--to", dest="year_to", type=int, default=2025)
    p.add_argument("--min-popularity", type=int, default=55)
    p.add_argument("--italian-min", type=int, default=30)
    p.add_argument("--dry-run", action="store_true", help="only print the numbers")
    p.add_argument("--save-decisions", help=argparse.SUPPRESS)
    args = p.parse_args()
    for f in (CATALOG, CATALOG_ARTISTS, DECISIONS):
        if not f.is_file():
            sys.exit(f"File non trovato: {f}")

    start = time.time()
    decisions = select(args)
    labels = {"keep": "nuovi", "present": "già in SISMA", "duplicate": "ripetizioni", "spoken": "parlato e audiolibri",
              "kids_noise": "bambini, sonno, rumore", "unknown": "sconosciuti", "no_genre": "senza genere"}
    counts = decisions["status"].value_counts()
    for status, label in labels.items():
        print(f"  {label:<28}{counts.get(status, 0):>9,}")
    if args.save_decisions:
        decisions.to_pickle(args.save_decisions)
    keep = decisions[decisions["status"] == "keep"].drop_duplicates("use_id").set_index("use_id")
    if args.dry_run or keep.empty:
        return

    catalog = Catalog(CATALOG, CATALOG_ARTISTS, ARCHIVE / "artists.csv")
    tracks = catalog.tracks_by_id(keep.index)
    tracks = tracks[tracks["tempo"].notna()]
    tracks["popularity"] = tracks["id"].map(keep["popularity"])
    tracks["clean_year"] = tracks["id"].map(keep["year"])
    tracks[SOURCE_COLUMN] = "catalog"
    artists = catalog.artists_by_id({a for ids in tracks["id_artists"] for a in ids})
    artists = pd.DataFrame([a for a in artists.values() if a["genres"]], columns=ARTIST_COLUMNS)
    batch = write_batch(EXTENSIONS, tracks, artists,
                        f"Catalogo locale {args.year_from}-{args.year_to}, popolarità da {args.min_popularity}")
    print(f"Estensione {batch['id']}: {batch['tracks']:,} brani, {batch['artists']:,} artisti ({time.time() - start:.0f} s)")


if __name__ == "__main__":
    main()
