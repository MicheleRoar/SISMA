# scripts/build_sisma_duckdb.py

import ast
from pathlib import Path
from datetime import datetime

import duckdb
import pandas as pd
import numpy as np


# ============================================================
# PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DEDUP_DIR = PROJECT_ROOT / "data" / "working" / "dedup"
DATABASE_DIR = PROJECT_ROOT / "database"
DATABASE_PATH = DATABASE_DIR / "sisma_core.duckdb"
LOG_DIR = PROJECT_ROOT / "data" / "archive" / "duckdb_build_logs"

TRACKS_INPUT = DEDUP_DIR / "tracks_deduplicated.csv"
ARTISTS_INPUT = DEDUP_DIR / "artists_filtered.csv"
TRACK_ID_MAP_INPUT = DEDUP_DIR / "track_id_map.csv"

DATABASE_DIR.mkdir(parents=True, exist_ok=True)
LOG_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# HELPERS
# ============================================================

def parse_listish(value):
    """
    Parses values like:
    - "['id1', 'id2']"
    - "id1"
    - NaN
    into a clean Python list.
    """

    if value is None:
        return []

    if isinstance(value, list):
        return [str(v).strip() for v in value if str(v).strip()]

    if isinstance(value, float) and pd.isna(value):
        return []

    s = str(value).strip()

    if not s:
        return []

    try:
        parsed = ast.literal_eval(s)
        if isinstance(parsed, list):
            return [str(v).strip() for v in parsed if str(v).strip()]
    except Exception:
        pass

    return [s]


def clean_string(value):
    if pd.isna(value):
        return None

    value = str(value).strip()

    if not value or value.lower() == "nan":
        return None

    return value


def clean_numeric(series):
    return pd.to_numeric(series, errors="coerce")


def clean_bool(series):
    return pd.to_numeric(series, errors="coerce").fillna(0).astype(int)


def load_required_csv(path: Path, label: str) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"Missing {label}: {path}\n"
            f"Run scripts/deduplicate_tracks_and_artists.py first."
        )

    df = pd.read_csv(path)
    print(f"[INFO] loaded {label}: {len(df):,} rows")

    return df


# ============================================================
# PREPARE TABLES
# ============================================================

def prepare_tracks(tracks_df: pd.DataFrame) -> pd.DataFrame:
    df = tracks_df.copy()

    required = ["id", "name"]

    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"tracks_deduplicated.csv is missing columns: {missing}")

    # Rename to database-style primary key
    df = df.rename(columns={"id": "track_id"})

    # Standard expected columns
    expected_cols = [
        "track_id",
        "name",
        "popularity",
        "duration_ms",
        "explicit",
        "artists",
        "id_artists",
        "release_date",
        "danceability",
        "energy",
        "key",
        "loudness",
        "mode",
        "speechiness",
        "acousticness",
        "instrumentalness",
        "liveness",
        "valence",
        "tempo",
        "time_signature",
    ]

    for col in expected_cols:
        if col not in df.columns:
            df[col] = np.nan

    df = df[expected_cols].copy()

    # Clean basic fields
    df["track_id"] = df["track_id"].apply(clean_string)
    df["name"] = df["name"].apply(clean_string)
    df["release_date"] = df["release_date"].apply(clean_string)

    # Numeric fields
    numeric_cols = [
        "popularity",
        "duration_ms",
        "danceability",
        "energy",
        "key",
        "loudness",
        "mode",
        "speechiness",
        "acousticness",
        "instrumentalness",
        "liveness",
        "valence",
        "tempo",
        "time_signature",
    ]

    for col in numeric_cols:
        df[col] = clean_numeric(df[col])

    df["explicit"] = clean_bool(df["explicit"])

    # Remove invalid rows
    before = len(df)
    df = df[df["track_id"].notna()].copy()
    df = df.drop_duplicates(subset=["track_id"], keep="first").copy()

    print(f"[INFO] tracks valid: {len(df):,}")
    print(f"[INFO] tracks removed while preparing DB: {before - len(df):,}")

    return df


def prepare_artists(artists_df: pd.DataFrame) -> pd.DataFrame:
    df = artists_df.copy()

    required = ["id", "name"]

    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"artists_filtered.csv is missing columns: {missing}")

    df = df.rename(columns={"id": "artist_id"})

    expected_cols = [
        "artist_id",
        "name",
        "popularity",
        "followers",
        "genres",
    ]

    for col in expected_cols:
        if col not in df.columns:
            df[col] = np.nan

    df = df[expected_cols].copy()

    df["artist_id"] = df["artist_id"].apply(clean_string)
    df["name"] = df["name"].apply(clean_string)

    df["popularity"] = clean_numeric(df["popularity"])
    df["followers"] = clean_numeric(df["followers"])

    df["genres"] = df["genres"].apply(
        lambda x: str(parse_listish(x)) if parse_listish(x) else "[]"
    )

    before = len(df)
    df = df[df["artist_id"].notna()].copy()
    df = df.drop_duplicates(subset=["artist_id"], keep="first").copy()

    print(f"[INFO] artists valid: {len(df):,}")
    print(f"[INFO] artists removed while preparing DB: {before - len(df):,}")

    return df


def prepare_track_artists(tracks_df: pd.DataFrame) -> pd.DataFrame:
    rows = []

    for _, row in tracks_df.iterrows():
        track_id = row.get("track_id")
        artist_ids = parse_listish(row.get("id_artists"))

        if not track_id:
            continue

        for order, artist_id in enumerate(artist_ids):
            artist_id = clean_string(artist_id)

            if not artist_id:
                continue

            rows.append(
                {
                    "track_id": track_id,
                    "artist_id": artist_id,
                    "artist_order": order,
                }
            )

    out = pd.DataFrame(rows)

    if out.empty:
        out = pd.DataFrame(columns=["track_id", "artist_id", "artist_order"])

    out = out.drop_duplicates(
        subset=["track_id", "artist_id", "artist_order"],
        keep="first",
    ).copy()

    print(f"[INFO] track_artists rows: {len(out):,}")

    return out




# ============================================================
# STRICT INTEGRITY CLEANUP
# ============================================================

def remove_tracks_with_missing_artist_links(
    tracks: pd.DataFrame,
    artists: pd.DataFrame,
    track_artists: pd.DataFrame,
    track_id_map: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    SISMA is designed to work on clean, playlist-ready tracks.

    If a track references at least one artist_id that is not present in the
    artists table, the whole track is removed instead of reconstructing the
    missing artist. These cases are usually noisy duplicates, alternate
    versions, karaoke/tribute tracks, incomplete Spotify metadata, or
    collaboration entities that are not useful for SISMA.

    Outputs diagnostic CSV logs under data/archive/duckdb_build_logs/.
    """

    tracks = tracks.copy()
    artists = artists.copy()
    track_artists = track_artists.copy()
    track_id_map = track_id_map.copy()

    if track_artists.empty:
        print("[INFO] strict artist-link cleanup skipped: track_artists is empty")
        return tracks, track_artists, track_id_map

    tracks["track_id"] = tracks["track_id"].astype(str)
    artists["artist_id"] = artists["artist_id"].astype(str)
    track_artists["track_id"] = track_artists["track_id"].astype(str)
    track_artists["artist_id"] = track_artists["artist_id"].astype(str)

    valid_artist_ids = set(artists["artist_id"].dropna())

    dangling_links = track_artists[
        ~track_artists["artist_id"].isin(valid_artist_ids)
    ].copy()

    tracks_with_dangling_artists = set(dangling_links["track_id"].dropna())

    print(f"[INFO] dangling track-artist links: {len(dangling_links):,}")
    print(
        f"[INFO] tracks with at least one missing artist: "
        f"{len(tracks_with_dangling_artists):,}"
    )

    if not tracks_with_dangling_artists:
        return tracks, track_artists, track_id_map

    removed_tracks = tracks[
        tracks["track_id"].isin(tracks_with_dangling_artists)
    ].copy()

    removed_track_artists = track_artists[
        track_artists["track_id"].isin(tracks_with_dangling_artists)
    ].copy()

    # Detailed logs for audit/debugging.
    dangling_links.to_csv(
        LOG_DIR / "dangling_track_artist_links.csv",
        index=False,
    )
    removed_track_artists.to_csv(
        LOG_DIR / "track_artist_links_removed_due_to_missing_artists.csv",
        index=False,
    )
    removed_tracks.to_csv(
        LOG_DIR / "tracks_removed_due_to_missing_artists.csv",
        index=False,
    )

    missing_artist_summary = (
        dangling_links
        .groupby("artist_id", as_index=False)
        .agg(
            dangling_link_count=("track_id", "count"),
            affected_track_count=("track_id", "nunique"),
        )
        .sort_values(
            ["affected_track_count", "dangling_link_count"],
            ascending=False,
        )
    )
    missing_artist_summary.to_csv(
        LOG_DIR / "missing_artists_summary.csv",
        index=False,
    )

    tracks_before = len(tracks)
    track_artists_before = len(track_artists)

    tracks = tracks[
        ~tracks["track_id"].isin(tracks_with_dangling_artists)
    ].copy()

    track_artists = track_artists[
        ~track_artists["track_id"].isin(tracks_with_dangling_artists)
    ].copy()

    print(
        f"[INFO] tracks removed due to missing artists: "
        f"{tracks_before - len(tracks):,}"
    )
    print(
        f"[INFO] track_artist rows removed with those tracks: "
        f"{track_artists_before - len(track_artists):,}"
    )

    # Keep track_id_map coherent with final tracks.
    valid_track_ids = set(tracks["track_id"].astype(str))
    before_map = len(track_id_map)

    if "canonical_track_id" in track_id_map.columns:
        track_id_map["canonical_track_id"] = track_id_map["canonical_track_id"].apply(clean_string)
        track_id_map = track_id_map[
            track_id_map["canonical_track_id"].astype(str).isin(valid_track_ids)
        ].copy()
    elif "track_id" in track_id_map.columns:
        track_id_map["track_id"] = track_id_map["track_id"].apply(clean_string)
        track_id_map = track_id_map[
            track_id_map["track_id"].astype(str).isin(valid_track_ids)
        ].copy()

    print(
        f"[INFO] track_id_map rows removed after strict cleanup: "
        f"{before_map - len(track_id_map):,}"
    )

    return tracks, track_artists, track_id_map

def prepare_track_id_map(track_id_map_df: pd.DataFrame) -> pd.DataFrame:
    df = track_id_map_df.copy()

    expected_cols = [
        "track_id",
        "track_name",
        "track_popularity",
        "main_artist_name_norm",
        "main_artist_id",
        "title_norm",
        "dup_cluster",
        "dup_cluster_size",
        "canonical_track_id",
        "canonical_track_name",
        "canonical_track_popularity",
        "is_duplicate_removed",
    ]

    for col in expected_cols:
        if col not in df.columns:
            df[col] = np.nan

    df = df[expected_cols].copy()

    string_cols = [
        "track_id",
        "track_name",
        "main_artist_name_norm",
        "main_artist_id",
        "title_norm",
        "dup_cluster",
        "canonical_track_id",
        "canonical_track_name",
    ]

    for col in string_cols:
        df[col] = df[col].apply(clean_string)

    numeric_cols = [
        "track_popularity",
        "dup_cluster_size",
        "canonical_track_popularity",
    ]

    for col in numeric_cols:
        df[col] = clean_numeric(df[col])

    df["is_duplicate_removed"] = df["is_duplicate_removed"].astype(str).str.lower().isin(
        ["true", "1", "yes"]
    )

    df = df[df["track_id"].notna()].copy()

    print(f"[INFO] track_id_map rows: {len(df):,}")

    return df


# ============================================================
# DATABASE
# ============================================================

def create_schema(con: duckdb.DuckDBPyConnection):
    con.execute("DROP TABLE IF EXISTS tracks")
    con.execute("DROP TABLE IF EXISTS artists")
    con.execute("DROP TABLE IF EXISTS track_artists")
    con.execute("DROP TABLE IF EXISTS track_id_map")
    con.execute("DROP TABLE IF EXISTS build_metadata")

    con.execute("""
        CREATE TABLE tracks (
            track_id VARCHAR PRIMARY KEY,
            name VARCHAR,
            popularity DOUBLE,
            duration_ms DOUBLE,
            explicit INTEGER,
            artists VARCHAR,
            id_artists VARCHAR,
            release_date VARCHAR,
            danceability DOUBLE,
            energy DOUBLE,
            key DOUBLE,
            loudness DOUBLE,
            mode DOUBLE,
            speechiness DOUBLE,
            acousticness DOUBLE,
            instrumentalness DOUBLE,
            liveness DOUBLE,
            valence DOUBLE,
            tempo DOUBLE,
            time_signature DOUBLE
        )
    """)

    con.execute("""
        CREATE TABLE artists (
            artist_id VARCHAR PRIMARY KEY,
            name VARCHAR,
            popularity DOUBLE,
            followers DOUBLE,
            genres VARCHAR
        )
    """)

    con.execute("""
        CREATE TABLE track_artists (
            track_id VARCHAR,
            artist_id VARCHAR,
            artist_order INTEGER,
            PRIMARY KEY (track_id, artist_id, artist_order)
        )
    """)

    con.execute("""
        CREATE TABLE track_id_map (
            track_id VARCHAR,
            track_name VARCHAR,
            track_popularity DOUBLE,
            main_artist_name_norm VARCHAR,
            main_artist_id VARCHAR,
            title_norm VARCHAR,
            dup_cluster VARCHAR,
            dup_cluster_size DOUBLE,
            canonical_track_id VARCHAR,
            canonical_track_name VARCHAR,
            canonical_track_popularity DOUBLE,
            is_duplicate_removed BOOLEAN
        )
    """)

    con.execute("""
        CREATE TABLE build_metadata (
            key VARCHAR,
            value VARCHAR
        )
    """)


def insert_dataframe(con: duckdb.DuckDBPyConnection, table_name: str, df: pd.DataFrame):
    con.register("tmp_df", df)
    con.execute(f"INSERT INTO {table_name} SELECT * FROM tmp_df")
    con.unregister("tmp_df")


def create_indexes(con: duckdb.DuckDBPyConnection):
    con.execute("CREATE INDEX IF NOT EXISTS idx_tracks_name ON tracks(name)")
    con.execute("CREATE INDEX IF NOT EXISTS idx_tracks_tempo ON tracks(tempo)")
    con.execute("CREATE INDEX IF NOT EXISTS idx_tracks_energy ON tracks(energy)")
    con.execute("CREATE INDEX IF NOT EXISTS idx_tracks_valence ON tracks(valence)")
    con.execute("CREATE INDEX IF NOT EXISTS idx_artists_name ON artists(name)")
    con.execute("CREATE INDEX IF NOT EXISTS idx_track_artists_track ON track_artists(track_id)")
    con.execute("CREATE INDEX IF NOT EXISTS idx_track_artists_artist ON track_artists(artist_id)")


def run_quality_checks(con: duckdb.DuckDBPyConnection):
    print("\n============================================================")
    print("QUALITY CHECKS")
    print("============================================================")

    checks = {
        "tracks": "SELECT COUNT(*) FROM tracks",
        "artists": "SELECT COUNT(*) FROM artists",
        "track_artists": "SELECT COUNT(*) FROM track_artists",
        "tracks_without_audio_features": """
            SELECT COUNT(*)
            FROM tracks
            WHERE danceability IS NULL
               OR energy IS NULL
               OR valence IS NULL
               OR tempo IS NULL
        """,
        "track_artist_links_missing_track": """
            SELECT COUNT(*)
            FROM track_artists ta
            LEFT JOIN tracks t ON ta.track_id = t.track_id
            WHERE t.track_id IS NULL
        """,
        "track_artist_links_missing_artist": """
            SELECT COUNT(*)
            FROM track_artists ta
            LEFT JOIN artists a ON ta.artist_id = a.artist_id
            WHERE a.artist_id IS NULL
        """,
    }

    for name, query in checks.items():
        value = con.execute(query).fetchone()[0]
        print(f"{name}: {value:,}")


def write_metadata(
    con: duckdb.DuckDBPyConnection,
    tracks_df: pd.DataFrame,
    artists_df: pd.DataFrame,
    track_artists_df: pd.DataFrame,
    track_id_map_df: pd.DataFrame,
):
    metadata = pd.DataFrame(
        [
            {"key": "built_at", "value": datetime.now().isoformat(timespec="seconds")},
            {"key": "source_tracks", "value": str(TRACKS_INPUT)},
            {"key": "source_artists", "value": str(ARTISTS_INPUT)},
            {"key": "source_track_id_map", "value": str(TRACK_ID_MAP_INPUT)},
            {"key": "tracks_rows", "value": str(len(tracks_df))},
            {"key": "artists_rows", "value": str(len(artists_df))},
            {"key": "track_artists_rows", "value": str(len(track_artists_df))},
            {"key": "track_id_map_rows", "value": str(len(track_id_map_df))},
        ]
    )

    insert_dataframe(con, "build_metadata", metadata)


# ============================================================
# MAIN
# ============================================================

def main():
    print("\n============================================================")
    print("BUILD SISMA DUCKDB FROM DEDUPLICATED FILES")
    print("============================================================")

    tracks_raw = load_required_csv(TRACKS_INPUT, "deduplicated tracks")
    artists_raw = load_required_csv(ARTISTS_INPUT, "filtered artists")
    track_id_map_raw = load_required_csv(TRACK_ID_MAP_INPUT, "track id map")

    tracks = prepare_tracks(tracks_raw)
    artists = prepare_artists(artists_raw)
    track_artists = prepare_track_artists(tracks)
    track_id_map = prepare_track_id_map(track_id_map_raw)

    tracks, track_artists, track_id_map = remove_tracks_with_missing_artist_links(
        tracks=tracks,
        artists=artists,
        track_artists=track_artists,
        track_id_map=track_id_map,
    )

    print("\n============================================================")
    print("WRITING DATABASE")
    print("============================================================")

    con = duckdb.connect(str(DATABASE_PATH))

    create_schema(con)

    insert_dataframe(con, "tracks", tracks)
    insert_dataframe(con, "artists", artists)
    insert_dataframe(con, "track_artists", track_artists)
    insert_dataframe(con, "track_id_map", track_id_map)

    write_metadata(
        con=con,
        tracks_df=tracks,
        artists_df=artists,
        track_artists_df=track_artists,
        track_id_map_df=track_id_map,
    )

    create_indexes(con)
    run_quality_checks(con)

    con.close()

    print("\n============================================================")
    print("DONE")
    print("============================================================")
    print(f"[INFO] DuckDB created/updated at: {DATABASE_PATH}")


if __name__ == "__main__":
    main()