import ast
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from rapidfuzz import fuzz


# ============================================================
# PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

ARCHIVE_DIR = PROJECT_ROOT / "data" / "archive"
OUTPUT_DIR = PROJECT_ROOT / "data" / "working" / "dedup"

ARCHIVE_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TRACKS_INPUT = ARCHIVE_DIR / "tracks.csv"
ARTISTS_INPUT = ARCHIVE_DIR / "artists.csv"

# ============================================================
# CONFIG
# ============================================================

FEATURE_COLS = [
    "danceability",
    "energy",
    "valence",
    "tempo",
    "loudness",
    "acousticness",
    "speechiness",
]

# Dedup tracks
TITLE_SIM_THRESHOLD = 88
FEATURE_DIST_THRESHOLD = 0.55
DURATION_DIFF_MAX_SEC = 8
YEAR_DIFF_MAX = None

# Very strict duplicate even with different artist metadata
STRICT_FEATURE_DIST_THRESHOLD = 0.12
STRICT_DURATION_DIFF_MAX_SEC = 3

BLOCK_TITLE_WORDS = 3
MAX_BLOCK_SIZE = 120


# ============================================================
# HELPERS
# ============================================================

def parse_listish(x):
    if x is None:
        return []

    if isinstance(x, list):
        return [str(v).strip() for v in x if str(v).strip()]

    if isinstance(x, float) and pd.isna(x):
        return []

    s = str(x).strip()

    if not s:
        return []

    try:
        out = ast.literal_eval(s)
        if isinstance(out, list):
            return [str(v).strip() for v in out if str(v).strip()]
    except Exception:
        pass

    return [s]


def strip_accents(s: str) -> str:
    s = unicodedata.normalize("NFKD", str(s))
    return "".join(ch for ch in s if not unicodedata.combining(ch))


def normalize_text(s: str) -> str:
    s = str(s or "").lower()
    s = strip_accents(s)

    s = re.sub(r"\([^)]*\)", " ", s)
    s = re.sub(r"\[[^\]]*\]", " ", s)

    s = re.sub(
        r"\s*-\s*(live|remaster(?:ed)?|version|acoustic|karaoke|instrumental|sanremo|radio edit|edit|deluxe).*$",
        "",
        s,
        flags=re.IGNORECASE,
    )

    s = re.sub(r"\b(feat|ft|featuring)\b.*$", "", s, flags=re.IGNORECASE)
    s = re.sub(r"[^a-z0-9\s']", " ", s)
    s = re.sub(r"\b(19|20)\d{2}\b", " ", s)
    s = re.sub(r"\s+", " ", s).strip()

    return s


def normalize_artist_name(s: str) -> str:
    s = str(s or "").lower().strip()
    s = strip_accents(s)
    s = s.replace("&", " and ")
    s = re.sub(r"\([^)]*\)", " ", s)
    s = re.sub(r"\[[^\]]*\]", " ", s)
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def extract_year(x):
    s = str(x or "").strip()

    if not s:
        return np.nan

    m = re.match(r"^(\d{4})", s)

    if not m:
        return np.nan

    return int(m.group(1))


def title_block_key(title_norm: str, n_words: int = BLOCK_TITLE_WORDS) -> str:
    words = str(title_norm).split()

    if not words:
        return ""

    return " ".join(words[:n_words])


def main_artist_name(artists_value):
    artists = parse_listish(artists_value)

    if not artists:
        return ""

    return normalize_artist_name(artists[0])


def main_artist_id(id_artists_value):
    ids = parse_listish(id_artists_value)

    if not ids:
        return ""

    return str(ids[0])


class UnionFind:
    def __init__(self, items):
        self.parent = {x: x for x in items}
        self.rank = {x: 0 for x in items}

    def find(self, x):
        p = self.parent[x]

        if p != x:
            self.parent[x] = self.find(p)

        return self.parent[x]

    def union(self, a, b):
        ra = self.find(a)
        rb = self.find(b)

        if ra == rb:
            return

        if self.rank[ra] < self.rank[rb]:
            self.parent[ra] = rb
        elif self.rank[ra] > self.rank[rb]:
            self.parent[rb] = ra
        else:
            self.parent[rb] = ra
            self.rank[ra] += 1


# ============================================================
# ARTISTS: ONLY EXACT ID DEDUPLICATION
# ============================================================

def deduplicate_artists_by_id(artists_df: pd.DataFrame) -> pd.DataFrame:
    """
    Deduplica sicura degli artisti:
    - nessun fuzzy matching
    - se lo stesso artist_id compare più volte, tiene la riga migliore
    """
    df = artists_df.copy()

    if "id" not in df.columns:
        raise ValueError("artists.csv must contain column: id")

    if "name" not in df.columns:
        raise ValueError("artists.csv must contain column: name")

    df["id"] = df["id"].astype(str)
    df["name"] = df["name"].astype(str)

    if "popularity" in df.columns:
        df["_popularity_sort"] = pd.to_numeric(df["popularity"], errors="coerce").fillna(0)
    else:
        df["_popularity_sort"] = 0

    if "followers" in df.columns:
        df["_followers_sort"] = pd.to_numeric(df["followers"], errors="coerce").fillna(0)
    else:
        df["_followers_sort"] = 0

    if "genres" in df.columns:
        df["_n_genres_sort"] = df["genres"].apply(lambda x: len(parse_listish(x)))
    else:
        df["_n_genres_sort"] = 0

    df["_name_valid_sort"] = df["name"].str.strip().ne("").astype(int)

    before = len(df)

    df = df.sort_values(
        by=[
            "id",
            "_popularity_sort",
            "_followers_sort",
            "_n_genres_sort",
            "_name_valid_sort",
        ],
        ascending=[
            True,
            False,
            False,
            False,
            False,
        ],
    )

    dedup = df.drop_duplicates(subset=["id"], keep="first").copy()

    dedup = dedup.drop(
        columns=[
            "_popularity_sort",
            "_followers_sort",
            "_n_genres_sort",
            "_name_valid_sort",
        ],
        errors="ignore",
    )

    print(f"[INFO] artists input: {before:,}")
    print(f"[INFO] artists after exact id deduplication: {len(dedup):,}")
    print(f"[INFO] duplicate artist-id rows removed: {before - len(dedup):,}")

    return dedup


# ============================================================
# TRACK PREPARATION
# ============================================================

def prepare_tracks(tracks_df: pd.DataFrame) -> pd.DataFrame:
    df = tracks_df.copy()

    required = ["id", "name", "duration_ms"]
    missing = [c for c in required if c not in df.columns]

    if missing:
        raise ValueError(f"tracks.csv is missing required columns: {missing}")

    df["id"] = df["id"].astype(str)
    df["name"] = df["name"].astype(str)

    if "artists" in df.columns:
        df["main_artist_name_norm"] = df["artists"].apply(main_artist_name)
    else:
        df["main_artist_name_norm"] = ""

    if "id_artists" in df.columns:
        df["main_artist_id"] = df["id_artists"].apply(main_artist_id)
    else:
        df["main_artist_id"] = ""

    if "release_date" in df.columns:
        df["release_year"] = df["release_date"].apply(extract_year)
    else:
        df["release_year"] = np.nan

    if "popularity" in df.columns:
        df["popularity"] = pd.to_numeric(df["popularity"], errors="coerce").fillna(0)
    else:
        df["popularity"] = 0

    if "explicit" in df.columns:
        df["explicit"] = pd.to_numeric(df["explicit"], errors="coerce").fillna(0)
    else:
        df["explicit"] = 0

    df["title_norm"] = df["name"].apply(normalize_text)
    df["title_block"] = df["title_norm"].apply(title_block_key)

    df["duration_sec"] = (
        pd.to_numeric(df["duration_ms"], errors="coerce") / 1000.0
    ).round(1)

    df["dur_bucket"] = (df["duration_sec"] // 10).astype("Int64")

    for col in FEATURE_COLS:
        if col not in df.columns:
            df[col] = np.nan

        df[col] = pd.to_numeric(df[col], errors="coerce")

    df["tempo_scaled"] = df["tempo"] / 200.0
    df["loudness_scaled"] = (df["loudness"] + 60.0) / 60.0

    df["f_danceability"] = df["danceability"]
    df["f_energy"] = df["energy"]
    df["f_valence"] = df["valence"]
    df["f_tempo"] = df["tempo_scaled"]
    df["f_loudness"] = df["loudness_scaled"]
    df["f_acousticness"] = df["acousticness"]
    df["f_speechiness"] = df["speechiness"]

    df = df[df["title_norm"] != ""].copy()
    df = df[df["duration_sec"].notna()].copy()

    return df


# ============================================================
# TRACK COMPARISON
# ============================================================

@dataclass
class PairScore:
    is_duplicate: bool
    title_sim: float
    feat_dist: float
    duration_diff: float
    year_diff: float
    artist_sim: float
    reason: str


def compute_feature_distance(row_a, row_b) -> float:
    va = np.array([
        row_a["f_danceability"],
        row_a["f_energy"],
        row_a["f_valence"],
        row_a["f_tempo"],
        row_a["f_loudness"],
        row_a["f_acousticness"],
        row_a["f_speechiness"],
    ], dtype=float)

    vb = np.array([
        row_b["f_danceability"],
        row_b["f_energy"],
        row_b["f_valence"],
        row_b["f_tempo"],
        row_b["f_loudness"],
        row_b["f_acousticness"],
        row_b["f_speechiness"],
    ], dtype=float)

    if np.isnan(va).any() or np.isnan(vb).any():
        return np.inf

    return float(np.linalg.norm(va - vb))


def same_main_artist(row_a, row_b) -> bool:
    id_a = str(row_a.get("main_artist_id", "") or "")
    id_b = str(row_b.get("main_artist_id", "") or "")

    if id_a and id_b and id_a == id_b:
        return True

    name_a = str(row_a.get("main_artist_name_norm", "") or "")
    name_b = str(row_b.get("main_artist_name_norm", "") or "")

    if name_a and name_b and name_a == name_b:
        return True

    return False


def artist_similarity(row_a, row_b) -> float:
    name_a = str(row_a.get("main_artist_name_norm", "") or "")
    name_b = str(row_b.get("main_artist_name_norm", "") or "")

    if not name_a or not name_b:
        return 0.0

    return max(
        fuzz.ratio(name_a, name_b),
        fuzz.token_sort_ratio(name_a, name_b),
    )


def compare_track_rows(row_a, row_b) -> PairScore:
    title_sim = fuzz.ratio(row_a["title_norm"], row_b["title_norm"])
    feat_dist = compute_feature_distance(row_a, row_b)
    duration_diff = abs(float(row_a["duration_sec"]) - float(row_b["duration_sec"]))

    year_a = row_a["release_year"]
    year_b = row_b["release_year"]

    if pd.isna(year_a) or pd.isna(year_b):
        year_diff = 0.0
    else:
        year_diff = abs(float(year_a) - float(year_b))

    year_ok = True if YEAR_DIFF_MAX is None else year_diff <= YEAR_DIFF_MAX

    same_artist = same_main_artist(row_a, row_b)
    art_sim = artist_similarity(row_a, row_b)

    standard_duplicate = (
        same_artist
        and title_sim >= TITLE_SIM_THRESHOLD
        and feat_dist <= FEATURE_DIST_THRESHOLD
        and duration_diff <= DURATION_DIFF_MAX_SEC
        and year_ok
    )

    # Caso importante per il nostro ragionamento:
    # artista metadata diverso/typo, ma traccia praticamente identica.
    strict_audio_duplicate = (
        title_sim == 100
        and feat_dist <= STRICT_FEATURE_DIST_THRESHOLD
        and duration_diff <= STRICT_DURATION_DIFF_MAX_SEC
        and year_ok
    )

    is_duplicate = standard_duplicate or strict_audio_duplicate

    if standard_duplicate:
        reason = "same_artist_title_features_duration"
    elif strict_audio_duplicate:
        reason = "strict_same_title_audio_duration"
    else:
        reason = ""

    return PairScore(
        is_duplicate=is_duplicate,
        title_sim=title_sim,
        feat_dist=feat_dist,
        duration_diff=duration_diff,
        year_diff=year_diff,
        artist_sim=art_sim,
        reason=reason,
    )


# ============================================================
# FIND DUPLICATE PAIRS
# ============================================================

def find_duplicate_track_pairs(prepared: pd.DataFrame) -> pd.DataFrame:
    rows = []

    grouped = prepared.groupby(["title_block", "dur_bucket"], sort=False)
    total_blocks = grouped.ngroups

    print(f"[INFO] candidate track blocks: {total_blocks:,}")

    for block_idx, ((title_block, dur_bucket), g) in enumerate(grouped, start=1):
        if block_idx % 5000 == 0:
            print(f"[INFO] processed track blocks: {block_idx:,}/{total_blocks:,}")

        if len(g) < 2:
            continue

        g = g.sort_values(["popularity", "name"], ascending=[False, True]).copy()

        if len(g) > MAX_BLOCK_SIZE:
            subgroups = g.groupby(["title_norm"], sort=False)
        else:
            subgroups = [(None, g)]

        for _, subg in subgroups:
            if len(subg) < 2:
                continue

            recs = subg.to_dict("records")
            n = len(recs)

            for i in range(n):
                for j in range(i + 1, n):
                    a = recs[i]
                    b = recs[j]

                    score = compare_track_rows(a, b)

                    if score.is_duplicate:
                        rows.append({
                            "id_a": a["id"],
                            "id_b": b["id"],
                            "name_a": a["name"],
                            "name_b": b["name"],
                            "artist_a": a.get("main_artist_name_norm", ""),
                            "artist_b": b.get("main_artist_name_norm", ""),
                            "artist_id_a": a.get("main_artist_id", ""),
                            "artist_id_b": b.get("main_artist_id", ""),
                            "title_sim": score.title_sim,
                            "artist_sim": score.artist_sim,
                            "feat_dist": score.feat_dist,
                            "duration_diff": score.duration_diff,
                            "year_diff": score.year_diff,
                            "reason": score.reason,
                        })

    return pd.DataFrame(rows)


# ============================================================
# CLUSTERING + REPRESENTATIVE
# ============================================================

def assign_duplicate_clusters(prepared: pd.DataFrame, pairs_df: pd.DataFrame) -> pd.DataFrame:
    df = prepared.copy()

    uf = UnionFind(df["id"].tolist())

    if not pairs_df.empty:
        for row in pairs_df.itertuples(index=False):
            uf.union(row.id_a, row.id_b)

    df["dup_cluster"] = df["id"].map(uf.find)
    df["dup_cluster_size"] = df.groupby("dup_cluster")["id"].transform("size")

    return df


def choose_track_representatives(clustered: pd.DataFrame) -> pd.DataFrame:
    df = clustered.copy()

    df["explicit_sort"] = pd.to_numeric(df["explicit"], errors="coerce").fillna(0)
    df["popularity_sort"] = pd.to_numeric(df["popularity"], errors="coerce").fillna(0)

    df["release_year"] = pd.to_numeric(df["release_year"], errors="coerce")
    df["release_year_sort"] = df["release_year"].fillna(9999)

    # Feature complete: utile come tie-breaker
    feature_cols_internal = [
        "f_danceability",
        "f_energy",
        "f_valence",
        "f_tempo",
        "f_loudness",
        "f_acousticness",
        "f_speechiness",
    ]
    df["feature_complete_sort"] = df[feature_cols_internal].notna().all(axis=1).astype(int)

    # Per SISMA vince la traccia più usabile:
    # 1. più popolare
    # 2. feature complete
    # 3. non explicit
    # 4. release più vecchia solo come tie-breaker
    df = df.sort_values(
        by=[
            "dup_cluster",
            "popularity_sort",
            "feature_complete_sort",
            "explicit_sort",
            "release_year_sort",
        ],
        ascending=[
            True,
            False,
            False,
            True,
            True,
        ],
    )

    dedup = df.drop_duplicates(subset=["dup_cluster"], keep="first").copy()

    return dedup


def build_track_id_map(clustered: pd.DataFrame, dedup: pd.DataFrame) -> pd.DataFrame:
    canonical = dedup[["dup_cluster", "id", "name", "popularity"]].rename(
        columns={
            "id": "canonical_track_id",
            "name": "canonical_track_name",
            "popularity": "canonical_track_popularity",
        }
    )

    out = clustered[[
        "id",
        "name",
        "popularity",
        "main_artist_name_norm",
        "main_artist_id",
        "title_norm",
        "dup_cluster",
        "dup_cluster_size",
    ]].merge(
        canonical,
        on="dup_cluster",
        how="left",
    )

    out = out.rename(
        columns={
            "id": "track_id",
            "name": "track_name",
            "popularity": "track_popularity",
        }
    )

    out["is_duplicate_removed"] = out["track_id"] != out["canonical_track_id"]

    return out


def deduplicate_tracks(tracks_df: pd.DataFrame):
    print("\n============================================================")
    print("TRACK DEDUPLICATION")
    print("============================================================")

    print(f"[INFO] tracks input: {len(tracks_df):,}")

    df = tracks_df.copy()
    df["id"] = df["id"].astype(str)

    before_exact = len(df)

    if "popularity" in df.columns:
        df["_popularity_sort"] = pd.to_numeric(df["popularity"], errors="coerce").fillna(0)
    else:
        df["_popularity_sort"] = 0

    df = df.sort_values(
        by=["id", "_popularity_sort"],
        ascending=[True, False],
    )

    df = df.drop_duplicates(subset=["id"], keep="first").drop(
        columns=["_popularity_sort"],
        errors="ignore",
    )

    print(f"[INFO] removed exact duplicate track IDs: {before_exact - len(df):,}")

    prepared = prepare_tracks(df)
    print(f"[INFO] valid rows for fuzzy deduplication: {len(prepared):,}")

    pairs = find_duplicate_track_pairs(prepared)
    print(f"[INFO] duplicate track pairs found: {len(pairs):,}")

    clustered = assign_duplicate_clusters(prepared, pairs)

    dedup = choose_track_representatives(clustered)

    track_id_map = build_track_id_map(clustered, dedup)

    print(f"[INFO] tracks deduplicated: {len(dedup):,}")
    print(f"[INFO] removed duplicate tracks: {len(clustered) - len(dedup):,}")

    return prepared, pairs, clustered, dedup, track_id_map


# ============================================================
# FILTER ARTISTS USED BY FINAL TRACKS
# ============================================================

def collect_used_artist_ids(tracks_dedup: pd.DataFrame) -> set:
    used = set()

    if "id_artists" not in tracks_dedup.columns:
        print("[WARN] tracks_dedup has no id_artists column. Cannot filter artists by usage.")
        return used

    for value in tracks_dedup["id_artists"]:
        ids = parse_listish(value)
        for artist_id in ids:
            artist_id = str(artist_id).strip()
            if artist_id:
                used.add(artist_id)

    return used


def filter_artists_used_by_tracks(artists_dedup_by_id: pd.DataFrame, tracks_dedup: pd.DataFrame):
    used_artist_ids = collect_used_artist_ids(tracks_dedup)

    artists_final = artists_dedup_by_id[
        artists_dedup_by_id["id"].astype(str).isin(used_artist_ids)
    ].copy()

    removed_artists = artists_dedup_by_id[
        ~artists_dedup_by_id["id"].astype(str).isin(used_artist_ids)
    ].copy()

    print("\n============================================================")
    print("ARTIST FILTERING FROM FINAL TRACKS")
    print("============================================================")

    print(f"[INFO] used artist IDs in final tracks: {len(used_artist_ids):,}")
    print(f"[INFO] artists after filtering: {len(artists_final):,}")
    print(f"[INFO] artists removed because unused: {len(removed_artists):,}")

    return artists_final, removed_artists, used_artist_ids


# ============================================================
# SAVE OUTPUTS
# ============================================================

def clean_internal_columns(df: pd.DataFrame) -> pd.DataFrame:
    internal_prefixes = (
        "f_",
        "tempo_scaled",
        "loudness_scaled",
        "title_norm",
        "title_block",
        "duration_sec",
        "dur_bucket",
        "main_artist_name_norm",
        "main_artist_id",
        "dup_cluster",
        "dup_cluster_size",
        "popularity_sort",
        "feature_complete_sort",
        "explicit_sort",
        "release_year_sort",
    )

    cols_to_drop = [
        c for c in df.columns
        if c.startswith("f_")
        or c in internal_prefixes
    ]

    return df.drop(columns=cols_to_drop, errors="ignore")


def save_outputs(
    artists_dedup_by_id,
    tracks_prepared,
    track_pairs,
    track_clustered,
    tracks_dedup,
    track_id_map,
    artists_final,
    removed_artists,
):
    print("\n============================================================")
    print("SAVING OUTPUTS")
    print("============================================================")

    artists_dedup_by_id.to_csv(
        OUTPUT_DIR / "artists_deduplicated_by_id.csv",
        index=False,
    )

    track_pairs.to_csv(
        OUTPUT_DIR / "track_duplicate_pairs.csv",
        index=False,
    )

    track_clustered.to_parquet(
        OUTPUT_DIR / "tracks_with_duplicate_clusters.parquet",
        index=False,
    )

    tracks_dedup.to_parquet(
        OUTPUT_DIR / "tracks_deduplicated.parquet",
        index=False,
    )

    clean_internal_columns(tracks_dedup).to_csv(
        OUTPUT_DIR / "tracks_deduplicated.csv",
        index=False,
    )

    track_id_map.to_csv(
        OUTPUT_DIR / "track_id_map.csv",
        index=False,
    )

    artists_final.to_csv(
        OUTPUT_DIR / "artists_filtered.csv",
        index=False,
    )

    removed_artists.to_csv(
        OUTPUT_DIR / "artists_removed_unused.csv",
        index=False,
    )

    suspicious = (
        track_clustered[track_clustered["dup_cluster_size"] > 1]
        .sort_values(["dup_cluster", "popularity"], ascending=[True, False])
    )

    suspicious.to_csv(
        OUTPUT_DIR / "track_duplicate_clusters_debug.csv",
        index=False,
    )

    print(f"[INFO] outputs saved in: {OUTPUT_DIR.resolve()}")


# ============================================================
# MAIN PIPELINE
# ============================================================

def run_pipeline(tracks_df: pd.DataFrame, artists_df: pd.DataFrame):
    print("\n============================================================")
    print("SISMA TRACK-FIRST DEDUPLICATION PIPELINE")
    print("============================================================")

    # 1. Artists: only safe exact-id deduplication
    artists_dedup_by_id = deduplicate_artists_by_id(artists_df)

    # 2. Tracks: fuzzy/audio deduplication
    (
        tracks_prepared,
        track_pairs,
        track_clustered,
        tracks_dedup,
        track_id_map,
    ) = deduplicate_tracks(tracks_df)

    # 3. Artists: keep only those used by surviving tracks
    artists_final, removed_artists, used_artist_ids = filter_artists_used_by_tracks(
        artists_dedup_by_id,
        tracks_dedup,
    )

    # 4. Save
    save_outputs(
        artists_dedup_by_id=artists_dedup_by_id,
        tracks_prepared=tracks_prepared,
        track_pairs=track_pairs,
        track_clustered=track_clustered,
        tracks_dedup=tracks_dedup,
        track_id_map=track_id_map,
        artists_final=artists_final,
        removed_artists=removed_artists,
    )

    print("\n============================================================")
    print("SUMMARY")
    print("============================================================")
    print(f"Tracks input:                    {len(tracks_df):,}")
    print(f"Tracks final deduplicated:        {len(tracks_dedup):,}")
    print(f"Tracks removed:                  {len(tracks_df) - len(tracks_dedup):,}")
    print(f"Artists input:                   {len(artists_df):,}")
    print(f"Artists after exact id dedup:     {len(artists_dedup_by_id):,}")
    print(f"Artists final used by tracks:     {len(artists_final):,}")
    print(f"Artists removed as unused:        {len(removed_artists):,}")

    return {
        "artists_dedup_by_id": artists_dedup_by_id,
        "tracks_prepared": tracks_prepared,
        "track_pairs": track_pairs,
        "track_clustered": track_clustered,
        "tracks_dedup": tracks_dedup,
        "track_id_map": track_id_map,
        "artists_final": artists_final,
        "removed_artists": removed_artists,
        "used_artist_ids": used_artist_ids,
    }


if __name__ == "__main__":
    print("[INFO] loading input files...")

    tracks = pd.read_csv(TRACKS_INPUT)
    artists = pd.read_csv(ARTISTS_INPUT)

    outputs = run_pipeline(tracks, artists)

    print("\n[INFO] done.")