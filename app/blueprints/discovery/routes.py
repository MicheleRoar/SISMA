# app/blueprints/discovery/routes.py
from __future__ import annotations

import ast
import json
from typing import Dict, List, Tuple

import pandas as pd
from collections import Counter
from flask import Blueprint, current_app, jsonify, render_template, request

from app.services.covers import TRACK_ID
from app.services.flow import normalize_flow, order_playlist
from app.services.presets import PRESETS
from app.services.genre_builder import search_genres
from app.services.region_genres import get_region_payload

bp = Blueprint("discovery", __name__)



@bp.get("/api/region-genres")
def api_region_genres():
    iso = (request.args.get("iso") or "").strip() or None
    key = (request.args.get("key") or "").strip() or None
    top_n = request.args.get("top_n", type=int) or 120

    payload = get_region_payload(iso=iso, key=key, top_n=top_n)
    status = 200 if payload.get("ok") else 400
    return jsonify(payload), status


@bp.get("/api/covers")
def api_covers():
    ids = (request.args.get("ids") or "").split(",")[:50]
    return jsonify(current_app.config["COVERS"].get(ids))


@bp.route("/api/favorites", methods=["GET", "POST"])
def api_favorites():
    """POST {track_id, starred: bool}"""
    favorites = current_app.config["FAVORITES"]
    if request.method == "POST":
        payload = request.get_json(silent=True) or {}
        track_id = str(payload.get("track_id") or "")
        if not TRACK_ID.fullmatch(track_id):
            return jsonify({"error": "Brano non valido."}), 400
        favorites.set(track_id, bool(payload.get("starred")))
    return jsonify({"ids": favorites.ids()})


# ----------------------------
# Helpers
# ----------------------------

def _debug_genres_not_in_filters(
    playlist_df: pd.DataFrame,
    *,
    include_genres: List[str],
    exclude_genres: List[str],
) -> List[str]:
    if playlist_df is None or playlist_df.empty:
        return []

    include_set = {g.strip().lower() for g in (include_genres or []) if g.strip()}
    exclude_set = {g.strip().lower() for g in (exclude_genres or []) if g.strip()}

    cnt = Counter()

    for _, row in playlist_df.iterrows():
        # prova genres_list
        gl = row.get("genres_list", None)
        if isinstance(gl, list):
            for g in gl:
                g2 = str(g).strip()
                if not g2:
                    continue
                glw = g2.lower()
                if glw not in include_set and glw not in exclude_set:
                    cnt[g2] += 1
        else:
            # fallback genres_str
            gs = str(row.get("genres_str", "") or "").strip()
            if gs:
                for g in gs.split("|"):
                    g2 = g.strip()
                    if not g2:
                        continue
                    glw = g2.lower()
                    if glw not in include_set and glw not in exclude_set:
                        cnt[g2] += 1

    return [f"{g} ({c})" for g, c in cnt.most_common(30)]





def _get_float(name: str, default: float) -> float:
    try:
        return float(request.args.get(name, default))
    except Exception:
        return float(default)


def _parse_listish(x) -> List[str]:
    """
    Parse values like "['A','B']" into ["A","B"].
    Works for artists.csv / tracks.csv formats.
    Returns [] on failure.
    """
    if x is None:
        return []
    if isinstance(x, list):
        return [str(v).strip() for v in x if str(v).strip()]
    if isinstance(x, float) and pd.isna(x):
        return []
    s = str(x).strip()
    if not s:
        return []
    if s.startswith("[") and s.endswith("]"):
        try:
            out = ast.literal_eval(s)
            if isinstance(out, list):
                return [str(v).strip() for v in out if str(v).strip()]
        except Exception:
            return []
    return []


def _normalize_artists_field(x) -> str:
    """
    Make artists human-readable:
    - "['Uli']" -> "Uli"
    - ['A','B'] -> "A; B"
    - "A;B" -> "A;B" (kept)
    """
    lst = _parse_listish(x)
    if lst:
        return "; ".join(lst)
    s = "" if x is None else str(x)
    return s.strip()


def _parse_csv_param(raw: str) -> List[str]:
    """
    Parse comma-separated list like:
      "Battiato, De André" -> ["Battiato", "De André"]
    """
    if not raw:
        return []
    parts = [p.strip() for p in str(raw).split(",")]
    return [p for p in parts if p]


def _parse_artist_weights_param(raw: str) -> Dict[str, float]:
    """
    Optional JSON dict.
    Example: {"Franco Battiato":0.33,"Fabrizio De André":0.33,"Italian pop":0.34}
    Returns {} on failure.
    """
    if not raw:
        return {}
    try:
        obj = json.loads(raw)
        if not isinstance(obj, dict):
            return {}
        out: Dict[str, float] = {}
        for k, v in obj.items():
            if k is None:
                continue
            try:
                fv = float(v)
            except Exception:
                continue
            out[str(k).strip()] = fv
        return out
    except Exception:
        return {}


def _get_selected_buckets_from_request():
    artists_raw = (request.args.get("artists") or "").strip()
    genres_raw = (request.args.get("genres") or "").strip()
    genre_single = (request.args.get("genre") or "").strip()
    keywords_raw = (request.args.get("keywords") or "").strip()
    

    exclude_keywords_raw = (request.args.get("exclude_keywords") or "").strip()
    exclude_artists_raw = (request.args.get("exclude_artists") or "").strip()
    exclude_genres_raw = (request.args.get("exclude_genres") or "").strip()

    artists = _parse_csv_param(artists_raw)
    exclude_artists = _parse_csv_param(exclude_artists_raw)
    genres_list = _parse_csv_param(genres_raw)
    exclude_genres = _parse_csv_param(exclude_genres_raw)
    keywords = _parse_csv_param(keywords_raw)
    exclude_keywords = _parse_csv_param(exclude_keywords_raw)

    if (not genres_list) and genre_single:
        genres_list = [genre_single]

    return (
        artists,
        genres_list,
        artists_raw,
        genres_raw,
        genre_single,
        exclude_artists,
        exclude_genres,
        exclude_artists_raw,
        exclude_genres_raw,
        keywords,
        keywords_raw,
        exclude_keywords,
        exclude_keywords_raw,
    )


def _parse_isos(raw: str) -> List[str]:
    return [x.strip().upper() for x in (raw or "").split(",") if x.strip()]

def _region_genres_union(isos: List[str], top_n: int = 120) -> List[str]:
    out: List[str] = []
    seen = set()
    for iso in isos:
        payload = get_region_payload(iso=iso, key=None, top_n=top_n)
        if not payload.get("ok"):
            continue
        for g in (payload.get("genres") or []):
            gs = str(g).strip()
            if gs and gs not in seen:
                seen.add(gs)
                out.append(gs)
    return out



def _sort_and_dedup(playlist_df: pd.DataFrame) -> pd.DataFrame:
    if playlist_df is None or len(playlist_df) == 0:
        return playlist_df

    sort_cols: List[str] = []
    ascending: List[bool] = []

    if "match" in playlist_df.columns:
        playlist_df["match"] = pd.to_numeric(playlist_df["match"], errors="coerce")
        sort_cols.append("match")
        ascending.append(False)

    if "popularity" in playlist_df.columns:
        playlist_df["popularity"] = pd.to_numeric(playlist_df["popularity"], errors="coerce").fillna(0)
        sort_cols.append("popularity")
        ascending.append(False)

    if sort_cols:
        playlist_df = playlist_df.sort_values(sort_cols, ascending=ascending, na_position="last")

    if "track_id" in playlist_df.columns:
        playlist_df = playlist_df.drop_duplicates(subset=["track_id"], keep="first")

    if {"track_name", "artists"}.issubset(playlist_df.columns):
        tmp_name = playlist_df["track_name"].astype(str).str.lower().str.strip()
        tmp_art = playlist_df["artists"].astype(str).str.lower().str.strip()
        playlist_df["_dedup_key"] = tmp_name + "||" + tmp_art
        playlist_df = playlist_df.drop_duplicates(subset=["_dedup_key"], keep="first").drop(columns=["_dedup_key"])

    return playlist_df


def _build_user_input_from_track_row(r: pd.Series) -> Dict[str, float]:
    return {
        "danceability": float(r.get("danceability", 0.5)),
        "energy": float(r.get("energy", 0.5)),
        "instrumentalness": float(r.get("instrumentalness", 0.5)),
        "valence": float(r.get("valence", 0.5)),
        "acousticness": float(r.get("acousticness", 0.2)),
        "speechiness": float(r.get("speechiness", 0.1)),
        "liveness": float(r.get("liveness", 0.1)),
        "tempo": float(r.get("tempo", 120.0)),
        "loudness": float(r.get("loudness", -10.0)),
        "key": float(r.get("key", -1)),
        "mode": float(r.get("mode", 1)),
        "time_signature": float(r.get("time_signature", 4)),
    }


def _apply_similarity_blend(user_input: Dict[str, float]) -> Dict[str, float]:
    """
    In similarity mode, we start from base track features, then blend towards user sliders.
    """
    dc = {
        "danceability": request.args.get("dc_danceability", "0") == "1",
        "energy": request.args.get("dc_energy", "0") == "1",
        "instrumentalness": request.args.get("dc_instrumentalness", "0") == "1",
        "valence": request.args.get("dc_valence", "0") == "1",
    }

    alpha_main = 0.35
    alpha_adv = 0.55

    def blend_feature(name: str, alpha: float, use_dc: bool = False) -> None:
        if use_dc and dc.get(name, False):
            return
        if name not in request.args:
            return
        try:
            target = float(request.args.get(name))
            base = float(user_input.get(name, target))
            user_input[name] = (1 - alpha) * base + alpha * target
        except Exception:
            return

    for f in ["danceability", "energy", "instrumentalness", "valence"]:
        blend_feature(f, alpha_main, use_dc=True)

    for f in ["acousticness", "speechiness", "liveness", "loudness"]:
        blend_feature(f, alpha_adv, use_dc=False)

    # discrete overrides
    try:
        if "key" in request.args:
            k = int(float(request.args.get("key")))
            if k != -1:
                user_input["key"] = float(k)
    except Exception:
        pass

    try:
        if "mode" in request.args:
            m = int(float(request.args.get("mode")))
            if m in (0, 1):
                user_input["mode"] = float(m)
    except Exception:
        pass

    try:
        if "time_signature" in request.args:
            ts = int(float(request.args.get("time_signature")))
            if ts in (3, 4, 5, 6, 7):
                user_input["time_signature"] = float(ts)
    except Exception:
        pass

    return user_input


def _build_bucket_weights(
    artists: List[str],
    genres_list: List[str],
    weights_dict: Dict[str, float],
) -> Tuple[List[float], List[float]]:
    """
    Patch: quota-mix + priority bucket (artist > genre) + robust fallback.

    Rules:
      - If weights_dict provides explicit values for some buckets, use them.
      - Any missing bucket gets a default weight.
      - Artist buckets get a priority boost by default (unless explicitly set).
    """
    ARTIST_PRIORITY_BOOST = 1.6

    a_w: List[float] = []
    g_w: List[float] = []

    for a in artists:
        if a in weights_dict:
            w = float(weights_dict[a])
        else:
            w = ARTIST_PRIORITY_BOOST
        a_w.append(max(0.0, w))

    for g in genres_list:
        if g in weights_dict:
            w = float(weights_dict[g])
        else:
            w = 1.0
        g_w.append(max(0.0, w))

    if (sum(a_w) + sum(g_w)) <= 0:
        a_w = [ARTIST_PRIORITY_BOOST] * len(artists)
        g_w = [1.0] * len(genres_list)

    return a_w, g_w


def _extract_genres_from_row(row: pd.Series) -> List[str]:
    """
    Extract genres from a row of results.
    It supports:
      - genres_list (list)
      - genres_str ("a|b|c")
      - track_genre fallback ("a, b")
    """
    out: List[str] = []

    gl = row.get("genres_list", None)
    if isinstance(gl, list):
        out.extend([str(x).strip() for x in gl if str(x).strip()])

    if not out:
        gs = str(row.get("genres_str", "") or "").strip()
        if gs:
            out.extend([p.strip() for p in gs.split("|") if p.strip()])

    if not out:
        tg = str(row.get("track_genre", "") or "").strip()
        if tg:
            out.extend([p.strip() for p in tg.split(",") if p.strip()])

    # normalize and dedup saving order
    seen = set()
    cleaned = []
    for g in out:
        g2 = g.strip()
        if g2 and g2.lower() not in seen:
            seen.add(g2.lower())
            cleaned.append(g2)
    return cleaned


def _bridge_genres_from_results(
    playlist_df: pd.DataFrame,
    *,
    exclude_genres: List[str],
    already_included_genres: List[str],
    top_n: int = 25,
) -> List[str]:
    """
    It takes the most frequent genres in the results,
    excluding those already in the filters (manual + region) and those excluded.
    """
    if playlist_df is None or playlist_df.empty:
        return []

    ex = {g.strip().lower() for g in (exclude_genres or []) if g and g.strip()}
    already = {g.strip().lower() for g in (already_included_genres or []) if g and g.strip()}

    cnt = Counter()
    for _, row in playlist_df.iterrows():
        for g in _extract_genres_from_row(row):
            gl = g.lower()
            if gl in ex:
                continue
            if gl in already:
                continue
            cnt[g] += 1

    if not cnt:
        return []

    # most frequent first
    return [g for g, _ in cnt.most_common(top_n)]


def _seed_artists_from_results(playlist_df: pd.DataFrame, top_n: int = 20) -> List[str]:
    """
    Most frequent artists among the results (primary artist).
    """
    if playlist_df is None or playlist_df.empty or "artists" not in playlist_df.columns:
        return []
    cnt = Counter()
    for a in playlist_df["artists"].astype(str).fillna("").tolist():
        pa = (a.split(";", 1)[0] if ";" in a else a).strip()
        if pa:
            cnt[pa] += 1
    return [a for a, _ in cnt.most_common(top_n)]



def _artist_notices(recommender, artists, results, ranges, *, allow_explicit, exclude_artists, exclude_genres) -> List[str]:
    """What to tell about the chosen artists who have few or no tracks in the playlist."""
    limits = recommender._normalize_ranges(ranges)
    ids = recommender.df["track_id"].astype(str)
    shown = set(results["track_id"].astype(str)) if "track_id" in results.columns else set()
    notices = []
    for name in artists:
        rows = recommender._indices_by_artist_contains(name)
        if not rows.size:
            notices.append(f"{name} non è nel catalogo.")
            continue
        rows = recommender._filter_explicit_indices(rows, allow_explicit=allow_explicit)
        rows = recommender._apply_exclusions(rows, exclude_artists=exclude_artists, exclude_genres=exclude_genres)
        fit = recommender._filter_by_ranges(rows, limits)
        if not shown.intersection(ids.iloc[fit]):
            notices.append(f"Nessun brano di {name} rientra nelle tue scelte.")
        elif limits and len(fit) < 5:
            notices.append(f"Solo {len(fit)} brani di {name} rientrano nei limiti."
                           if len(fit) > 1 else f"Solo 1 brano di {name} rientra nei limiti.")
    return notices


def _seed_from_url(value) -> int:
    """The page sends a new one at every "Genera". It stays in the address, so going back
    or returning from the Spotify login shows the same playlist."""
    try:
        return abs(int(value or 0)) % 2_000_000_000
    except ValueError:
        return 0


def _genres_of_artists(recommender, artists, top_n: int = 25) -> List[str]:
    rows = [recommender._indices_by_artist_contains(a) for a in artists]
    lists = recommender.df["genres_list"].iloc[[i for r in rows for i in r]]
    return [g for g, _ in Counter(g for gs in lists if isinstance(gs, list) for g in gs).most_common(top_n)]


# ----------------------------
# Routes
# ----------------------------
@bp.route("/", methods=["GET"])
def index():
    store = current_app.config["DATASTORE"]
    genres_top = store.get_genres()

    defaults = {
        "danceability": 0.5,
        "energy": 0.5,
        "instrumentalness": 0.5,
        "valence": 0.5,
        "acousticness": 0.2,
        "speechiness": 0.1,
        "liveness": 0.1,
        "tempo": 120.0,
        "loudness": -10.0,
        "key": 0.0,
        "mode": 1.0,
        "time_signature": 4.0,
        "year_min": "",
        "year_max": 2026,
        "genre": "",
        "artists": "",
        "genres": "",
        "exclude_artists": "",
        "exclude_genres": "",
        "region_isos": "",
        "allow_explicit": 0,
        "keywords": "",
        "exclude_keywords": "",
        "popularity_tier": "",
    }

    return render_template(
        "discovery/index.html",
        genres=genres_top,
        presets=list(PRESETS.keys()),
        defaults=defaults,
        results=None,
        message="",
    )


@bp.after_request
def _keep_page_for_loader(response):
    # The loader fetches the page and then opens it: the second time comes from the cache.
    if request.endpoint == "discovery.generate" and response.status_code == 200 and response.mimetype == "text/html":
        response.headers["Cache-Control"] = "private, max-age=10"
    return response


@bp.route("/generate", methods=["GET"])
def generate():
    seed = _seed_from_url(request.args.get("seed"))
    recommender = current_app.config["RECOMMENDER"]
    store = current_app.config["DATASTORE"]
    preset = (request.args.get("preset") or "").strip()
    flow = normalize_flow(request.args.get("flow"), PRESETS.get(preset))

    # DEBUG — what really comes from the form
    current_app.logger.info("=== GENERATE QUERY START ===")
    current_app.logger.info(dict(request.args))
    current_app.logger.info("=== GENERATE QUERY END ===")

    track_id = (request.args.get("track_id") or "").strip()
    region_isos_raw = (request.args.get("region_isos") or "").strip()
    allow_explicit = (request.args.get("allow_explicit", "0") == "1")

    (
        artists,
        genres_list,
        artists_raw,
        genres_raw,
        genre_single,
        exclude_artists,
        exclude_genres,
        exclude_artists_raw,
        exclude_genres_raw,
        keywords,
        keywords_raw,
        exclude_keywords,
        exclude_keywords_raw,
    ) = _get_selected_buckets_from_request()

    # ---- region merge (NO UI overwrite) ----
    top_n = request.args.get("top_n", type=int) or 120  # safe default
    region_isos = _parse_isos(region_isos_raw)
    region_genres = _region_genres_union(region_isos, top_n=top_n) if region_isos else []

    # include_genres final = manual + region (dedup), manual first
    include_genres_final: List[str] = []
    seen = set()

    for g in genres_list:
        if g and g not in seen:
            include_genres_final.append(g)
            seen.add(g)

    for g in region_genres:
        if g and g not in seen:
            include_genres_final.append(g)
            seen.add(g)

    artist_weights_raw = (request.args.get("artist_weights") or "").strip()
    weights_dict = _parse_artist_weights_param(artist_weights_raw)

    # ----------------------------
    # RANGE PARSING (NEW)
    # ----------------------------
    def _get_range(name: str):
        raw_min = request.args.get(f"{name}_min", None)
        raw_max = request.args.get(f"{name}_max", None)

        mn = None
        mx = None

        try:
            if raw_min is not None and str(raw_min).strip() != "":
                mn = float(raw_min)
        except Exception:
            mn = None

        try:
            if raw_max is not None and str(raw_max).strip() != "":
                mx = float(raw_max)
        except Exception:
            mx = None

        if (mn is not None) and (mx is not None) and (mn > mx):
            mn, mx = mx, mn

        if name == "year" and mx is None:
            mx = 2026

        return mn, mx

    ranges = {}

    RANGE_FEATURES = [
        "danceability",
        "energy",
        "instrumentalness",
        "valence",
        "acousticness",
        "speechiness",
        "liveness",
        "tempo",
        "loudness",
        "year",
    ]

    # -----------------------------
    # Popularity tier (dropdown)
    # -----------------------------
    tier = (request.args.get("popularity_tier") or "").strip().lower()

    TIER_TO_RANGE = {
        "mainstream": (80, 100),
        "balanced":   (40, 100),
        "niche":      (15, 60),
        "deep":       (0, 25),
        "":           (None, None),  # None => off
    }


    for f in RANGE_FEATURES:
        mn, mx = _get_range(f)
        if (mn is not None) or (mx is not None):
            ranges[f] = (mn, mx)

    # ----------------------------
    # DONTCARE
    # ----------------------------
    dontcare = {
        "danceability": request.args.get("dc_danceability", "0") == "1",
        "energy": request.args.get("dc_energy", "0") == "1",
        "instrumentalness": request.args.get("dc_instrumentalness", "0") == "1",
        "valence": request.args.get("dc_valence", "0") == "1",
    }

    tempo_raw = (request.args.get("tempo") or "").strip()
    tempo_range_specified = ("tempo" in ranges)  # tempo_min/max provided
    dontcare["tempo"] = (not tempo_range_specified) and (tempo_raw == "")

    # If user did NOT explicitly touch discrete fields, ignore them in ranking
    ts_raw = (request.args.get("time_signature") or "").strip()
    dontcare["time_signature"] = (ts_raw == "")

    key_raw = (request.args.get("key") or "").strip()
    dontcare["key"] = (key_raw == "")

    mode_raw = (request.args.get("mode") or "").strip()
    dontcare["mode"] = (mode_raw == "")

    # ----------------------------
    # Bucket weights (PATCH)
    # ----------------------------
    artist_weights, genre_weights = _build_bucket_weights(artists, genres_list, weights_dict)

    # ----------------------------
    # DISCOVERY PATCH: strict semantics + HARD tempo when requested
    # ----------------------------
    lock_tempo = "tempo" in ranges  # tempo becomes HARD only if user provided tempo_min/max

    # ---------------------------
    # SIMILARITY MODE (track_id)
    # ---------------------------
    if track_id:
        df = store.get_df()
        row = df.loc[df["track_id"].astype(str) == track_id]
        if row.empty:
            return jsonify({"error": "track_not_found"}), 404
        r = row.iloc[0]

        user_input = _build_user_input_from_track_row(r)
        user_input = _apply_similarity_blend(user_input)


        # ----------------------------
        # Similarity semantic anchors
        # ----------------------------
        # If the user did not manually select genres/regions,
        # use the seed track genres as soft semantic anchors.
        excluded_genres_l = {
            str(g).strip().lower()
            for g in (exclude_genres or [])
            if str(g).strip()
        }

        seed_genres = [
            g for g in _extract_genres_from_row(r)
            if g and g.strip().lower() not in excluded_genres_l
        ]

        similarity_base_genres = include_genres_final if include_genres_final else seed_genres

        # ----------------------------
        # Similarity popularity policy
        # ----------------------------
        # If the user selected a popularity tier, respect it.
        # Otherwise infer a tier from the seed track popularity.
        similarity_popularity_tier = tier

        if not similarity_popularity_tier:
            try:
                seed_popularity = pd.to_numeric(r.get("popularity", None), errors="coerce")

                if pd.notna(seed_popularity):
                    if seed_popularity >= 75:
                        similarity_popularity_tier = "mainstream"
                    elif seed_popularity >= 40:
                        similarity_popularity_tier = "balanced"
                    elif seed_popularity >= 15:
                        similarity_popularity_tier = "niche"
                    else:
                        similarity_popularity_tier = "deep"
            except Exception:
                similarity_popularity_tier = ""

        universe_idx = recommender.build_universe_indices(
            selected_regions=region_isos,
            include_artists=artists,
            include_genres=include_genres_final,
            exclude_artists=exclude_artists,
            exclude_genres=exclude_genres,
        )


        # 1) Build a BIG pool around the similarity user_input, constrained by ranges.
        #    lock_tempo=True if user set tempo_min/max (hard BPM when requested)
        pool_df = recommender.build_pool(
            tracks_needed=50,
            user_input=user_input,
            universe_idx=universe_idx,
            ranges=ranges,
            lock_tempo=lock_tempo,
            allow_explicit=allow_explicit,
            exclude_track_ids={track_id},
            shuffle_within_top=True,
            random_state=seed + 42,
            dontcare=dontcare,
            popularity_tier=similarity_popularity_tier,
            popularity_genres=similarity_base_genres,
            selected_regions=region_isos,
            manual_genres=similarity_base_genres,
        )

        if "_row_idx" not in pool_df.columns:
            raise RuntimeError("build_pool must return a '_row_idx' column (update recommender.py)")

        pool_idx = pool_df["_row_idx"].to_numpy()


        TARGET = 50

        # ----------------------------
        # Bootstrap semantic expansion for WIDE (only when no regions are selected)
        # Reuse genres that actually emerge from a small strict seed.
        # ----------------------------
        bridge_genres_seed: List[str] = []

        if not region_isos and len(pool_df) > 0:
            seed_k = min(30, max(10, TARGET // 2))

            seed_df = recommender.recommend_from_pool(
                user_input=user_input,
                ranges=ranges,
                pool_idx=pool_idx,
                k=seed_k,
                max_per_artist=4,
                include_artists=artists,
                include_genres=similarity_base_genres,
                include_mode="prefer",
                exclude_artists=exclude_artists,
                exclude_genres=exclude_genres,
                exclude_track_ids=set(),
                allow_explicit=allow_explicit,
                dontcare=dontcare,
                weight_overrides=None,
                shuffle_within_top=True,
                random_state=seed + 123,
                include_keywords=keywords,
                exclude_keywords=exclude_keywords,
            )

            bridge_genres_seed = _bridge_genres_from_results(
                seed_df,
                exclude_genres=exclude_genres,
                already_included_genres=similarity_base_genres,
                top_n=25,
            )

        

        # ----------------------------
        # WIDE POOL
        # - with regions: wide = broad regional universe
        # - without regions: wide = artists + selected genres + bridge genres from strict seed
        # ----------------------------
        if region_isos:
            wide_artists = []
            wide_genres = []
        else:
            wide_artists = artists

            wide_genres = []
            seen_wide = set()
            for g in (similarity_base_genres + bridge_genres_seed):
                gs = str(g).strip()
                gl = gs.lower()
                if gs and gl not in seen_wide:
                    seen_wide.add(gl)
                    wide_genres.append(gs)

        universe_idx_wide = recommender.build_universe_indices(
            selected_regions=region_isos,
            include_artists=wide_artists,
            include_genres=wide_genres,
            exclude_artists=exclude_artists,
            exclude_genres=exclude_genres,
        )

        pool_df_wide = recommender.build_pool(
            tracks_needed=50,
            user_input=user_input,
            universe_idx=universe_idx_wide,
            ranges=ranges,
            lock_tempo=lock_tempo,
            allow_explicit=allow_explicit,
            exclude_track_ids={track_id},
            shuffle_within_top=True,
            random_state=seed + 41,
            dontcare=dontcare,
            popularity_tier="",
            popularity_genres=[],
            selected_regions=region_isos,
            manual_genres=genres_list,
        )

        if "_row_idx" not in pool_df_wide.columns:
            raise RuntimeError("build_pool must return a '_row_idx' column (update recommender.py)")

        pool_idx = recommender.drop_artists_outside(pool_idx, artists, ranges)
        pool_idx_wide = recommender.drop_artists_outside(pool_df_wide["_row_idx"].to_numpy(), artists, ranges)


        # ----------------------------
        # PASS A: "force selected buckets" (OR) + relax max_per_artist if needed
        # ----------------------------
        playlist_df = pd.DataFrame()
        picked_ids = set()

        for cap in [2, 4, 8, 12]:
            tmp = recommender.recommend_from_pool(
                user_input=user_input,
                ranges=ranges,
                pool_idx=pool_idx,
                k=TARGET,
                max_per_artist=cap,
                include_artists=artists,
                include_genres=similarity_base_genres,
                include_mode="prefer",
                exclude_artists=exclude_artists,
                exclude_genres=exclude_genres,
                exclude_track_ids=set(),
                allow_explicit=allow_explicit,
                dontcare=dontcare,
                weight_overrides=None,
                shuffle_within_top=True,
                random_state=seed + 42,
                include_keywords=keywords,
                exclude_keywords=exclude_keywords,
            )

            if len(tmp) > len(playlist_df):
                playlist_df = tmp

            if len(playlist_df) >= TARGET:
                break

        # ----------------------------
        # PASS B: fill to TARGET from the same pool, without forcing buckets
        # ----------------------------
        missing = TARGET - len(playlist_df)
        if missing > 0:
            already = set(playlist_df["track_id"].astype(str)) if ("track_id" in playlist_df.columns) else set()

            refill_sem = recommender.recommend_from_pool(
                user_input=user_input,
                ranges=ranges,
                pool_idx=pool_idx_wide,
                k=missing,
                max_per_artist=4,
                include_artists=artists or [],
                include_genres=similarity_base_genres or [],
                include_mode="prefer",          # <-- niente intrusi anche nel wide
                exclude_artists=exclude_artists,
                exclude_genres=exclude_genres,
                exclude_track_ids=already,
                allow_explicit=allow_explicit,
                dontcare=dontcare,
                shuffle_within_top=True,
                random_state=seed + 45,
                include_keywords=keywords,
                exclude_keywords=exclude_keywords,
            )

            if len(refill_sem):
                playlist_df = pd.concat([playlist_df, refill_sem], ignore_index=True)
                playlist_df = _sort_and_dedup(playlist_df)


        # ----------------------------
        # PASS C (Discovery): fill using "bridge genres" extracted from current results
        # Keeps audio params/ranges fixed, expands only semantically via genres appearing in results.
        # ----------------------------
        if len(playlist_df) < TARGET and len(playlist_df) > 0:
            already = set(playlist_df["track_id"].astype(str)) if ("track_id" in playlist_df.columns) else set()

            bridge_genres = _bridge_genres_from_results(
                playlist_df,
                exclude_genres=exclude_genres,
                already_included_genres=similarity_base_genres,
                top_n=25,
            )

            seed_artists = _seed_artists_from_results(playlist_df, top_n=20)

            if bridge_genres or seed_artists:
                need = TARGET - len(playlist_df)
                if need > 0:
                    fill2 = recommender.recommend_from_pool(
                        user_input=user_input,
                        ranges=ranges,
                        pool_idx=pool_idx_wide,
                        k=need,
                        max_per_artist=4,
                        include_artists=seed_artists,
                        include_genres=bridge_genres,
                        include_mode="prefer",
                        exclude_artists=exclude_artists,
                        exclude_genres=exclude_genres,
                        exclude_track_ids=already,
                        allow_explicit=allow_explicit,
                        dontcare=dontcare,
                        weight_overrides=None,
                        shuffle_within_top=True,
                        random_state=seed + 44,
                        include_keywords=keywords,
                        exclude_keywords=exclude_keywords,
                    )

                    if len(fill2):
                        playlist_df = pd.concat([playlist_df, fill2], ignore_index=True)


        playlist_df = order_playlist(_sort_and_dedup(playlist_df).head(50), flow)

        if request.args.get("format", "").lower() == "json":
            return jsonify(playlist_df.to_dict(orient="records"))

        notices = _artist_notices(
            recommender, artists, playlist_df, ranges, allow_explicit=allow_explicit,
            exclude_artists=exclude_artists, exclude_genres=exclude_genres,
        )
        genres_top = store.get_genres()

        defaults = {
            **user_input,
            "genre": genre_single,
            "artists": artists_raw,
            "genres": genres_raw,
            "exclude_artists": exclude_artists_raw,
            "exclude_genres": exclude_genres_raw,
            "region_isos": region_isos_raw,
            "allow_explicit": 1 if allow_explicit else 0,
            "keywords": keywords_raw,
            "exclude_keywords": exclude_keywords_raw,
            "popularity_tier": tier or "",


        }

        defaults["preset"] = preset
        defaults["flow"] = flow
        for f in RANGE_FEATURES:
            mn, mx = ranges.get(f, (None, None))
            if mn is not None:
                defaults[f"{f}_min"] = mn
            if mx is not None:
                defaults[f"{f}_max"] = mx

        selected_label = f'{r.get("track_name","")} — {_normalize_artists_field(r.get("artists",""))}'

        # informative message when tempo is locked and results are short
        extra = ""
        if lock_tempo and "bpm" in playlist_df.columns and len(playlist_df) < 50:
            tmin, tmax = ranges.get("tempo", (None, None))
            if tmin is not None or tmax is not None:
                extra = f" BPM bloccati ({tmin}–{tmax}): allarga l'intervallo per avere più brani."

        msg = f"Simili a: <strong>{selected_label}</strong> ({len(playlist_df)} brani).{extra}"


        # ---- DEBUG EXTRA GENRES----
        extra_genres = _debug_genres_not_in_filters(
            playlist_df,
            include_genres=similarity_base_genres,
            exclude_genres=exclude_genres,
        )

        if extra_genres:
            print("GENRES EMERGED NOT IN THE FILTERS:")
            for g in extra_genres:
                print("  -", g)

        return render_template(
            "discovery/index.html",
            genres=genres_top,
            presets=list(PRESETS.keys()),
            defaults=defaults,
            results=playlist_df.to_dict(orient="records"),
            message=msg,
            notices=notices,
        )

    # ---------------------------
    # CUSTOM MODE
    # ---------------------------
    user_input = {
        "danceability": _get_float("danceability", 0.5),
        "energy": _get_float("energy", 0.5),
        "instrumentalness": _get_float("instrumentalness", 0.0),
        "valence": _get_float("valence", 0.5),
        "acousticness": _get_float("acousticness", 0.2),
        "speechiness": _get_float("speechiness", 0.1),
        "liveness": _get_float("liveness", 0.1),
        "loudness": _get_float("loudness", -10.0),
        "key": _get_float("key", 0.0),
        "mode": _get_float("mode", 1.0),
        "time_signature": _get_float("time_signature", 4.0),
    }

    # tempo enters user_input ONLY if user explicitly set it OR set a tempo range
    if tempo_raw != "" or tempo_range_specified:
        user_input["tempo"] = _get_float("tempo", 120.0)

    # Aim at the middle of each requested range, not at the default of a hidden field
    for f, (lo, hi) in ranges.items():
        if f in user_input and lo is not None and hi is not None:
            user_input[f] = (lo + hi) / 2
    dontcare["loudness"] = "loudness" not in ranges
    form_values = dict(user_input)
    # Without a range these fall back to a typical track, as in the Planner. The hidden
    # fields used to ask for 50% instrumental music, which nobody had chosen.
    for f in ("instrumentalness", "acousticness", "speechiness", "liveness"):
        if None in ranges.get(f, (None, None)):
            user_input.pop(f, None)

    universe_idx = recommender.build_universe_indices(
        selected_regions=region_isos,
        include_artists=artists,
        include_genres=include_genres_final,
        exclude_artists=exclude_artists,
        exclude_genres=exclude_genres,
    )


    # 1) Build a BIG pool from preset-like ranges (soft, but tempo can be HARD)
    pool_df = recommender.build_pool(
        tracks_needed=50,
        user_input=user_input,
        universe_idx=universe_idx,
        ranges=ranges,
        lock_tempo=lock_tempo,
        allow_explicit=allow_explicit,
        exclude_track_ids=set(),
        shuffle_within_top=True,
        random_state=seed + 42,
        dontcare=dontcare,
        popularity_tier=tier,
        popularity_genres=genres_list,
        selected_regions=region_isos,
        manual_genres=genres_list,
    )

    current_app.logger.info(f"POOL strict size: {len(pool_df)}")


    # pool indices for second-stage filtering/ranking
    if "_row_idx" not in pool_df.columns:
        raise RuntimeError("build_pool must return a '_row_idx' column (update recommender.py)")

    pool_idx = pool_df["_row_idx"].to_numpy()


    TARGET = 50


    # ----------------------------
    # Bootstrap semantic expansion for WIDE (only when no regions are selected)
    # Reuse genres that actually emerge from a small strict seed.
    # ----------------------------
    bridge_genres_seed: List[str] = []

    if not region_isos and len(pool_df) > 0:
        seed_k = min(30, max(10, TARGET // 2))

        seed_df = recommender.recommend_from_pool(
            user_input=user_input,
            ranges=ranges,
            pool_idx=pool_idx,
            k=seed_k,
            max_per_artist=4,
            include_artists=artists,
            include_genres=include_genres_final,
            include_mode="prefer",
            exclude_artists=exclude_artists,
            exclude_genres=exclude_genres,
            exclude_track_ids=set(),
            allow_explicit=allow_explicit,
            dontcare=dontcare,
            weight_overrides=None,
            shuffle_within_top=True,
            random_state=seed + 123,
            include_keywords=keywords,
            exclude_keywords=exclude_keywords,
        )

        bridge_genres_seed = _bridge_genres_from_results(
            seed_df,
            exclude_genres=exclude_genres,
            already_included_genres=include_genres_final,
            top_n=25,
        )

    # No track of the artists near the limits: go on with the genres they play.
    if artists and not include_genres_final and not region_isos and not bridge_genres_seed:
        banned = {g.lower() for g in exclude_genres}
        bridge_genres_seed = [g for g in _genres_of_artists(recommender, artists) if g.lower() not in banned]

    # ----------------------------
    # WIDE POOL
    # - with regions: wide = broad regional universe
    # - without regions: wide = artists + selected genres + bridge genres from strict seed
    # ----------------------------
    if region_isos:
        wide_artists = []
        wide_genres = []
    else:
        wide_artists = artists if (include_genres_final or bridge_genres_seed) else []  # unknown artist: everything

        wide_genres = []
        seen_wide = set()
        for g in (include_genres_final + bridge_genres_seed):
            gs = str(g).strip()
            gl = gs.lower()
            if gs and gl not in seen_wide:
                seen_wide.add(gl)
                wide_genres.append(gs)

    universe_idx_wide = recommender.build_universe_indices(
        selected_regions=region_isos,
        include_artists=wide_artists,
        include_genres=wide_genres,
        exclude_artists=exclude_artists,
        exclude_genres=exclude_genres,
    )


    pool_df_wide = recommender.build_pool(
        tracks_needed=50,
        user_input=user_input,
        universe_idx=universe_idx_wide,
        ranges=ranges,
        lock_tempo=lock_tempo,
        allow_explicit=allow_explicit,
        exclude_track_ids=set(),
        shuffle_within_top=True,
        random_state=seed + 41,
        dontcare=dontcare,
        popularity_tier="",
        popularity_genres=[],
        selected_regions=region_isos,
        manual_genres=genres_list,
    )

    current_app.logger.info(f"POOL wide size: {len(pool_df_wide)}")


    if "_row_idx" not in pool_df_wide.columns:
        raise RuntimeError("build_pool must return a '_row_idx' column (update recommender.py)")

    # The seed above may use every track of the artists; the playlist only those in the limits.
    pool_idx = recommender.drop_artists_outside(pool_idx, artists, ranges)
    pool_idx_wide = recommender.drop_artists_outside(pool_df_wide["_row_idx"].to_numpy(), artists, ranges)


    # ----------------------------
    # PASS A (artist-first):
    # A0) force artists only (HARD) if artists selected
    # A1) then force selected buckets (OR) to add genre coherence
    # ----------------------------
    playlist_df = pd.DataFrame()

    CAPS = [2, 4, 8, 12]

    # A0 — artist-only guarantee (if the user has selected artists)
    if artists:
        best_a0 = pd.DataFrame()

        # Their own pool, as if no genre or region was chosen: in the shared one the
        # popularity of the genres can discard every track of the artist.
        artist_pool_idx = pool_idx
        if include_genres_final:
            artist_pool_idx = recommender.build_pool(
                tracks_needed=50,
                user_input=user_input,
                universe_idx=recommender.build_universe_indices(
                    include_artists=artists,
                    exclude_artists=exclude_artists,
                    exclude_genres=exclude_genres,
                ),
                ranges=ranges,
                lock_tempo=lock_tempo,
                allow_explicit=allow_explicit,
                exclude_track_ids=set(),
                shuffle_within_top=True,
                random_state=seed + 42,
                dontcare=dontcare,
                popularity_tier=tier,
            )["_row_idx"].to_numpy()
            artist_pool_idx = recommender.drop_artists_outside(artist_pool_idx, artists, ranges)

        for cap in CAPS:
            tmp_a0 = recommender.recommend_from_pool(
                user_input=user_input,
                ranges=ranges,
                pool_idx=artist_pool_idx,
                k=TARGET,
                max_per_artist=cap,
                include_artists=artists,
                include_genres=[],
                include_mode="must",                 
                exclude_artists=exclude_artists,
                exclude_genres=exclude_genres,
                exclude_track_ids=set(),
                allow_explicit=allow_explicit,
                dontcare=dontcare,
                weight_overrides=None,
                shuffle_within_top=True,
                random_state=seed + 40 + cap,
                include_keywords=keywords,
                exclude_keywords=exclude_keywords,
            )

            if len(tmp_a0) > len(best_a0):
                best_a0 = tmp_a0

            # stop early if we already fill a good quota
            if len(best_a0) >= min(12, TARGET):
                break

        if len(best_a0):
            playlist_df = best_a0.copy()

    # A1 — selected buckets, in the places left by A0 (whose tracks always stay).
    # With artists alone there is nothing to add here: PASS B completes the list.
    if include_genres_final or not artists:
        need = TARGET - len(playlist_df)
        already = set(playlist_df["track_id"].astype(str)) if len(playlist_df) else set()
        best_a1 = pd.DataFrame()

        for cap in CAPS:
            if need <= 0:
                break
            tmp_a1 = recommender.recommend_from_pool(
                user_input=user_input,
                ranges=ranges,
                pool_idx=pool_idx,
                k=need,
                max_per_artist=cap,
                include_artists=artists,
                include_genres=include_genres_final,
                include_mode="prefer",
                exclude_artists=exclude_artists,
                exclude_genres=exclude_genres,
                exclude_track_ids=already,
                allow_explicit=allow_explicit,
                dontcare=dontcare,
                weight_overrides=None,
                shuffle_within_top=True,
                random_state=seed + 42,
                include_keywords=keywords,
                exclude_keywords=exclude_keywords,
            )

            if len(tmp_a1) > len(best_a1):
                best_a1 = tmp_a1

            if len(best_a1) >= need:
                break

        if len(best_a1):
            playlist_df = pd.concat([playlist_df, best_a1], ignore_index=True)

    current_app.logger.info(f"PASS A size: {len(playlist_df)}")

    # ----------------------------
    # PASS B: fill to TARGET from the same pool, without forcing buckets
    # ----------------------------
    missing = TARGET - len(playlist_df)
    if missing > 0:
        already = set(playlist_df["track_id"].astype(str)) if ("track_id" in playlist_df.columns) else set()

        refill_sem = recommender.recommend_from_pool(
            user_input=user_input,
            ranges=ranges,
            pool_idx=pool_idx_wide,
            k=missing,
            max_per_artist=4,
            include_artists=artists or [],
            include_genres=include_genres_final or [],
            include_mode="prefer",          # <-- niente intrusi anche nel wide
            exclude_artists=exclude_artists,
            exclude_genres=exclude_genres,
            exclude_track_ids=already,
            allow_explicit=allow_explicit,
            dontcare=dontcare,
            shuffle_within_top=True,
            random_state=seed + 45,
            include_keywords=keywords,
            exclude_keywords=exclude_keywords,
        )

        if len(refill_sem):
            playlist_df = pd.concat([playlist_df, refill_sem], ignore_index=True)
            playlist_df = _sort_and_dedup(playlist_df)

    current_app.logger.info(f"PASS B size: {len(playlist_df)}")

    # ----------------------------
    # PASS C (Discovery): fill using "bridge genres" extracted from current results
    # Keeps audio params/ranges fixed, expands only semantically via genres appearing in results.
    # ----------------------------
    if len(playlist_df) < TARGET and len(playlist_df) > 0:
        already = set(playlist_df["track_id"].astype(str)) if ("track_id" in playlist_df.columns) else set()

        bridge_genres = _bridge_genres_from_results(
            playlist_df,
            exclude_genres=exclude_genres,
            already_included_genres=include_genres_final,  # manual + region
            top_n=25,
        )

        seed_artists = _seed_artists_from_results(playlist_df, top_n=20)

        if bridge_genres or seed_artists:
            need = TARGET - len(playlist_df)
            if need > 0:
                fill2 = recommender.recommend_from_pool(
                    user_input=user_input,
                    ranges=ranges,
                    pool_idx=pool_idx_wide,            # <-- KEY: wide pool
                    k=need,                            # <-- only missing
                    max_per_artist=4,
                    include_artists=seed_artists,
                    include_genres=bridge_genres,
                    include_mode="prefer",
                    exclude_artists=exclude_artists,
                    exclude_genres=exclude_genres,
                    exclude_track_ids=already,
                    allow_explicit=allow_explicit,
                    dontcare=dontcare,
                    weight_overrides=None,
                    shuffle_within_top=True,
                    random_state=seed + 44,
                    include_keywords=keywords,
                    exclude_keywords=exclude_keywords,
                )

                if len(fill2):
                    playlist_df = pd.concat([playlist_df, fill2], ignore_index=True)

    current_app.logger.info(f"PASS C size: {len(playlist_df)}")

    # --- FINALIZE: dedup then refill to TARGET ---
    playlist_df = _sort_and_dedup(playlist_df)

    missing = TARGET - len(playlist_df)
    if missing > 0:
        already = set(playlist_df["track_id"].astype(str)) if ("track_id" in playlist_df.columns) else set()

        refill = recommender.recommend_from_pool(
            user_input=user_input,
            ranges=ranges,
            pool_idx=pool_idx_wide,
            k=missing,
            max_per_artist=4,
            include_artists=[],
            include_genres=[],
            include_mode="prefer",
            exclude_artists=exclude_artists,
            exclude_genres=exclude_genres,
            exclude_track_ids=already,
            allow_explicit=allow_explicit,
            dontcare=dontcare,
            weight_overrides=None,
            shuffle_within_top=True,
            random_state=seed + 45,
            include_keywords=keywords,
            exclude_keywords=exclude_keywords,
        )

        if len(refill):
            playlist_df = pd.concat([playlist_df, refill], ignore_index=True)
            playlist_df = _sort_and_dedup(playlist_df)

    # 1) quality gate: keep top 50 by popularity (after final dedup/refill)
    if "popularity" in playlist_df.columns:
        playlist_df["popularity"] = pd.to_numeric(playlist_df["popularity"], errors="coerce").fillna(0)
        playlist_df = playlist_df.sort_values("popularity", ascending=False)

    playlist_df = playlist_df.head(50).copy()

    # 2) playing order chosen by the user or by the preset
    playlist_df = order_playlist(playlist_df, flow)

    if request.args.get("format", "").lower() == "json":
        return jsonify(playlist_df.to_dict(orient="records"))

    notices = _artist_notices(
        recommender, artists, playlist_df, ranges, allow_explicit=allow_explicit,
        exclude_artists=exclude_artists, exclude_genres=exclude_genres,
    )
    genres_top = store.get_genres()

    defaults = {
        **form_values,
        "genre": genre_single,
        "artists": artists_raw,
        "genres": genres_raw,
        "exclude_artists": exclude_artists_raw,
        "exclude_genres": exclude_genres_raw,
        "region_isos": region_isos_raw,
        "allow_explicit": 1 if allow_explicit else 0,
        "keywords": keywords_raw,
        "exclude_keywords": exclude_keywords_raw,
        "popularity_tier": tier or "",
    }
    defaults["preset"] = preset
    defaults["flow"] = flow
    for f in RANGE_FEATURES:
        mn, mx = ranges.get(f, (None, None))
        if mn is not None:
            defaults[f"{f}_min"] = mn
        if mx is not None:
            defaults[f"{f}_max"] = mx

    # informative message when tempo is locked and results are short
    extra = ""
    if lock_tempo and len(playlist_df) < 50:
        tmin, tmax = ranges.get("tempo", (None, None))
        if tmin is not None or tmax is not None:
            extra = f" BPM bloccati ({tmin}–{tmax}): allarga l'intervallo per avere più brani."

    return render_template(
        "discovery/index.html",
        genres=genres_top,
        presets=list(PRESETS.keys()),
        defaults=defaults,
        results=playlist_df.to_dict(orient="records"),
        message=f"Playlist di {len(playlist_df)} brani.{extra}",
        notices=notices,
    )


@bp.route("/preset", methods=["GET"])
def preset():
    name = (request.args.get("name") or "").strip()
    p = PRESETS.get(name)
    if not p:
        return jsonify({"error": "preset_not_found"}), 404
    return jsonify({"name": name, **p})


@bp.route("/track_search", methods=["GET"])
def track_search():
    store = current_app.config["DATASTORE"]
    df = store.get_df()

    q = (request.args.get("q") or "").strip().lower()
    if len(q) < 2:
        return jsonify([])

    name = df["track_name"].astype(str).str.lower()
    artists = df["artists"].astype(str).str.lower()

    mask = name.str.contains(q, regex=False) | artists.str.contains(q, regex=False)
    hits = df.loc[mask, ["track_id", "track_name", "artists", "popularity"]].copy()

    if hits.empty:
        return jsonify([])

    if "popularity" in hits.columns:
        hits["popularity"] = pd.to_numeric(hits["popularity"], errors="coerce").fillna(0)
        hits = hits.sort_values("popularity", ascending=False)

    hits = hits.head(10)

    results = []
    for _, rr in hits.iterrows():
        tid = str(rr.get("track_id", ""))
        label = f'{rr.get("track_name","")} — {_normalize_artists_field(rr.get("artists",""))}'
        results.append({"track_id": tid, "label": label})

    return jsonify(results)


@bp.route("/track_features", methods=["GET"])
def track_features():
    store = current_app.config["DATASTORE"]
    df = store.get_df()

    track_id = (request.args.get("track_id") or "").strip()
    if not track_id:
        return jsonify({"error": "missing_track_id"}), 400

    row = df.loc[df["track_id"].astype(str) == track_id]
    if row.empty:
        return jsonify({"error": "track_not_found"}), 404

    r = row.iloc[0]

    return jsonify(
        {
            "track_id": track_id,
            "label": f'{r.get("track_name","")} — {_normalize_artists_field(r.get("artists",""))}',
            "features": {
                "danceability": float(r.get("danceability", 0.5)),
                "energy": float(r.get("energy", 0.5)),
                "instrumentalness": float(r.get("instrumentalness", 0.5)),
                "valence": float(r.get("valence", 0.5)),
                "acousticness": float(r.get("acousticness", 0.2)),
                "speechiness": float(r.get("speechiness", 0.1)),
                "liveness": float(r.get("liveness", 0.1)),
                "tempo": float(r.get("tempo", 120.0)),
                "loudness": float(r.get("loudness", -10.0)),
                "key": int(float(r.get("key", -1))),
                "mode": int(float(r.get("mode", 1))),
                "time_signature": int(float(r.get("time_signature", 4))),
            },
        }
    )


@bp.route("/genre_search", methods=["GET"])
def genre_search():
    """
    Task #2: robust genre search.
    Supports substring + multi-token (e.g. "brit pop", "italia", "rock").
    """
    store = current_app.config["DATASTORE"]

    q = (request.args.get("q") or "").strip()
    if len(q) < 2:
        return jsonify([])

    genres = store.get_all_genres()  # list[str]
    hits = search_genres(genres, q, limit=200)
    return jsonify(hits)


@bp.route("/artist_search", methods=["GET"])
def artist_search():
    store = current_app.config["DATASTORE"]
    q = (request.args.get("q") or "").strip().lower()

    if len(q) < 3:
        return jsonify([])

    artists = getattr(store, "ui_artists", [])
    if not artists:
        return jsonify([])

    out: List[str] = []

    for a in artists:
        al = a.lower()
        if al.startswith(q):
            out.append(a)
            if len(out) >= 50:
                return jsonify(out)

    for a in artists:
        al = a.lower()
        if q in al and not al.startswith(q):
            out.append(a)
            if len(out) >= 50:
                break

    return jsonify(out)