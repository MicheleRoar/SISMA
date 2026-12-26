# Run with: python -m pytest tests
import json
import time

import duckdb
import pandas as pd
import pytest
from flask import Flask

from app.blueprints.extender import bp
from app.services import reccobeats, spotify_client
from app.services.catalog import Catalog
from app.services.data_store import DataStore
from app.services.extender_service import ExtenderService
from app.services.extensions import FEATURE_COLS, TRACK_COLUMNS
from app.services.jobs import JobRunner
from app.services.spotify_client import SpotifyClient, SpotifyError, parse_playlist_id

FEATS = dict(zip(FEATURE_COLS, [0.5, 0.6, 1, -8.0, 1, 0.05, 0.2, 0.0, 0.1, 0.7, 100.0, 4]))


def sid(tag):
    return tag.ljust(22, "0")


def track(tag, name, artists, pop=50, date="2023-01-01", **kw):
    return {"id": sid(tag), "name": name, "popularity": pop, "duration_ms": 1, "explicit": 0,
            "artists": artists, "id_artists": [sid(a) for a in artists], "release_date": date, **FEATS, **kw}


@pytest.fixture
def env(tmp_path):
    archive = pd.DataFrame([track("old", "Old Song", ["Anna"]), track("hidden", "Hidden", ["Bob"])])
    archive[TRACK_COLUMNS].to_csv(tmp_path / "tracks.csv", index=False)
    cols = ["id", "followers", "genres", "name", "popularity"]
    pd.DataFrame([
        [sid("Anna"), 5, "['italian pop']", "Anna", 40],
        [sid("Bob"), 5, "[]", "Bob", 40],
    ], columns=cols).to_csv(tmp_path / "artists.csv", index=False)
    pd.DataFrame([
        [sid("Anna"), 9, "['new pop']", "Anna", 50],
        [sid("Bob"), 9, "[\"children's jazz\", 'jazz']", "Bob", 50],
        [sid("Cleo"), 9, "['jazz']", "Cleo", 50],
        [sid("Dan"), 9, "[]", "Dan", 50],
    ], columns=cols).to_csv(tmp_path / "cat_artists.csv", index=False)
    cat = pd.DataFrame([
        track("old", "Old Song", ["Anna"]),
        track("oldrm", "Old Song - Remastered 2020", ["Anna"], 80),
        track("hidden", "Hidden", ["Bob"]),
        track("new", "New Song", ["Anna", "Cleo"], 70),
        track("nogenre", "No Genre", ["Dan"], 60),
        track("notempo", "No Tempo", ["Cleo"], 65, tempo=0.0),
        track("ancient", "Ancient", ["Cleo"], 55, date="1980"),
        track("jp1", "夜", ["Cleo"], 45), track("jp2", "朝", ["Cleo"], 44),
    ])
    for c in ("artists", "id_artists"):
        cat[c] = cat[c].map(json.dumps)
    duckdb.sql("SELECT * FROM cat").write_parquet(str(tmp_path / "cat.parquet"))

    ext = tmp_path / "extensions"

    def store():
        return DataStore(str(tmp_path / "tracks.csv"), str(tmp_path / "artists.csv"), extensions_dir=ext)

    service = ExtenderService(
        Catalog(tmp_path / "cat.parquet", tmp_path / "cat_artists.csv", tmp_path / "artists.csv"), ext)
    return service, store


def names(preview):
    return list(preview["tracks"]["name"])


def test_catalog_preview_filters_and_dedups(env):
    service, store = env
    p = service.preview_catalog(store(), {"year_from": 2021, "min_popularity": 40}, print)
    assert names(p) == ["New Song", "No Genre", "Hidden", "夜", "朝"]
    assert p["summary"]["duplicates"] == 1
    # The archive vocabulary wins for artists it already knows.
    assert p["artists"][sid("Anna")]["genres"] == ["italian pop"]

    assert names(service.preview_catalog(store(), {"genres": ["children's jazz"], "min_popularity": 0}, print)) == ["Hidden"]
    assert names(service.preview_catalog(store(), {"genres": ["italian pop"], "min_popularity": 0}, print)) == ["New Song"]
    assert names(service.preview_catalog(store(), {"artists": ["DAN"], "min_popularity": 0}, print)) == ["No Genre"]
    assert names(service.preview_catalog(store(), {"artists": ["nobody"], "min_popularity": 0}, print)) == []


def test_apply_load_and_undo(env):
    from app.services.extensions import set_batch_active
    service, store = env
    base = store()
    assert set(base.get_df()["track_name"]) == {"Old Song"}
    p = service.preview_catalog(base, {"min_popularity": 0}, print)
    every = list(p["tracks"]["id"])

    r = service.apply(p, every, {})
    assert r["skipped_no_genre"] == 1
    after = store()
    df = after.get_df().set_index("track_name")
    assert {"New Song", "Hidden", "夜"} <= set(df.index) and "No Genre" not in df.index
    assert df.loc["New Song", "genres_list"] == ["italian pop", "jazz"]
    assert after.extension_ids == [r["batch"]["id"]]
    assert names(service.preview_catalog(base, {"min_popularity": 0}, print)) == ["No Genre"]

    service.apply(p, [sid("nogenre")], {sid("Dan"): ["Lounge "]})
    assert store().get_df().set_index("track_name").loc["No Genre", "genres_list"] == ["lounge"]

    set_batch_active(service.ext_dir, r["batch"]["id"], False)
    assert set(store().get_df()["track_name"]) == {"Old Song", "No Genre"}
    with pytest.raises(KeyError):
        set_batch_active(service.ext_dir, "../archive", False)


class Resp:
    def __init__(self, data=None, status=200, headers=None):
        self.data, self.status_code, self.headers, self.ok = data, status, headers or {}, status < 400

    def json(self):
        return self.data


def test_spotify_old_and_new_shapes(monkeypatch):
    t = {"id": sid("x"), "type": "track"}
    calls = []

    def get(url, **kw):
        calls.append(url)
        if "new" in url:
            return Resp({"items": [{"item": t}, None, {"item": None}, {"item": {"id": "e", "type": "episode"}}]})
        return Resp(status=404) if url.endswith("/items") else Resp({"items": [{"track": t}]})

    monkeypatch.setattr(spotify_client.requests, "get", get)
    assert SpotifyClient("t").playlist_tracks("new") == [t]
    assert SpotifyClient("t").playlist_tracks("legacy") == [t]
    monkeypatch.setattr(spotify_client.requests, "get", lambda *a, **k: Resp(status=429, headers={"Retry-After": "9999"}))
    with pytest.raises(SpotifyError, match="9999"):
        SpotifyClient("t").playlists()


def test_parse_playlist_id():
    pid = "37i9dQZF1DXcBWIGoYBM5M"
    for v in (pid, f"https://open.spotify.com/intl-it/playlist/{pid}?si=1", f"spotify:playlist:{pid}"):
        assert parse_playlist_id(v) == pid
    assert parse_playlist_id("https://example.com") is None


def test_playlist_preview(env):
    service, store = env

    class Client:
        def playlist_tracks(self, pid):
            if pid == "bad":
                raise SpotifyError("no", 403)
            return [{"id": sid(i), "name": i, "artists": [{"name": "A"}]} for i in ("old", "new", "notempo", "unknown")]

        def artist_genres(self, ids):
            raise SpotifyError("no", 403)

    p = service.preview_playlists(store(), Client(), ["ok", "bad"], print, use_reccobeats=False)
    assert names(p) == ["New Song"]
    assert {m["id"] for m in p["missing"]} == {sid("notempo"), sid("unknown")}
    assert p["summary"] | {"read": 4, "present": 1, "playlists_failed": 1} == p["summary"]


def test_reccobeats_fallback(env, monkeypatch):
    service, store = env
    calls = []

    def get(url, params, **kw):
        calls.append((url.rsplit("/", 1)[1], params["ids"].split(",")))
        href = "https://open.spotify.com/track/" + sid("fresh")
        if url.endswith("/track"):
            return Resp({"content": [{"id": "uuid", "href": href, "popularity": 33}]})
        return Resp({"content": [{"id": "uuid", "href": href, **{c: FEATS[c] for c in reccobeats.PROVIDED}, "tempo": 123.0}]})

    monkeypatch.setattr(reccobeats.requests, "get", get)

    class Client:
        def playlist_tracks(self, pid):
            t = {"artists": [{"id": sid("Zoe"), "name": "Zoe"}], "album": {"release_date": "2026-11-01"}}
            return [{**t, "id": sid(i), "name": i} for i in ("new", "fresh", "unknown")]

        def artist_genres(self, ids):
            return {sid("Zoe"): ["nu jazz"]}

    base = store()
    p = service.preview_playlists(base, Client(), ["ok"], print)
    # Tracks in the local catalog are never sent out.
    assert calls == [("audio-features", [sid("fresh"), sid("unknown")]), ("track", [sid("fresh")])]
    assert names(p) == ["New Song", "fresh"] and p["summary"]["reccobeats"] == 1
    assert [m["id"] for m in p["missing"]] == [sid("unknown")]
    assert [t["features_source"] for t in service.preview_json(p)["tracks"]] == ["catalog", "reccobeats"]

    service.apply(p, list(p["tracks"]["id"]), {})
    row = store().get_df().set_index("track_name").loc["fresh"]
    assert (row["tempo"], row["popularity"], row["features_source"]) == (123.0, 33, "reccobeats")
    assert store().get_df().set_index("track_name").loc["Old Song", "features_source"] == "archive"

    # If ReccoBeats is down, the catalog tracks are still usable.
    monkeypatch.setattr(reccobeats.requests, "get", lambda *a, **k: Resp(status=500))
    service.ext_dir = service.ext_dir / "other"
    p = service.preview_playlists(base, Client(), ["ok"], print)
    assert names(p) == ["New Song"] and "500" in p["summary"]["warning"]


def test_http_flow(env):
    service, store = env
    app = Flask(__name__)
    app.register_blueprint(bp)
    app.config.update(DATASTORE=store(), EXTENDER_SERVICE=service, EXTENDER_JOBS=JobRunner())
    c = app.test_client()
    assert c.post("/extender/api/preview/catalog", json={"year_from": "x"}).status_code == 400
    assert c.post("/extender/api/preview/spotify", json={"token": "t", "playlists": ["zzz"]}).status_code == 400
    job = c.post("/extender/api/preview/catalog", json={"min_popularity": "0"}).get_json()["job_id"]
    for _ in range(100):
        r = c.get(f"/extender/api/jobs/{job}").get_json()
        if r["status"] != "running":
            break
        time.sleep(0.05)
    assert r["status"] == "done", r
    assert [a["name"] for a in r["preview"]["artists_without_genres"]] == ["Dan"]
    body = {"job_id": job, "track_ids": [sid("new")]}
    r = c.post("/extender/api/apply", json=body).get_json()
    assert r["ok"] and r["needs_reload"] and r["batch"]["tracks"] == 1
    assert c.post("/extender/api/apply", json=body).status_code == 409
    r = c.post(f"/extender/api/batches/{r['batch']['id']}", json={"active": False}).get_json()
    assert r["ok"] and not r["needs_reload"]


def exportify_csv(rows):
    head = ("Track URI,Track Name,Artist Name(s),Release Date,Duration (ms),Popularity,Explicit,Genres,"
            "Danceability,Energy,Key,Loudness,Mode,Speechiness,Acousticness,Instrumentalness,Liveness,Valence,Tempo,Time Signature")
    return "\n".join([head] + [
        f'spotify:track:{sid(i)},"{n}","{a}",2026-02-25,175121,63,false,"{g}",0.7,0.8,0,-4,0,0.07,0.003,0,0.07,0.6,{bpm},4'
        for i, n, a, g, bpm in rows]).encode()


def test_exportify_import(env):
    import io
    service, store = env
    app = Flask(__name__)
    app.register_blueprint(bp)
    app.config.update(DATASTORE=store(), EXTENDER_SERVICE=service, EXTENDER_JOBS=JobRunner())
    c = app.test_client()

    def upload(data):
        return c.post("/extender/api/preview/csv", data={"file": (io.BytesIO(data), "x/Sanremo.csv")})

    assert upload(b"a,b\n1,2").status_code == 400
    assert c.post("/extender/api/preview/csv").status_code == 400
    data = exportify_csv([
        ("old", "Old Song", "Anna", "", 100), ("s1", "Per sempre", "Anna;Zoe", "neomelodico", 123.015),
        ("s2", "Altra", "Zoe", "neomelodico,indie", 90), ("s3", "Senza", "Dan", "", 90), ("s4", "Vuota", "Anna", "", "")])
    job = upload(data).get_json()["job_id"]
    for _ in range(100):
        r = c.get(f"/extender/api/jobs/{job}").get_json()
        if r["status"] != "running":
            break
        time.sleep(0.05)
    p = r["preview"]
    assert p["source"] == "Exportify: Sanremo.csv"
    assert (p["summary"]["read"], p["summary"]["present"], p["summary"]["missing"]) == (5, 1, 1)
    # Known artists keep the archive genres, new ones use the file's.
    assert {t["name"]: t["genres"] for t in p["tracks"]} == {
        "Per sempre": ["italian pop", "neomelodico", "indie"], "Altra": ["neomelodico", "indie"], "Senza": []}
    assert c.post("/extender/api/apply", json={"job_id": job, "track_ids": [t["id"] for t in p["tracks"]]}).get_json()["ok"]
    row = store().get_df().set_index("track_name").loc["Per sempre"]
    assert (row["tempo"], row["year"], row["features_source"]) == (123.015, 2026, "exportify")


def test_slot_preview(env):
    service, store = env
    profile = {"label": "Prova", "genres": ["jazz"], "exclude_genres": ["new pop"], "exclude_artists": [], "exclude_words": ["夜"],
               "ranges": {"tempo": [90, 110], "energy": [0.5, 0.7], "danceability": [0.4, 0.6], "valence": [0.6, 0.8]}}
    options = dict(italian_only=False, year_from=None, year_to=None, min_popularity=0, limit=50, progress=print)
    # "No Tempo" is out of the limits.
    p = service.preview_slot(store(), profile, **options)
    assert names(p) == ["Ancient", "Hidden", "朝"]
    assert list(p["tracks"]["clean_year"]) == [1980, 2023, 2023]
    assert names(service.preview_slot(store(), profile, **{**options, "year_to": 1999})) == ["Ancient"]
    assert names(service.preview_slot(store(), {**profile, "ranges": {**profile["ranges"], "tempo": [50, 60]}}, **options)) == []
    # Anna is Italian for the archive.
    assert names(service.preview_slot(store(), profile, **{**options, "italian_only": True})) == ["New Song"]

    service.apply(p, list(p["tracks"]["id"]), {})
    assert store().get_df().set_index("track_name").loc["Ancient", "year"] == 1980


def test_every_slot_is_a_profile():
    from app.services.slot_profiles import slot_profiles
    profiles = slot_profiles()
    assert len(profiles) == 35 and all(p["genres"] and p["ranges"]["tempo"][0] > 0 for p in profiles.values())
