import json

import duckdb
import pandas as pd
import pytest

from app.services import cleaning
from app.services.cleaning import SongIndex, build_decisions, release_year, song_key
from app.services.data_store import DataStore
from app.services.extensions import TRACK_COLUMNS
from tests.test_extender import sid, track

GENRES = {"Pop": ["pop"], "Other": ["pop"], "Ital": ["italian pop"], "Tales": ["hoerspiel"], "Kids": ["kindermusik"],
          "Comic": ["comedy"], "Rapper": ["italian hip hop"], "Bach": ["baroque"], "Glenn": ["classical piano"], "Andras": ["classical piano"], "None": []}


@pytest.mark.parametrize("a,b,same", [
    ("Song", "Song - Remastered 2011", True),
    ("Song (2008 Remaster)", "Song - Live", True),
    ("Song", "Song - DJ X Remix", False),
    ("Song (Pt. 1)", "Song (Pt. 2)", False),
    ("夜", "朝", False),
])
def test_song_key(a, b, same):
    assert (song_key(a, "x") == song_key(b, "x")) is same
    assert song_key(a, "x") != song_key(a, "y")


def test_release_year():
    assert list(release_year(pd.Series(["1985", "1985-03", "2001-02-03", None]))) == [1985, 1985, 2001, 0]


@pytest.fixture
def data(tmp_path):
    rows = [
        track("orig", "Hit - Remastered 2009", ["Pop"], 60, "2009"),
        track("live", "Hit - Live", ["Pop"], 70, "1999-01-01"),
        track("cover", "Hit", ["Other"], 50, "2015-01-01"),
        track("tale", "Folge 1", ["Tales"], 60), track("kid", "Alphabet", ["Kids"], 60),
        track("talk", "Speech", ["Pop"], 40, speechiness=0.9),
        track("rap", "Barre", ["Rapper"], 20, speechiness=0.8),
        track("ital", "Canzone", ["Ital"], 40), track("obscure", "Nobody", ["Other"], 40),
        track("b1", "Goldberg", ["Bach", "Glenn"], 50), track("b2", "Goldberg", ["Bach", "Andras"], 50),
        track("joke", "Joke", ["Comic"], 60, speechiness=0.5), track("comicsong", "Party", ["Comic"], 60),
        track("dead", "Relinked", ["Pop"], 45),
        track("nog", "X", ["None"], 50),
    ]
    tracks = pd.DataFrame(rows)[TRACK_COLUMNS]
    cat = tracks.copy()
    pop25 = {"ital": 16, "obscure": 3, "dead": 0}
    cat["popularity"] = [next((v for k, v in pop25.items() if sid(k) == i), p) for i, p in zip(cat.id, cat.popularity)]
    cat = pd.concat([cat, pd.DataFrame([track("first", "Hit", ["Pop"], 5, "1971"),
                                        track("wrong", "Hit", ["Pop"], 5, "1950"),
                                        track("alive", "Relinked", ["Pop"], 48),
                                        track("ital2", "Canzone - Remaster", ["Ital"], 33)])[TRACK_COLUMNS]])
    for c in ("artists", "id_artists"):
        cat[c] = cat[c].map(json.dumps)
        tracks[c] = tracks[c].map(str)
    duckdb.sql("SELECT * FROM cat").write_parquet(str(tmp_path / "cat.parquet"))
    artists = pd.DataFrame([{"id": sid(k), "followers": 1, "genres": str(v), "name": k, "popularity": 50} for k, v in GENRES.items()])
    return tracks, artists, tmp_path


def test_decisions(data, monkeypatch):
    monkeypatch.setattr(cleaning, "MIN_GENRE_PERCENTILE", 0)
    tracks, artists, tmp = data
    d = build_decisions(tracks, artists, tmp / "cat.parquet").set_index("id")
    status = {k: d.status[sid(k)] for k in
              ("orig", "live", "cover", "tale", "kid", "talk", "rap", "ital", "obscure", "b1", "b2", "nog", "joke", "comicsong", "dead")}
    assert status == {"orig": "keep", "live": "duplicate", "cover": "keep", "tale": "spoken", "kid": "kids_noise",
                      "talk": "spoken", "rap": "keep", "ital": "keep", "obscure": "unknown",
                      "b1": "keep", "b2": "keep", "nog": "no_genre", "joke": "spoken", "comicsong": "keep", "dead": "keep"}
    assert d.year[sid("orig")] == 1971 and d.year[sid("cover")] == 2015
    assert d.popularity[sid("orig")] == 70 and d.popularity[sid("ital")] == 33
    assert d.use_id[sid("dead")] == sid("alive") and d.use_id[sid("orig")] == sid("orig")


def test_bulk_batch_keeps_first_release_year(data):
    from app.services.extensions import SOURCE_COLUMN, write_batch
    tracks, artists, tmp = data
    tracks.to_csv(tmp / "t.csv", index=False)
    artists.to_csv(tmp / "a.csv", index=False)
    new = pd.DataFrame([track("reissue", "Oldie", ["Pop"], 60, "2023-01-01", clean_year=1975)]).assign(**{SOURCE_COLUMN: "catalog"})
    write_batch(tmp / "ext", new, artists.iloc[:0], "test")
    df = DataStore(str(tmp / "t.csv"), str(tmp / "a.csv"), extensions_dir=tmp / "ext").get_df().set_index("track_id")
    assert df.year[sid("reissue")] == 1975 and df.year[sid("orig")] == 2009


def test_store_uses_decisions(data, monkeypatch):
    monkeypatch.setattr(cleaning, "MIN_GENRE_PERCENTILE", 0)
    tracks, artists, tmp = data
    tracks.to_csv(tmp / "t.csv", index=False)
    artists.to_csv(tmp / "a.csv", index=False)
    build_decisions(tracks, artists, tmp / "cat.parquet").to_csv(tmp / "d.csv", index=False)

    full = DataStore(str(tmp / "t.csv"), str(tmp / "a.csv"), cleaning_csv_path=str(tmp / "missing.csv"))
    assert len(full.get_df()) == 14 and (full.get_df()["year"] > 0).all()

    store = DataStore(str(tmp / "t.csv"), str(tmp / "a.csv"), cleaning_csv_path=str(tmp / "d.csv"))
    df = store.get_df().set_index("track_id")
    assert set(df.index) == {sid(k) for k in ("orig", "cover", "rap", "ital", "b1", "b2", "comicsong", "alive")}
    assert (df.year[sid("orig")], df.popularity[sid("orig")]) == (1971, 70)
    assert sid("tale") in store.cleaned_out_ids and sid("nog") not in store.cleaned_out_ids


def test_song_index_ignores_the_order_of_the_artists():
    index = SongIndex()
    index.add("t1", "One Dance (feat. Wizkid & Kyla)", ["drake", "wizkid"])
    index.add("t2", "Nocturne", ["chopin", "rubinstein"])
    assert index.has("other", "One Dance", ["kyla", "wizkid", "drake"])
    assert index.has("t1", "Any title", ["x"])
    assert not index.has("other", "One Dance", ["cover band"])
    assert not index.has("other", "Nocturne", ["pollini", "chopin"], {"chopin"})
    assert index.has("other", "Nocturne", ["rubinstein", "chopin"], {"chopin"})
