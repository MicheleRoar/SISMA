import pandas as pd
import pytest

from app.services.clean_copy import CleanCopy
from app.services.clean_dataset import build
from app.services.data_store import DataStore
from app.services.extensions import ARTIST_COLUMNS, SOURCE_COLUMN, TRACK_COLUMNS, delete_batch, list_batches, rename_batch, write_batch


def track(i, name, artists=("a1",), popularity=50, date="2020"):
    row = dict.fromkeys(TRACK_COLUMNS, 0.5)
    row.update(id=i, name=name, artists=[a.upper() for a in artists], id_artists=list(artists), popularity=popularity,
               duration_ms=200_000, explicit=0, release_date=date, key=1, mode=1, time_signature=4, tempo=100)
    return row


@pytest.fixture
def data(tmp_path):
    archive = tmp_path / "archive"
    archive.mkdir()
    artists = pd.DataFrame([["a1", "A1", 1, 50, "['soul']"], ["a2", "A2", 9, 50, "['pop']"], ["k", "K", 1, 50, "['k-pop']"]],
                           columns=["id", "name", "followers", "popularity", "genres"])[ARTIST_COLUMNS]
    artists.to_csv(archive / "artists.csv", index=False)
    base = pd.DataFrame([track("old", "old SONG", date="1971-03"), track("rep", "Old Song - Remastered", popularity=20), track("kpop", "Love", ("k",))])
    base.assign(artists=base["artists"].map(str), id_artists=base["id_artists"].map(str)).to_csv(archive / "tracks.csv", index=False)

    def add(source, *rows):
        return write_batch(archive / "extensions", pd.DataFrame(rows).assign(**{SOURCE_COLUMN: "catalog"}), artists.iloc[:0], source)["id"]
    return tmp_path, add


def load(data):
    clean = CleanCopy.open(data / "clean")
    return DataStore(str(clean.tracks), str(clean.artists), extensions_dir=data / "archive" / "extensions", venue_filter=True, clean_copy=clean)


def test_build_merge_and_pending(data):
    folder, add = data
    assert CleanCopy.open(folder / "clean") is None
    first = add("Spotify (1 playlist)", track("hand", "by hand", ("k",)))
    assert build(folder) == 2
    store = load(folder)
    df = store.get_df().set_index("track_id")
    assert set(df.index) == {"old", "hand"} and df.loc["old", "track_name"] == "Old SONG" and df.loc["old", "year"] == 1971
    assert store.clean_copy.merged == [first] and store.extension_ids == [] and {"rep", "kpop"} <= store.cleaned_out_ids

    second = add("Catalogo locale 2021-2025, popolarità da 55", track("new", "NEW SONG HERE", ("a1", "a2")), track("kpop2", "Mine", ("k",)))
    store = load(folder)
    assert store.extension_ids == [second] and set(store.get_df()["track_id"]) == {"old", "hand", "new"}

    build(folder, {first, second})
    store = load(folder)
    df = store.get_df().set_index("track_id")
    assert store.extension_ids == [] and set(df.index) == {"old", "hand", "new"}
    assert df.loc["new", "track_name"] == "New Song Here" and str(df.loc["new", "artists"]) == "['A2', 'A1']"


def test_rename_and_delete(data):
    folder, add = data
    ext = folder / "archive" / "extensions"
    batch = add("Catalogo locale 2021-2025, popolarità da 55", track("n", "N"))
    rename_batch(ext, batch, "Nuovi")
    assert [(b["name"], b["source"][:15]) for b in list_batches(ext)] == [("Nuovi", "Catalogo locale")]
    delete_batch(ext, batch)
    assert list_batches(ext) == [] and list(ext.iterdir()) == []
    for bad in (batch, "../archive"):
        with pytest.raises(KeyError):
            delete_batch(ext, bad)


def test_repeats_and_songs_chosen_by_hand():
    from app.services.clean_dataset import drop_repeats

    songs = [  # id, title, artists, popularity
        ("duet", "Die With A Smile", ["gaga", "mars"], 100), ("duet_hand", "Die With A Smile", ["mars", "gaga"], 87),
        ("feat", "Sogna ragazzo", ["alfa", "vecchioni"], 58), ("solo_hand", "Sogna ragazzo", ["vecchioni"], 49),
        ("old", "Canzone", ["x", "z"], 20), ("new_hand", "Canzone", ["x"], 60),
        ("mine_hand", "Nuova", ["y"], 0), ("live", "Sogna ragazzo", ["vecchioni", "w"], 10),
    ]
    df = pd.DataFrame([{"id": i, "name": n, "id_artists": a, "popularity": p, "genres": ["pop"]} for i, n, a, p in songs])
    kept = set(drop_repeats(df, {i for i, *_ in songs if i.endswith("_hand")})["id"])
    assert kept == {"duet", "feat", "solo_hand", "new_hand", "mine_hand"}
