import pandas as pd
import pytest

from app.services.data_store import DataStore
from app.services.extensions import ARTIST_COLUMNS, SOURCE_COLUMN, TRACK_COLUMNS, write_batch
from app.services.venue_filter import unsuitable


def groups(name, genres, ms=200_000):
    out = unsuitable(pd.DataFrame([{"track_name": name, "genres_list": genres, "duration_ms": ms}]))
    return [g for g, rows in out.items() if rows[0]]


@pytest.mark.parametrize("name, genres", [
    ("Tum Hi Ho", ["filmi", "modern bollywood"]), ("Tibok", ["opm", "pop"]), ("Bensiz", ["turkish pop"]),
    ("Pristine", ["czech rock"]), ("Лето", ["pop"]), ("愛", ["mandopop"]), ("残響散歌", ["pop", "rock"]),
])
def test_far_markets(name, genres):
    assert groups(name, genres) == ["far_markets"]


@pytest.mark.parametrize("name, genres, ms", [
    ("Echoes", ["album rock", "art rock"], 1_412_000), ("Volare", ["italian pop"], 200_000), ("Ω", ["pop"], 200_000),
    ("Nocturne No. 2", ["polish classical piano", "classical"], 200_000), ("Hollywood Nights", ["hollywood"], 200_000),
    ("Johnny B. Goode", ["rock-and-roll"], 200_000), ("Take Five", ["cool jazz"], 200_000), ("Demons", ["pop"], 200_000),
    ("Azzurro", ["italian pop", "russian pop"], 200_000), ("Intro", ["indie rock"], 127_000), ("My Universe", ["permanent wave", "k-pop"], 200_000),
    ("Dragostea Din Tei 恋のマイアヒ", ["pop"], 200_000), ("Basket Case", ["pop punk"], 200_000),
])
def test_kept(name, genres, ms):
    assert groups(name, genres, ms) == []


@pytest.mark.parametrize("name, ms", [
    ("Chi-Chi - Take 1 / Alternate", 200_000), ("Ballad for a Friend - Witmark Demo - 1962", 200_000),
    ("School Spirit Skit 2", 60_000), ("Intro", 60_000), ("Song (Demo)", 200_000),
])
def test_drafts(name, ms):
    assert groups(name, ["pop"], ms) == ["drafts"]


def test_tracks_chosen_by_hand_stay(tmp_path):
    def track(i, name):
        row = dict.fromkeys(TRACK_COLUMNS, 0.5)
        row.update(id=i, name=name, artists=["X"], id_artists=["a1"], popularity=50, duration_ms=200_000, explicit=0, release_date="2020")
        return row
    base = pd.DataFrame([track("old", "Old")])
    base.assign(artists="['X']", id_artists="['a1']").to_csv(tmp_path / "t.csv", index=False)
    artists = pd.DataFrame([["a1", "X", 1, 50, ["k-pop"]]], columns=["id", "name", "followers", "popularity", "genres"])[ARTIST_COLUMNS]
    artists.assign(genres="['k-pop']").to_csv(tmp_path / "a.csv", index=False)
    for i, source in (("bulk", "Catalogo locale 2021-2025, popolarità da 55"), ("hand", "Spotify (1 playlist)")):
        write_batch(tmp_path / "ext", pd.DataFrame([track(i, i)]).assign(**{SOURCE_COLUMN: "catalog"}), artists, source)
    args = (str(tmp_path / "t.csv"), str(tmp_path / "a.csv"))
    store = DataStore(*args, extensions_dir=tmp_path / "ext", venue_filter=True)
    assert list(store.get_df()["track_id"]) == ["hand"] and store.cleaned_out_ids == {"old", "bulk"}
    assert len(DataStore(*args, extensions_dir=tmp_path / "ext").get_df()) == 3
