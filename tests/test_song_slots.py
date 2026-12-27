"""The slots of one song say the same as the Planner."""
import numpy as np
import pytest

from app.services.genre_rules import _in_genre, _limits
from app.services.planner_service import PlannerService


@pytest.fixture
def app(tmp_path):
    from app import create_app
    from app.services.favorites import Favorites
    from app.services.genre_rules import GenreRules
    from app.services.song_rules import SongRules
    try:
        app = create_app()
    except FileNotFoundError:
        pytest.skip("dataset not available")
    app.config.update(SONG_RULES=SongRules(tmp_path / "s.json"), GENRE_RULES=GenreRules(tmp_path / "g.json"), FAVORITES=Favorites(tmp_path / "f.json"))
    return app


def test_every_slot_agrees_with_the_planner_and_has_a_reason(app):
    client, planner = app.test_client(), PlannerService.from_app(app)
    df, slots = planner.rec.df, client.get("/planner/api/calendar").json["slots"]
    fits = [set(_in_genre(planner, s["discovery"], _limits(planner, s["discovery"], np.arange(len(df)))).tolist()) for s in slots]
    rows = np.random.default_rng(1).choice(len(df), 25).tolist() + sorted(fits[0])[:5]
    for row in rows:
        found = client.get("/visualizer/api/slots_of", query_string={"track_id": df["track_id"].iloc[row]}).json["slots"]
        assert [s["fits"] for s in found] == [row in f for f in fits]
        assert all(bool(s["why"]) != s["fits"] and all(w["kind"] != "other" for w in s["why"]) for s in found)


def test_search(app):
    client, df = app.test_client(), PlannerService.from_app(app).rec.df
    song = df.iloc[0]
    find = lambda q: [s["id"] for s in client.get("/visualizer/api/find", query_string={"q": q}).json]
    assert find(f"https://open.spotify.com/track/{song['track_id']}?si=x") == [song["track_id"]]
    assert find(str(song["track_name"]).upper()) and not find("zzqqxx") and not find(" ")
    assert client.get("/visualizer/api/slots_of?track_id=no").status_code == 404


def _choose(client, action, track_id, scope, undo=False):
    return client.post("/planner/api/songs/choose", json={"action": action, "track_id": track_id, "scope": scope, "undo": undo}).status_code


def _heard(client, slot):
    rule = {"name": "x", "start": "11:00", "end": "12:30", "weeks": 1, "weekdays": [1, 2]}
    plan = client.post("/planner/api/prepare_plan", json={"discovery": slot, "rule": rule, "window_start_iso": "2026-12-28"}).json["plan"]
    return [t["track_id"] for tracks in next(iter(plan["slots"].values()))["playlistsByDay"].values() for t in tracks]


@pytest.mark.parametrize("which", [0, 1, 9])
def test_a_song_put_in_by_hand_skips_the_genres_not_the_limits(app, which):
    client, planner = app.test_client(), PlannerService.from_app(app)
    slot, df = client.get("/planner/api/calendar").json["slots"][which]["discovery"], planner.rec.df
    free = {**slot, "genres": "", "exclude_genres": "", "exclude_keywords": "", "exclude_artists": ""}
    ids = lambda d: set(df["track_id"].iloc[_in_genre(planner, d, _limits(planner, d, np.arange(len(df))))])
    limits, right = ids(free), ids(slot)
    italian = set(df["track_id"].iloc[planner._italian_rows])
    outsiders = [sorted((limits - right) & italian)[:1], sorted(limits - right - italian)[:1]]
    songs = [t for group in outsiders for t in group]
    too_far = next(t for t in df["track_id"] if t not in limits)
    for t in songs + [too_far]:
        assert _choose(client, "add", t, slot["slot_key"]) == 200
    heard = _heard(client, slot)
    assert songs and all(heard.count(t) == 1 for t in songs) and too_far not in heard
    seen = {s["discovery"]["slot_key"]: s for s in client.get("/visualizer/api/slots_of", query_string={"track_id": songs[0]}).json["slots"]}
    assert seen[slot["slot_key"]]["hand"] == "add" and seen[slot["slot_key"]]["fits"]
    found = client.post("/planner/api/candidates", json={"discovery": slot, "day_iso": "2026-12-28"}).json["tracks"]
    assert set(songs) <= {t["track_id"] for t in found}


def test_an_excluded_song_never_plays(app):
    client = app.test_client()
    slots = [s["discovery"] for s in client.get("/planner/api/calendar").json["slots"][:2]]
    song = _heard(client, slots[0])[0]
    client.post("/api/favorites", json={"track_id": song, "starred": True})  # even with a star
    assert song in _heard(client, slots[0])
    assert _choose(client, "exclude", song, slots[0]["slot_key"]) == 200
    assert song not in _heard(client, slots[0])
    _choose(client, "exclude", song, slots[0]["slot_key"], undo=True)
    assert song in _heard(client, slots[0])
    _choose(client, "exclude", song, "*")
    assert song not in _heard(client, slots[0])
    state = client.get("/visualizer/api/slots_of", query_string={"track_id": song}).json
    assert state["everywhere"] and not any(s["fits"] for s in state["slots"])
    assert [s["id"] for s in client.get("/visualizer/api/song_choices").json] == [song]
    assert app.config["RECOMMENDER"].never() == {song}
    assert _choose(client, "add", song, "*") == 400 and _choose(client, "exclude", song, "?") == 400


def test_a_genre_can_come_back_without_being_asked_for(app):
    client = app.test_client()
    client.post("/planner/api/genres/choose", json={"action": "allow", "genre": "country rock", "scope": "*"})
    for s in client.get("/planner/api/calendar").json["slots"]:
        assert "country rock" not in s["discovery"]["exclude_genres"].split(",") + s["discovery"]["genres"].split(",")


def test_the_genre_does_not_count_for_a_favourite(app):
    client, planner = app.test_client(), PlannerService.from_app(app)
    slot, df = client.get("/planner/api/calendar").json["slots"][1]["discovery"], planner.rec.df
    ids = lambda d: set(df["track_id"].iloc[_in_genre(planner, d, _limits(planner, d, np.arange(len(df))))])
    wrong = ids({**slot, "genres": "", "exclude_genres": ""}) - ids(slot) - set(df["track_id"].iloc[planner._italian_rows])
    song, limits = sorted(wrong)[0], ids({**slot, "genres": "", "exclude_genres": "", "exclude_keywords": "", "exclude_artists": ""})
    banned_word = next((t for t in sorted(limits - ids({**slot, "genres": "", "exclude_genres": ""}))), None)
    outside = next(t for t in df["track_id"] if t not in limits)
    state = lambda: next(s for s in client.get("/visualizer/api/slots_of", query_string={"track_id": song}).json["slots"] if s["discovery"]["slot_key"] == slot["slot_key"])
    assert song not in _heard(client, slot) and not state()["fits"]
    for t in filter(None, (song, banned_word, outside)):
        client.post("/api/favorites", json={"track_id": t, "starred": True})
    heard = _heard(client, slot)
    assert heard.count(song) == 1 and outside not in heard and banned_word not in heard
    assert state()["fits"] and state()["any_genre"]
    found = client.post("/planner/api/candidates", json={"discovery": slot, "day_iso": "2026-12-28"}).json["tracks"]
    assert song in {t["track_id"] for t in found}
    _choose(client, "exclude", song, slot["slot_key"])
    assert song not in _heard(client, slot) and not state()["fits"]
