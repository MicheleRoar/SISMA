"""Starred tracks: saved, and played first where they fit."""
import pytest

from app.services.favorites import Favorites

RULE = {"name": "x", "start": "11:00", "end": "12:30", "weeks": 1, "weekdays": [1, 2]}


def test_saved_and_shared(tmp_path):
    one, other = Favorites(tmp_path / "f.json"), Favorites(tmp_path / "f.json")
    one.set("a", True)
    other.set("b", True)
    assert one.ids() == ["b", "a"]
    one.set("b", False)
    assert other.ids() == ["a"]


@pytest.fixture
def app(tmp_path):
    from app import create_app
    try:
        app = create_app()
    except FileNotFoundError:
        pytest.skip("dataset not available")
    app.config["FAVORITES"] = Favorites(tmp_path / "f.json")
    return app


def _plan(client, discovery, **more):
    plan = client.post("/planner/api/prepare_plan", json={"discovery": discovery, "rule": RULE, "window_start_iso": "2026-12-28", **more}).json["plan"]
    return next(iter(plan["slots"].values()))["playlistsByDay"]


@pytest.mark.parametrize("italian", [False, True])
def test_starred_tracks_play_first_where_they_fit(app, italian):
    import numpy as np
    from app.services.genre_rules import _in_genre, _limits
    from app.services.planner_service import PlannerService
    client, planner = app.test_client(), PlannerService.from_app(app)
    slot = client.get("/planner/api/calendar").json["slots"][0]["discovery"]
    df = planner.rec.df
    rows = _in_genre(planner, slot, _limits(planner, slot, np.arange(len(df))))
    rows = rows[np.isin(rows, planner._italian_rows) == italian]
    fits = df.iloc[rows].sort_values("popularity").drop_duplicates("artists")["track_id"].head(4).tolist()  # the least likely
    outside = df[df["tempo"] > 150]["track_id"].iloc[0]
    if len(fits) < 4:
        pytest.skip("dataset too small")
    for t in fits + [outside]:
        assert client.post("/api/favorites", json={"track_id": t, "starred": True}).status_code == 200
    days = _plan(client, slot)
    heard = [t["track_id"] for tracks in days.values() for t in tracks]
    assert all(heard.count(t) == 1 for t in fits) and outside not in heard
    # regenerated, they stay; already in another slot of the plan, they are not repeated
    again = [t["track_id"] for tracks in _plan(client, slot, recent=heard).values() for t in tracks]
    assert set(fits) <= set(again)
    if italian:
        return  # the reduced dataset has too few of them not to repeat any
    other = [t["track_id"] for tracks in _plan(client, slot, exclude_by_day={"2027-01-03": fits}).values() for t in tracks]
    assert not set(fits) & set(other)


def test_bad_track(app):
    assert app.test_client().post("/api/favorites", json={"track_id": "../x", "starred": True}).status_code == 400


def test_every_fitting_track_can_be_searched_in_the_planner(app):
    import numpy as np
    from app.services.genre_rules import _in_genre, _limits
    from app.services.planner_service import PlannerService
    client, planner = app.test_client(), PlannerService.from_app(app)
    slot = client.get("/planner/api/calendar").json["slots"][0]["discovery"]
    df = planner.rec.df
    fits = set(df["track_id"].iloc[_in_genre(planner, {**slot, "italian_share": 0}, _limits(planner, slot, np.arange(len(df))))])
    found = client.post("/planner/api/candidates", json={"discovery": slot, "day_iso": "2026-12-28", "k": 100}).json["tracks"]
    assert {t["track_id"] for t in found} == fits
