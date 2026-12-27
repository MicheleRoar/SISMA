"""Genres added and taken away in the Planner."""
import pytest

from app.services.calendar import rules_calendar
from app.services.genre_rules import ALL, GenreRules, slot_key


@pytest.fixture
def rules(tmp_path):
    return GenreRules(tmp_path / "genre_rules.json")


def _slots(rules):
    return {s["discovery"]["slot_key"]: s["discovery"] for s in rules.apply(rules_calendar())}


def test_without_choices_the_calendar_is_the_same(rules):
    slots = _slots(rules)
    assert len(slots) == len(rules_calendar()) == 27  # every slot has its own name
    for s in rules_calendar():
        mine = slots[slot_key(s["rule"])]
        assert {k: v for k, v in mine.items() if k != "slot_key"} == s["discovery"]


def test_last_choice_wins_and_is_remembered(rules, tmp_path):
    one, other = list(_slots(rules))[:2]
    has = lambda key, field: "rock" in _slots(rules)[key][field].split(",")
    rules.choose("add", " Rock ", ALL)
    assert has(one, "genres") and has(other, "genres")
    rules.choose("exclude", "rock", one)
    assert has(one, "exclude_genres") and not has(other, "exclude_genres")
    rules.choose("exclude", "rock", ALL)
    rules.choose("add", "rock", other)
    assert has(one, "exclude_genres") and has(other, "genres") and not has(other, "exclude_genres")
    assert GenreRules(tmp_path / "genre_rules.json").choices() == rules.choices()
    rules.undo("add", "rock", other)
    assert has(other, "exclude_genres")


def test_a_genre_never_wanted_can_come_back(rules):
    key = next(iter(_slots(rules)))
    assert "samba" in _slots(rules)[key]["exclude_genres"].split(",")
    rules.choose("add", "samba", key)
    assert "samba" not in _slots(rules)[key]["exclude_genres"].split(",")


@pytest.mark.parametrize("action,genre", [("delete", "rock"), ("add", " "), ("add", "a,b")])
def test_bad_choices(rules, action, genre):
    with pytest.raises(ValueError):
        rules.choose(action, genre)


def test_the_counts_are_what_really_happens(tmp_path):
    from app import create_app
    try:
        app = create_app()
    except FileNotFoundError:
        pytest.skip("dataset not available")
    app.config["GENRE_RULES"] = GenreRules(tmp_path / "genre_rules.json")
    client = app.test_client()
    slot = client.get("/planner/api/calendar").json["slots"][0]["discovery"]
    left = client.post("/planner/api/genres/left_out", json={"discovery": slot}).json
    if not left["genres"]:
        pytest.skip("dataset too small")
    first = left["genres"][0]
    state = client.post("/planner/api/genres/choose", json={"action": "add", "genre": first["genre"], "scope": slot["slot_key"]}).json
    now = {**slot, **state["calendar"][slot["slot_key"]]}
    after = client.post("/planner/api/genres/left_out", json={"discovery": now}).json
    assert left["total"] - after["total"] == first["count"]

    rule = {"name": "x", "start": "11:00", "end": "12:00", "weeks": 1, "weekdays": [1]}
    plan = client.post("/planner/api/prepare_plan", json={"discovery": now, "rule": rule, "window_start_iso": "2026-12-28"}).json["plan"]
    track = next(iter(next(iter(plan["slots"].values()))["playlistsByDay"].values()))[0]["track_id"]
    cost = client.post("/planner/api/genres/of_track", json={"discovery": now, "track_id": track}).json
    assert cost["genres"] and all(1 <= g["count"] <= cost["total"] for g in cost["genres"])
    genre = cost["genres"][0]["genre"]
    state = client.post("/planner/api/genres/choose", json={"action": "exclude", "genre": genre, "scope": slot["slot_key"]}).json
    then = client.post("/planner/api/genres/of_track", json={"discovery": {**slot, **state["calendar"][slot["slot_key"]]}, "track_id": track}).json
    assert then["total"] == cost["total"] - cost["genres"][0]["count"]
    assert client.post("/planner/api/genres/choose", json={"action": "add", "genre": "rock", "scope": "boh"}).status_code == 400


def test_choices_written_by_somebody_else_are_not_lost(tmp_path):
    open_app, other = GenreRules(tmp_path / "genre_rules.json"), GenreRules(tmp_path / "genre_rules.json")
    other.choose("add", "soft rock")
    open_app.choose("exclude", "punk")
    assert {c["genre"] for c in open_app.choices()} == {"soft rock", "punk"}
    assert open_app.choices() == other.choices()
