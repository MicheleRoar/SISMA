"""Playing order, length of the slots and repetitions across slots of the same day."""
import numpy as np
import pytest

from app.services.flow import flow_order, normalize_flow
from app.services.planner_service import PlannerService
from app.services.presets import PRESETS


@pytest.fixture(scope="module")
def planner():
    from app import create_app
    try:
        return PlannerService(create_app().config["RECOMMENDER"])
    except FileNotFoundError:
        pytest.skip("dataset not available")


def _plan(planner, preset, start, end, weeks=1, weekdays=(1, 2), **more):
    plan = planner.prepare_plan(
        discovery_payload={"preset": preset, **more.pop("discovery", {})}, window_start_iso="2026-12-28",
        rule={"name": "x", "start": start, "end": end, "weeks": weeks, "weekdays": list(weekdays)}, **more)
    return next(iter(plan["slots"].values()))


def test_flow_order():
    bpm, artists = [100, 80, None, 120, 90, 110], list("abcdef")
    assert [bpm[i] for i in flow_order(bpm, artists, "rise")] == [80, 90, 100, 110, 120, None]
    assert [bpm[i] for i in flow_order(bpm, artists, "fall")] == [120, 110, 100, 90, 80, None]
    arc = flow_order(range(30), map(str, range(30)), "arc")
    peak = arc.index(max(arc))
    assert 18 <= peak <= 21 and arc[:peak] == sorted(arc[:peak]) and arc[peak:] == sorted(arc[peak:], reverse=True)


def test_same_artist_not_twice_in_a_row():
    order = flow_order([80, 81, 82, 83], ["a", "a", "b", "c"], "rise")
    names = [["a", "a", "b", "c"][i] for i in order]
    assert all(x != y for x, y in zip(names, names[1:]))


def test_requested_flow_wins_over_the_preset():
    assert normalize_flow("arc", {"flow": "fall"}) == "arc"
    assert normalize_flow("", {"flow": "fall"}) == "fall"
    assert normalize_flow("nonsense") == "rise"
    assert all(p["flow"] in ("rise", "fall", "arc") for p in PRESETS.values())


def _trend(tracks):
    bpm = [t["bpm"] for t in tracks]
    return np.corrcoef(range(len(bpm)), bpm)[0, 1]


def test_planner_follows_the_flow(planner):
    down = _plan(planner, "Dinner Orders (Efficiency)", "19:00", "20:00")
    up = _plan(planner, "Aperitivo (High Spend Push)", "17:30", "19:00")
    assert all(_trend(t) < -0.85 for t in down["playlistsByDay"].values())
    assert all(_trend(t) > 0.85 for t in up["playlistsByDay"].values())


@pytest.mark.parametrize("start,end,minutes", [("11:00", "11:30", 30), ("11:00", "14:30", 210), ("23:00", "00:00", 60)])
def test_the_music_covers_the_slot(planner, start, end, minutes):
    slot = _plan(planner, "Dinner Orders (Efficiency)", start, end)
    for tracks in slot["playlistsByDay"].values():
        length = planner._minutes.loc[[t["track_id"] for t in tracks]]
        assert length.sum() >= minutes > length.sum() - length.max()


def test_four_weeks_are_generated(planner):
    slot = _plan(planner, "Lunch Orders (Variety)", "12:30", "13:00", weeks=4)
    assert len(slot["playlistsByDay"]) == 8 and all(slot["playlistsByDay"].values())


def test_no_track_twice_in_a_day_across_slots(planner):
    lunch = _plan(planner, "Lunch Orders (Variety)", "12:30", "13:30")
    busy = {d: {t["track_id"] for t in tracks} for d, tracks in lunch["playlistsByDay"].items()}
    dinner = _plan(planner, "Dinner Orders (Efficiency)", "19:00", "20:00", exclude_by_day=busy)
    assert dinner["playlistsByDay"].keys() == busy.keys()
    for day, tracks in dinner["playlistsByDay"].items():
        assert tracks and not busy[day] & {t["track_id"] for t in tracks}


def test_calendar_is_complete_and_uses_known_genres(planner):
    from app.services.calendar import rules_calendar
    calendar = rules_calendar()
    assert len(calendar) == 27
    known = set(planner.rec.store._genre_to_indices)
    for slot in calendar:
        d = slot["discovery"]
        assert slot["rule"]["start"] < slot["rule"]["end"] and slot["rule"]["weekdays"]
        assert len(set(d["genres"].split(",")) & known) >= 5
        assert not set(d["genres"].split(",")) & set(d["exclude_genres"].split(","))


def test_chosen_genres_come_before_other_genres(planner):
    slot = _plan(planner, "", "19:00", "20:00", discovery={
        "genres": "soul,motown,disco", "tempo_min": 90, "tempo_max": 120, "energy_min": 0.75, "energy_max": 0.8})
    genres = planner.rec.df.set_index("track_id")["genres_list"]
    ids = [t["track_id"] for tracks in slot["playlistsByDay"].values() for t in tracks]
    assert ids and all({"soul", "motown", "disco"} & set(genres[i]) for i in ids)


def test_popularity_counts_every_chosen_genre(planner):
    names = ["italian pop", "soul", "motown", "disco", "funk", "swing", "lounge", "soft rock", "mellow gold", "dance pop",
             "vocal jazz", "easy listening"]
    pool = planner.rec.build_pool(user_input={}, universe_idx=planner.rec.build_universe_indices(include_genres=names),
                                  popularity_tier="balanced", popularity_genres=names, manual_genres=names)
    found = {g for genres in pool["genres_list"] for g in genres}
    assert {"vocal jazz", "easy listening"} <= found


def test_italian_share():
    from app.services.italian import parse_share
    assert [parse_share(v) for v in (0.7, "70", 100, "", None, "x", 0, -1)] == [0.7, 0.7, 1.0, 0, 0, 0, 0, 0]


def test_planner_reaches_the_italian_share(planner):
    slot = _plan(planner, "", "19:00", "20:00", discovery={
        "italian_share": 0.5, "tempo_min": 80, "tempo_max": 130, "energy_min": 0.4, "energy_max": 0.9})
    italian = set(planner.rec.df["track_id"].iloc[planner._italian_rows])
    features = planner.rec.df.set_index("track_id")
    seen = set()
    for tracks in slot["playlistsByDay"].values():
        ids = [t["track_id"] for t in tracks]
        share = np.mean([i in italian for i in ids])
        assert abs(share - 0.5) <= 1 / len(ids) and not seen & set(ids)
        assert [t["italian"] for t in tracks] == [i in italian for i in ids]
        assert features.loc[ids, "tempo"].between(80, 130).all()
        assert planner._minutes.loc[ids].sum() >= 60
        seen |= set(ids)


def test_most_italian_tracks_can_be_classics(planner):
    slot = _plan(planner, "", "19:00", "20:00", weekdays=(1,), discovery={
        "italian_share": 0.6, "italian_classic_share": 0.7, "tempo_min": 80, "tempo_max": 130, "energy_min": 0.4})
    year = planner.rec.df.set_index("track_id")["year"]
    for tracks in slot["playlistsByDay"].values():
        italian = [t["track_id"] for t in tracks if t["italian"]]
        old = year.loc[italian].between(1960, 1999).sum()
        assert abs(old - 0.7 * len(italian)) <= 1


def test_foreign_disco_is_not_italian(planner):
    rows = planner.rec.df.iloc[planner._italian_rows]
    assert not rows["artists"].astype(str).str.contains("Blue System|Bad Boys Blue|Samantha Fox").any()


def test_backup_can_be_restored(tmp_path):
    import zipfile
    from scripts.backup_data import backup
    (tmp_path / "data/archive/extensions/a").mkdir(parents=True)
    (tmp_path / "data/archive/tracks.csv").write_text("id\n1\n")
    (tmp_path / "data/archive/extensions/a/meta.json").write_text("{}")
    (tmp_path / "data/raw").mkdir()
    (tmp_path / "data/raw/huge").write_text("x")
    names = zipfile.ZipFile(backup(tmp_path / "out", root=tmp_path)).namelist()
    assert sorted(names) == ["data/archive/extensions/a/meta.json", "data/archive/tracks.csv"]


def test_presets_match_the_calendar():
    from app.services.calendar import rules_calendar
    slots = {(s["rule"]["weekdays"][0], s["rule"]["name"]): s["discovery"] for s in rules_calendar()}
    from app.services.slot_profiles import PRESET_SLOTS as pairs
    assert set(pairs) == set(PRESETS)
    for preset, name in pairs.items():
        for key in ["flow"] + [f"{f}_{m}" for f in ("tempo", "energy", "danceability", "valence") for m in ("min", "max")]:
            assert PRESETS[preset][key] == slots[1, name][key], (preset, key)


def test_italian_tracks_follow_the_flow_too(planner):
    slot = _plan(planner, "Warm-up Daytime (Kitchen Prep)" if "Warm-up Daytime (Kitchen Prep)" in PRESETS else next(iter(PRESETS)),
                 "11:00", "12:30", discovery={"italian_share": 0.5, "flow": "rise"})
    for tracks in slot["playlistsByDay"].values():
        assert any(t["italian"] for t in tracks) and all(t["bpm"] for t in tracks)
        first = [i for i, t in enumerate(tracks) if t["italian"]]
        assert first[0] < len(tracks) - len(first)  # not all queued at the end
        bpm = [t["bpm"] for t in tracks]
        assert sum(bpm[: len(bpm) // 2]) / (len(bpm) // 2) < sum(bpm[len(bpm) // 2:]) / (len(bpm) - len(bpm) // 2)


def test_tracks_carry_their_length(planner):
    slot = _plan(planner, next(iter(PRESETS)), "11:00", "12:00")
    for tracks in slot["playlistsByDay"].values():
        assert tracks and all(20 < t["seconds"] < 3600 for t in tracks)
        assert sum(t["seconds"] for t in tracks) >= 3500


def test_another_variation_plays_other_tracks_inside_the_same_limits(planner):
    name = next(iter(PRESETS))
    limits = {k: v for k, v in PRESETS[name].items() if v is not None}
    rule = {"name": name, "start": "11:00", "end": "12:00", "weeks": 1, "weekdays": [1]}

    def tracks(share=None, **kw):
        plan = planner.prepare_plan(discovery_payload={"preset": name, **limits, "italian_share": share}, rule=rule, window_start_iso="2026-12-28", **kw)
        return [t for day in next(iter(plan["slots"].values()))["playlistsByDay"].values() for t in day]

    one, two = tracks(variation=1), tracks(variation=2)
    ids = {t["track_id"] for t in one}
    assert ids == {t["track_id"] for t in tracks(variation=1)}
    assert len(ids & {t["track_id"] for t in two}) < 0.7 * len(two)
    assert not ids & {t["track_id"] for t in tracks(variation=1, recent=ids)}  # the old plan comes last
    for t in one + two:
        assert float(limits["energy_min"]) - 1e-6 <= t["energy"] <= float(limits["energy_max"]) + 1e-6
    italian = [{t["track_id"] for t in tracks(share=0.5, variation=v) if t["italian"]} for v in (1, 2)]
    assert italian[0] and italian[0] != italian[1]


def test_new_tracks_come_before_those_of_the_replaced_plan(planner):
    """Also when the asked popularity is over: another popularity beats a repetition."""
    from app.services.calendar import rules_calendar
    slot = next(s for s in rules_calendar() if s["rule"]["weekdays"] == [6])
    rec, req = planner.rec, planner._parse_discovery_payload(slot["discovery"])
    rows = rec.build_universe_indices(include_genres=req.include_genres, exclude_genres=req.exclude_genres)
    rows = rec._filter_by_ranges(rec._filter_explicit_indices(rows, allow_explicit=req.allow_explicit), rec._normalize_ranges(req.ranges))
    if (rec.df["popularity"].iloc[rows] >= 35).sum() < 300:
        pytest.skip("dataset too small")
    recent = set()
    for start in ("2026-12-28", "2027-01-04"):
        plan = planner.prepare_plan(discovery_payload={**slot["discovery"], "italian_share": None}, rule={**slot["rule"], "weeks": 1},
                                    window_start_iso=start, recent=recent, variation=5)
        ids = {t["track_id"] for day in next(iter(plan["slots"].values()))["playlistsByDay"].values() for t in day}
        repeated = ids & recent
        recent |= ids
    assert len(repeated) < 0.2 * len(ids)
