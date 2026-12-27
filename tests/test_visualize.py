"""The counts of the Visualizer page must be those of the generator's own filters."""
import base64

import numpy as np
import pytest

from app.services.planner_service import PlannerService
from app.services.recommender import normalize_artists_field
from app.services.visualize_service import RANGES, VisualizeService


@pytest.fixture(scope="module")
def service():
    from app import create_app
    try:
        app = create_app()
    except FileNotFoundError:
        pytest.skip("dataset not available")
    return VisualizeService(app.config["RECOMMENDER"])


def _mask(service, answer):
    bits = np.frombuffer(base64.b64decode(answer["mask"]), "u1")
    return np.unpackbits(bits, bitorder="little")[:service.n].astype(bool)


def test_columns_match_the_declared_layout(service):
    sizes = {"f4": 4, "i4": 4, "i2": 2, "u1": 1}
    assert len(service.columns()) == service.n * sum(sizes[c["dtype"]] for c in service.meta()["columns"])


def test_steps_only_shrink_and_end_at_the_mask(service):
    answer = service.universe({"genres": "italian pop", "exclude_keywords": "live", "energy_min": "0.5"})
    counts = [s["count"] for s in answer["steps"]]
    assert counts == sorted(counts, reverse=True) and counts[-1] == _mask(service, answer).sum()
    assert answer["ranges"] == {"energy": [0.5, None]}


def test_browser_counts_equal_server_counts(service):
    answer = service.universe({"preset": "Dinner Orders (Efficiency)"})
    keep = _mask(service, answer)
    columns = dict(service._columns)
    for feature, (lo, hi) in answer["ranges"].items():
        assert feature in RANGES
        # The browser compares 32-bit numbers with Math.fround(limit)
        keep = keep & (columns[feature] >= np.float32(lo)) & (columns[feature] <= np.float32(hi))
    ranges = {f: tuple(r) for f, r in answer["ranges"].items()}
    rows = service.rec._filter_by_ranges(np.flatnonzero(_mask(service, answer)), ranges)
    assert keep.sum() == len(rows) > 0


def test_generator_widens_everything_but_the_bpm(service):
    pool = service.pool({"tempo_min": 55, "tempo_max": 75, "energy_min": 0.2, "energy_max": 0.3, "valence_min": 0.9})
    assert pool["widened"] and "tempo" not in pool["widened"]


def _presets():
    from app.services.presets import PRESETS
    return list(PRESETS)


def _inside(service, preset, ids):
    from app.services.presets import PRESETS
    rows = service.df.set_index("track_id").loc[list(ids)]
    keep = np.ones(len(rows), dtype=bool)
    for f in RANGES:
        lo, hi = PRESETS[preset].get(f"{f}_min"), PRESETS[preset].get(f"{f}_max")
        if lo is not None:
            keep &= rows[f].between(lo, hi).to_numpy()
    return int(keep.sum())


@pytest.mark.parametrize("preset", _presets())
def test_planner_uses_the_tracks_inside_the_limits_first(service, preset):
    days = ["2026-12-28", "2026-12-29"]
    plan = PlannerService(service.rec).generate_for_preset_occurrences(preset, day_isos=days, k=20)["playlistsByDay"]
    ids = [t["track_id"] for d in days for t in plan[d]]
    assert len(ids) == len(set(ids)) == 40
    answer = service.universe({"preset": preset})
    rows = service.rec._filter_by_ranges(
        np.flatnonzero(_mask(service, answer)), {f: tuple(r) for f, r in answer["ranges"].items()})
    artists = service.df["artists"].iloc[rows].map(normalize_artists_field).str.lower().value_counts()
    available = int(np.minimum(artists, 2 * len(days)).sum())
    assert _inside(service, preset, ids) == min(40, available)


def test_discovery_does_not_prefer_instrumental_tracks(service):
    """The share of instrumental tracks must not exceed the one of the catalogue."""
    import re
    from app import create_app
    from app.services.presets import PRESETS
    preset = "Dinner Orders (Efficiency)"
    query = {k: v for k, v in PRESETS[preset].items() if k.endswith(("_min", "_max")) and v is not None}
    html = create_app().test_client().get(
        "/generate", query_string={**query, "preset": preset, "instrumentalness": 0.5}).get_data(as_text=True)
    ids = re.findall(r'data-track-id="([^"]+)"', html)
    chosen = service.df.set_index("track_id").loc[ids]
    assert len(ids) == 50
    assert (chosen["instrumentalness"] > 0.5).mean() <= (service.df["instrumentalness"] > 0.5).mean()
