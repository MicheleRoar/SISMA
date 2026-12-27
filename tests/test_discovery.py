"""The artists chosen in Discovery stay when genres are chosen too."""
import pytest


@pytest.fixture(scope="module")
def app():
    from app import create_app
    try:
        return create_app()
    except FileNotFoundError:
        pytest.skip("dataset not available")


@pytest.mark.parametrize("tier", ["", "mainstream"])
def test_a_genre_does_not_push_out_the_artist(app, tier):
    df = app.config["DATASTORE"].df_clean
    names = df["artists"].astype(str)
    if names.str.contains("Coldplay", regex=False).sum() < 15 or len(df) < 5000:
        pytest.skip("dataset too small")

    def playlist(**query):
        args = {"format": "json", "allow_explicit": 1, "artists": "Coldplay", "popularity_tier": tier, **query}
        return app.test_client().get("/generate", query_string=args).json

    def tracks(rows):
        return sum("Coldplay" in r["artists"] for r in rows)

    both = playlist(genres="rock")
    assert len(both) == len({r["track_id"] for r in both}) == 50
    assert tracks(both) >= min(10, tracks(playlist()))


def _outside(rows, ranges):
    return [r for r in rows if any(not lo - 1e-6 <= r[f] <= hi + 1e-6 for f, (lo, hi) in ranges.items())]


@pytest.mark.parametrize("genres", ["", "rock"])
def test_chosen_artists_never_break_the_limits(app, genres):
    ranges = {"tempo": (90, 105), "energy": (0.45, 0.7), "danceability": (0.3, 0.6), "valence": (0.45, 0.95)}
    args = {"allow_explicit": 1, "artists": "Coldplay", "genres": genres}
    for f, (lo, hi) in ranges.items():
        args[f"{f}_min"], args[f"{f}_max"] = lo, hi
    client = app.test_client()
    rows = client.get("/generate", query_string={**args, "format": "json"}).json
    theirs = [r for r in rows if "Coldplay" in r["artists"]]
    assert rows and not _outside(theirs, ranges)

    args.update(energy_min=0.99, energy_max=1, valence_min=0, valence_max=0.01)
    assert "Nessun brano di Coldplay" in client.get("/generate", query_string=args).get_data(as_text=True)
    page = client.get("/generate", query_string={"artists": "<b>Nessuno</b>"}).get_data(as_text=True)
    assert "&lt;b&gt;Nessuno&lt;/b&gt; non è nel catalogo" in page and page.count("data-cover=") == 50


def test_every_generation_is_different_but_repeatable(app):
    if len(app.config["DATASTORE"].df_clean) < 5000:
        pytest.skip("dataset too small")

    def ids(seed):
        rows = app.test_client().get("/generate", query_string={"format": "json", "genres": "rock", "seed": seed}).json
        return [r["track_id"] for r in rows]

    assert ids(1) == ids(1)
    assert len(set(ids(1)) & set(ids(2))) < 35
    assert ids("x") == ids("")  # a wrong address is not an error
