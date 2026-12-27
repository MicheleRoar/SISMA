import pytest

from app.services.tidy import order_artists, tidy_date, tidy_title


@pytest.mark.parametrize("raw, tidy", [
    ("back to friends", "Back to friends"), ("NISSAN ALTIMA", "Nissan Altima"), ("I\u2019M YOURS  NOW", "I'm yours now".title().replace("'M", "'m")),
    ("LOW ROAD (feat. Avery Anna)", "Low Road (feat. Avery Anna)"), ("SOS", "SOS"), ("YMCA", "YMCA"), ("24.000 baci", "24.000 baci"),
    ("(i can't) go", "(I can't) go"), ("È solo colpa tua", "È solo colpa tua"), ("ROCKY III THE FIGHT", "Rocky III The Fight"),
    ("HUMBLE. - Live", "HUMBLE. - Live"), ("ß", "ß"), ("Più Bella Cosa", "Più Bella Cosa"),
])
def test_titles(raw, tidy):
    assert tidy_title(raw) == tidy
    assert tidy_title(tidy) == tidy


def test_dates():
    assert tidy_date("2019") == ("2019-01-01", "year")
    assert tidy_date("2019-05") == ("2019-05-01", "month")
    assert tidy_date("2019-05-10") == ("2019-05-10", "day")
    assert tidy_date("nan") == ("", "")


def test_main_artist_first():
    fans = {"d": 90, "k": 1, "w": 10, "a": 5}
    assert order_artists("One Dance", ["Kyla", "Wizkid", "Drake"], ["k", "w", "d"], fans)[0] == ["Drake", "Wizkid", "Kyla"]
    assert order_artists("Low Road (feat. Drake)", ["Drake", "Adrien"], ["d", "a"], fans)[1] == ["a", "d"]
