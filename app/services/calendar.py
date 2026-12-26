# app/services/calendar.py
"""The weekly calendar of Rules.xlsx, ready for the Planner.

Ranges come from Rules.xlsx, widened only where the catalogue has too few tracks.
Mostly the mood goes lower: Italian music is often less cheerful than the rules ask.
Acousticness is left free: together with the genres it would empty most slots.
Genres come from its notes ("pop/disco/funky", "lounge", "soul", "De André"...):
without them, most tracks with the right BPM and energy are film music from India,
Latin and Turkish pop."""
from __future__ import annotations

from typing import Any, Dict, List, Tuple

from .italian import ITALIAN_GENRES

ITALIAN = ITALIAN_GENRES
CLASSICS = ["adult standards", "easy listening", "soft rock", "mellow gold", "yacht rock", "brill building pop", "bubblegum pop"]
SOUL = ["soul", "classic soul", "motown", "philly soul", "memphis soul", "northern soul", "british soul", "neo soul", "quiet storm", "r&b"]
JAZZ = ["vocal jazz", "swing", "big band", "cool jazz", "smooth jazz", "soul jazz", "bossa nova", "lounge", "jazz"]
DANCE = ["disco", "post-disco", "italian disco", "nu disco", "funk", "jazz funk", "dance pop", "europop", "new wave pop"]
POP = ["pop", "pop rock", "dance pop", "europop", "new wave pop", "singer-songwriter"]
LOUNGE = ["lounge", "easy listening", "bossa nova", "nu jazz", "smooth jazz", "downtempo", "chillhop", "jazz funk", "funk", "soul jazz"]

COMFORT = ITALIAN + CLASSICS + SOUL + JAZZ
ELEGANT = ITALIAN + CLASSICS + SOUL + JAZZ + ["disco", "funk", "jazz funk"]
LIVELY = ITALIAN + CLASSICS + SOUL + DANCE + POP
PARTY = ITALIAN + DANCE + SOUL + ["pop"]
BAR = LOUNGE + SOUL + ["italian adult pop", "classic italian pop", "disco"]
CALM = ITALIAN + JAZZ + SOUL + LOUNGE + ["adult standards", "soft rock", "singer-songwriter"]
SUNDAY = ITALIAN + SOUL + JAZZ
TOURIST = ITALIAN + SOUL + DANCE

# Never wanted, even when an artist also has one of the genres above
NO_GENRES = [
    "funk ostentacao", "funk consciente", "funk paulista", "funk de bh", "funk das antigas", "brega funk", "trap funk",
    "axe", "partido alto", "velha guarda", "samba", "brazilian rock", "filmi", "modern bollywood", "classic bollywood", "desi pop", "sufi", "turkish pop", "pagode", "sertanejo",
    "sertanejo universitario", "reggaeton", "trap latino", "latin hip hop", "corrido", "regional mexican", "ranchera",
    "hard rock", "glam metal", "country rock", "rockabilly", "italian hip hop", "italian underground hip hop",
    "trap italiana", "free jazz", "avant-garde jazz", "comic", "children's music", "musica per bambini",
]
NO_ARTISTS = ["giorgio vanni", "cristina d'avena"]  # cartoon themes
NO_WORDS = ["- live", "(live", "live at", "ao vivo", "en vivo", "dal vivo", "en directo", "outtake", "demo version",
            "christmas", "santa claus", "xmas", "natale"]

# Rules.xlsx has no slots on Friday before 17:30: the ones of the other weekdays are used
WORKDAYS = [1, 2, 3, 4, 5]
WEEK, FRIDAY, SATURDAY, SUNDAY_ONLY = [1, 2, 3, 4], [5], [6], [0]

# Share of Italian music. Rules.xlsx gives a number only for the first two slots, says
# "ITA forte" on Sunday until 16:00 and "Mix ITA/INT" elsewhere.
STRONG_ITALIAN, MIXED = 0.60, 0.30
ITALIAN_CLASSICS = {("Warm-up", "11:00"): 0.70}  # of the Italian tracks, those from 1960 to 1999
ITALIAN_SHARE = {
    ("Warm-up", "11:00"): 0.70, ("Pranzo · ordini", "12:30"): 0.50,
    ("Aperitivo", "11:00"): STRONG_ITALIAN, ("Pranzo lungo", "13:00"): STRONG_ITALIAN,
}
Range = Tuple[float, float]

# days, start, end, name, BPM, energy, danceability, mood, flow, genres
_ROWS: List[Tuple[List[int], str, str, str, Range, Range, Range, Range, str, List[str]]] = [
    (WORKDAYS, "11:00", "12:30", "Warm-up", (68, 92), (.35, .75), (.25, .70), (.45, .95), "rise", COMFORT),
    (WORKDAYS, "12:30", "13:30", "Pranzo · ordini", (98, 112), (.65, .95), (.60, .80), (.65, .95), "fall", LIVELY),
    (WORKDAYS, "13:30", "15:00", "Pranzo · consumo", (85, 100), (.25, .65), (.20, .65), (.40, .85), "fall", COMFORT),
    (WORKDAYS, "15:00", "17:30", "Walk-in", (75, 95), (.40, .70), (.25, .70), (.40, .95), "rise", ELEGANT),
    (WEEK, "17:30", "19:00", "Aperitivo", (95, 110), (.65, .90), (.50, .75), (.65, 1.0), "rise", LIVELY),
    (WEEK, "19:00", "20:00", "Cena 1 · ordini", (95, 115), (.60, .85), (.40, .70), (.70, .95), "fall", ELEGANT),
    (WEEK, "20:00", "21:00", "Cena 1 · consumo", (90, 105), (.45, .70), (.30, .60), (.45, .95), "fall", COMFORT),
    (WEEK, "21:00", "22:00", "Cena 2", (85, 100), (.35, .60), (.30, .65), (.45, .95), "fall", COMFORT),
    (WEEK, "22:00", "23:00", "Bar dopo cena", (80, 95), (.30, .55), (.50, .80), (.45, .85), "fall", BAR),
    (WEEK, "23:00", "24:00", "Chiusura", (60, 80), (.05, .45), (.25, .55), (.20, .65), "fall", CALM),
    (FRIDAY, "17:30", "19:00", "Aperitivo forte", (95, 110), (.75, .98), (.70, .90), (.80, 1.0), "rise", PARTY),
    (FRIDAY, "19:00", "20:00", "Cena · ordini", (95, 115), (.60, .85), (.40, .70), (.70, .95), "fall", ELEGANT),
    (FRIDAY, "20:00", "21:00", "Cena vivace", (75, 95), (.55, .80), (.50, .75), (.75, .98), "rise", PARTY),
    (FRIDAY, "21:00", "22:00", "Cena comfort", (85, 100), (.45, .70), (.40, .70), (.70, .95), "fall", LIVELY),
    (FRIDAY, "22:00", "23:00", "Bar energico", (80, 95), (.50, .75), (.65, .85), (.70, .95), "rise", PARTY),
    (FRIDAY, "23:00", "24:00", "Chiusura cool", (60, 80), (.25, .50), (.30, .55), (.40, .70), "fall", CALM),
    (SATURDAY, "11:00", "14:30", "Pranzo famiglie", (75, 95), (.35, .65), (.30, .65), (.55, .90), "arc", COMFORT),
    (SATURDAY, "14:30", "17:30", "Pomeriggio", (85, 110), (.45, .70), (.30, .65), (.65, .90), "rise", COMFORT),
    (SATURDAY, "17:30", "19:00", "Pre-aperitivo", (85, 105), (.55, .75), (.40, .65), (.70, .90), "rise", ELEGANT),
    (SATURDAY, "19:00", "21:30", "Cena 1", (90, 110), (.55, .80), (.45, .70), (.70, .95), "arc", ELEGANT),
    (SATURDAY, "21:30", "23:00", "Cena 2", (90, 110), (.35, .65), (.30, .65), (.55, .85), "fall", COMFORT),
    (SATURDAY, "23:00", "24:00", "Chiusura", (60, 80), (.20, .45), (.25, .50), (.30, .70), "fall", CALM),
    (SUNDAY_ONLY, "11:00", "13:00", "Aperitivo", (80, 100), (.40, .65), (.40, .60), (.45, .85), "rise", SUNDAY),
    (SUNDAY_ONLY, "13:00", "16:00", "Pranzo lungo", (75, 95), (.30, .55), (.25, .65), (.40, .85), "fall", SUNDAY),
    (SUNDAY_ONLY, "16:00", "19:00", "Aperitivo turistico", (80, 100), (.65, .85), (.60, .85), (.70, .95), "rise", TOURIST),
    (SUNDAY_ONLY, "19:00", "22:00", "Cena", (85, 100), (.35, .60), (.30, .65), (.45, .95), "fall", COMFORT),
    (SUNDAY_ONLY, "22:00", "24:00", "Chiusura", (60, 80), (.05, .45), (.25, .55), (.20, .65), "fall", CALM),
]

_COLORS = {"Warm-up": "#f2c14e", "Pranzo": "#7bc86c", "Walk-in": "#5aa7e0", "Pomeriggio": "#5aa7e0", "Aperitivo": "#e58a4f",
           "Pre-aperitivo": "#e58a4f", "Cena": "#c678dd", "Bar": "#e06c9f", "Chiusura": "#7d8fa3"}


def rules_calendar() -> List[Dict[str, Any]]:
    """One entry per time slot: the rule for the Planner and the Discovery filters."""
    out = []
    for days, start, end, name, bpm, energy, dance, mood, flow, genres in _ROWS:
        discovery: Dict[str, Any] = {"flow": flow, "allow_explicit": "0", "popularity_tier": "balanced",
                                     "genres": ",".join(dict.fromkeys(genres)),
                                     "exclude_genres": ",".join(NO_GENRES), "exclude_artists": ",".join(NO_ARTISTS), "exclude_keywords": ",".join(NO_WORDS)}
        for feature, limits in (("tempo", bpm), ("energy", energy), ("danceability", dance), ("valence", mood)):
            discovery[f"{feature}_min"], discovery[f"{feature}_max"] = limits
        discovery["italian_share"] = ITALIAN_SHARE.get((name, start), MIXED)
        if (name, start) in ITALIAN_CLASSICS:
            discovery["italian_classic_share"] = ITALIAN_CLASSICS[name, start]
        color = next(c for word, c in _COLORS.items() if name.startswith(word))
        out.append({"rule": {"name": name, "color": color, "start": start, "end": end, "weekdays": days}, "discovery": discovery})
    return out
