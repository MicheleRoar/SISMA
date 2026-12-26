# app/services/presets.py
# Presets derived from Rules.xlsx — RANGE version (min/max)
# + Planner fields (include/exclude bucket + allow_explicit + fallback)
#
# NOTE (Feb 2026):
# - Some features (instrumentality, acousticness, speechiness, liveness) can be "sparse" and
# drastically reduce the pool if used as HARD filters.
# - To always fill ~50 songs, we temporarily disable them by setting them to None.
# - The following remain HARD: tempo, energy, danceability, valence (+ any buckets).
#
# NOTE (Dec 2026): each preset has the ranges of the matching weekday slot in calendar.py
# (from Rules.xlsx, widened to include more tracks). Change them together. Loudness has no
# range: it mostly repeats energy (correlation 0.76) and cut half of the tracks by itself.

PRESETS = {
    "Warm-up Daytime": dict(
        # --- ranges (HARD) ---
        tempo_min=68, tempo_max=92,
        energy_min=0.35, energy_max=0.75,
        danceability_min=0.25, danceability_max=0.70,
        valence_min=0.45, valence_max=0.95,
        loudness_min=None, loudness_max=None,

        # --- temporarily disabled (avoid sparse hard filters) ---
        acousticness_min=None, acousticness_max=None,
        instrumentalness_min=None, instrumentalness_max=None,
        speechiness_min=None, speechiness_max=None,
        liveness_min=None, liveness_max=None,

        # --- planner controls ---
        flow="rise",  # BPM during the slot: rise, fall or arc
        allow_explicit=False,
        fallback=True,

        # --- buckets (empty = global universe) ---
        include_artists=[],
        include_genres=[],
        exclude_artists=[],
        exclude_genres=[],

        artist_weights=None,
        genre_weights=None,
    ),

    "Lunch Orders (Variety)": dict(
        tempo_min=98, tempo_max=112,
        energy_min=0.65, energy_max=0.95,
        danceability_min=0.60, danceability_max=0.80,
        valence_min=0.65, valence_max=0.95,
        loudness_min=None, loudness_max=None,

        acousticness_min=None, acousticness_max=None,
        instrumentalness_min=None, instrumentalness_max=None,
        speechiness_min=None, speechiness_max=None,
        liveness_min=None, liveness_max=None,

        flow="fall",  # BPM during the slot: rise, fall or arc
        allow_explicit=False,
        fallback=True,

        include_artists=[],
        include_genres=[],
        exclude_artists=[],
        exclude_genres=[],

        artist_weights=None,
        genre_weights=None,
    ),

    "Lunch Consumption (Slow Down)": dict(
        tempo_min=85, tempo_max=100,
        energy_min=0.25, energy_max=0.65,
        danceability_min=0.20, danceability_max=0.65,
        valence_min=0.40, valence_max=0.85,
        loudness_min=None, loudness_max=None,

        acousticness_min=None, acousticness_max=None,
        instrumentalness_min=None, instrumentalness_max=None,
        speechiness_min=None, speechiness_max=None,
        liveness_min=None, liveness_max=None,

        flow="fall",  # BPM during the slot: rise, fall or arc
        allow_explicit=False,
        fallback=True,

        include_artists=[],
        include_genres=[],
        exclude_artists=[],
        exclude_genres=[],

        artist_weights=None,
        genre_weights=None,
    ),

    "Afternoon Walk-in (Upsell)": dict(
        tempo_min=75, tempo_max=95,
        energy_min=0.40, energy_max=0.70,
        danceability_min=0.25, danceability_max=0.70,
        valence_min=0.40, valence_max=0.95,
        loudness_min=None, loudness_max=None,

        acousticness_min=None, acousticness_max=None,
        instrumentalness_min=None, instrumentalness_max=None,
        speechiness_min=None, speechiness_max=None,
        liveness_min=None, liveness_max=None,

        flow="rise",  # BPM during the slot: rise, fall or arc
        allow_explicit=False,
        fallback=True,

        include_artists=[],
        include_genres=[],
        exclude_artists=[],
        exclude_genres=[],

        artist_weights=None,
        genre_weights=None,
    ),

    "Aperitivo (High Spend Push)": dict(
        tempo_min=95, tempo_max=110,
        energy_min=0.65, energy_max=0.90,
        danceability_min=0.50, danceability_max=0.75,
        valence_min=0.65, valence_max=1.00,
        loudness_min=None, loudness_max=None,

        acousticness_min=None, acousticness_max=None,
        instrumentalness_min=None, instrumentalness_max=None,
        speechiness_min=None, speechiness_max=None,
        liveness_min=None, liveness_max=None,

        flow="rise",  # BPM during the slot: rise, fall or arc
        allow_explicit=False,
        fallback=True,

        include_artists=[],
        include_genres=[],
        exclude_artists=[],
        exclude_genres=[],

        artist_weights=None,
        genre_weights=None,
    ),

    "Dinner Orders (Efficiency)": dict(
        tempo_min=95, tempo_max=115,
        energy_min=0.60, energy_max=0.85,
        danceability_min=0.40, danceability_max=0.70,
        valence_min=0.70, valence_max=0.95,
        loudness_min=None, loudness_max=None,

        acousticness_min=None, acousticness_max=None,
        instrumentalness_min=None, instrumentalness_max=None,
        speechiness_min=None, speechiness_max=None,
        liveness_min=None, liveness_max=None,

        flow="fall",  # BPM during the slot: rise, fall or arc
        allow_explicit=False,
        fallback=True,

        include_artists=[],
        include_genres=[],
        exclude_artists=[],
        exclude_genres=[],

        artist_weights=None,
        genre_weights=None,
    ),

    "Dinner Consumption (Stability)": dict(
        tempo_min=90, tempo_max=105,
        energy_min=0.45, energy_max=0.70,
        danceability_min=0.30, danceability_max=0.60,
        valence_min=0.45, valence_max=0.95,
        loudness_min=None, loudness_max=None,

        acousticness_min=None, acousticness_max=None,
        instrumentalness_min=None, instrumentalness_max=None,
        speechiness_min=None, speechiness_max=None,
        liveness_min=None, liveness_max=None,

        flow="fall",  # BPM during the slot: rise, fall or arc
        allow_explicit=False,
        fallback=True,

        include_artists=[],
        include_genres=[],
        exclude_artists=[],
        exclude_genres=[],

        artist_weights=None,
        genre_weights=None,
    ),

    "Closing / Soft Exit": dict(
        tempo_min=60, tempo_max=80,
        energy_min=0.05, energy_max=0.45,
        danceability_min=0.25, danceability_max=0.55,
        valence_min=0.20, valence_max=0.65,
        loudness_min=None, loudness_max=None,

        acousticness_min=None, acousticness_max=None,
        instrumentalness_min=None, instrumentalness_max=None,
        speechiness_min=None, speechiness_max=None,
        liveness_min=None, liveness_max=None,

        flow="fall",  # BPM during the slot: rise, fall or arc
        allow_explicit=False,
        fallback=True,

        include_artists=[],
        include_genres=[],
        exclude_artists=[],
        exclude_genres=[],

        artist_weights=None,
        genre_weights=None,
    ),
}
