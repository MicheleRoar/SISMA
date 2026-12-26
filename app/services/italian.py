# app/services/italian.py
"""Italian music in a time slot: which genres count, and which tracks fit best."""
from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np

# Italian repertoire for a venue. Rap, metal, opera and techno are left out on purpose,
# and so is "italian disco": on Spotify it is mostly foreign (Blue System, Sandra...).
ITALIAN_GENRES = [
    "italian adult pop", "classic italian pop", "italian pop", "canzone d'autore", "canzone genovese",
    "canzone napoletana", "beat italiano", "folk rock italiano", "italian pop rock", "italian indie pop",
    "vintage italian pop", "classic italian folk pop", "italian singer-songwriter", "pop virale italiano",
    "indie rock italiano", "milan indie", "italian alternative", "r&b italiano",
    "neapolitan funk", "swing italiano", "italian lounge", "italian jazz",
]

# There are few Italian tracks inside narrow limits. To reach the share, those just
# outside are used too, the closest first. BPM never move.
MAX_EXCESS = {"energy": 0.10, "danceability": 0.10, "valence": 0.15}

# "'60-'90" in Rules.xlsx, where the rest is "2000-2025"
CLASSIC_YEARS = (1960, 1999)

Ranges = Dict[str, Tuple[Optional[float], Optional[float]]]


def parse_share(value) -> float:
    """0.7, "0.7", 70 or "70" -> 0.7; anything else -> 0 (no share requested)."""
    try:
        share = float(value)
    except (TypeError, ValueError):
        return 0.0
    share = share / 100 if share > 1 else share
    return share if 0 < share <= 1 else 0.0


def closest_first(df, rows: np.ndarray, ranges: Ranges) -> Tuple[np.ndarray, np.ndarray]:
    """Rows that respect the ranges, or nearly, with how far out of them they are."""
    rows = np.asarray(rows, dtype=np.int64)
    excess = np.zeros(len(rows))
    keep = np.ones(len(rows), dtype=bool)
    for feature, (low, high) in ranges.items():
        values = df[feature].to_numpy(dtype=float)[rows]
        out = np.maximum(0, np.maximum((low - values) if low is not None else 0, (values - high) if high is not None else 0))
        keep &= out <= MAX_EXCESS.get(feature, 0) + 1e-9
        excess += out
    return rows[keep], excess[keep]
