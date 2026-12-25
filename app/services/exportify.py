# app/services/exportify.py
"""Reads the playlist CSV exported by https://exportify.net, which includes
Spotify's own audio features, also for songs newer than the local catalog."""
from __future__ import annotations

import io
import re
from typing import List

import pandas as pd

from .extensions import FEATURE_COLS, SOURCE_COLUMN, TRACK_COLUMNS

_FEATURES = {c: c.replace("_", " ").title() for c in FEATURE_COLS}
_REQUIRED = ["Track URI", "Track Name", "Artist Name(s)", "Release Date", "Popularity", *_FEATURES.values()]
_URI = re.compile(r"^spotify:track:([A-Za-z0-9]{22})$")


class ExportifyError(ValueError):
    pass


def _split(value: str, sep: str) -> List[str]:
    return [v.strip() for v in value.split(sep) if v.strip()]


def read_csv(data: bytes) -> pd.DataFrame:
    """TRACK_COLUMNS (id_artists left empty: the file only has names) plus csv_genres."""
    try:
        raw = pd.read_csv(io.BytesIO(data), dtype=str, keep_default_na=False, encoding="utf-8-sig")
    except (ValueError, UnicodeDecodeError) as e:
        raise ExportifyError("Il file non è un CSV leggibile.") from e
    missing = [c for c in _REQUIRED if c not in raw.columns]
    if missing:
        raise ExportifyError(
            "Il CSV non ha le colonne attese (" + ", ".join(missing[:4]) + "…). Esportalo da exportify.net.")

    ids = raw["Track URI"].str.extract(_URI)[0]
    raw, ids = raw[ids.notna()], ids.dropna()  # local files and podcasts have no track id

    def number(column: str) -> pd.Series:
        return pd.to_numeric(raw[column], errors="coerce")

    def optional(column: str) -> pd.Series:
        return raw[column] if column in raw.columns else pd.Series("", index=raw.index)

    out = pd.DataFrame({
        "id": ids,
        "name": raw["Track Name"],
        "popularity": number("Popularity").fillna(0).astype(int),
        "duration_ms": pd.to_numeric(optional("Duration (ms)"), errors="coerce").fillna(0).astype(int),
        "explicit": (optional("Explicit").str.lower() == "true").astype(int),
        "artists": raw["Artist Name(s)"].map(lambda v: _split(v, ";")),
        "id_artists": [[] for _ in range(len(raw))],
        "release_date": raw["Release Date"],
        **{c: number(label) for c, label in _FEATURES.items()},
    })
    out["tempo"] = out["tempo"].where(out["tempo"] > 0)
    out[SOURCE_COLUMN] = "exportify"
    out["csv_genres"] = optional("Genres").map(lambda v: [g.lower() for g in _split(v, ",")])
    return out[TRACK_COLUMNS + [SOURCE_COLUMN, "csv_genres"]].drop_duplicates("id").reset_index(drop=True)
