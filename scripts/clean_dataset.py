# scripts/clean_dataset.py
"""
Works out which archive tracks are worth using (rules: app/services/cleaning.py).

    python scripts/clean_dataset.py

Reads data/archive and the local catalog, writes data/working/cleaning/decisions.csv.
The app picks it up at the next start. Originals are never modified; to go back
to the full archive start the app with SISMA_CLEAN=0.
"""
import os
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd

from app.services.cleaning import build_decisions

ARCHIVE = PROJECT_ROOT / "data" / "archive"
CATALOG = PROJECT_ROOT / "data" / "processed" / "tracks_sisma.parquet"
OUTPUT = PROJECT_ROOT / "data" / "working" / "cleaning" / "decisions.csv"

LABELS = {
    "keep": "tenuti", "duplicate": "ripetizioni", "spoken": "parlato e audiolibri",
    "kids_noise": "bambini, sonno, rumore", "unknown": "sconosciuti", "no_genre": "senza genere (già esclusi)",
}


def main() -> None:
    if not CATALOG.is_file():
        sys.exit(f"Catalogo locale non trovato: {CATALOG}")
    start = time.time()
    tracks = pd.read_csv(
        ARCHIVE / "tracks.csv",
        usecols=["id", "name", "artists", "id_artists", "popularity", "release_date", "speechiness", "duration_ms"])
    artists = pd.read_csv(ARCHIVE / "artists.csv", usecols=["id", "genres"])
    decisions = build_decisions(tracks, artists, CATALOG)

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    tmp = OUTPUT.with_suffix(".tmp")
    decisions.to_csv(tmp, index=False)
    os.replace(tmp, OUTPUT)

    counts = decisions["status"].value_counts()
    print(f"{len(decisions):,} brani nell'archivio")
    for status, label in LABELS.items():
        print(f"  {label:<28}{counts.get(status, 0):>9,}")
    kept = decisions[decisions["status"] == "keep"]
    fixed = (kept["original_year"] > 0) & (kept["year"] < kept["original_year"])
    print(f"Anno corretto con quello dell'edizione più vecchia: {fixed.sum():,}")
    print(f"Collegati all'edizione oggi attiva su Spotify: {(kept['use_id'] != kept['id']).sum():,}")
    print(f"Scritto {OUTPUT.relative_to(PROJECT_ROOT)} in {time.time() - start:.0f} s")


if __name__ == "__main__":
    main()
