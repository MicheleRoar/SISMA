# scripts/compare_reccobeats.py
"""
How close are ReccoBeats' audio features to Spotify's?

    python scripts/compare_reccobeats.py [number of tracks, default 400] [released from, e.g. 2025-05]

Takes tracks from the local catalog (Spotify values), asks ReccoBeats for the
same ids and prints the differences. Read-only.
"""
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import duckdb
import pandas as pd

from app.services.reccobeats import PROVIDED, ReccoBeatsError, audio_features

CATALOG = PROJECT_ROOT / "data" / "processed" / "tracks_sisma.parquet"
CONTINUOUS = [c for c in PROVIDED if c not in ("key", "mode")]


def compare(spotify: pd.DataFrame, recco: pd.DataFrame) -> None:
    ids = spotify.index.intersection(recco.index)
    a, b = spotify.loc[ids], recco.loc[ids].astype(float)
    print(f"Trovate su ReccoBeats: {len(ids)} di {len(spotify)} ({len(ids) / len(spotify):.0%})\n")
    if len(ids) < 2:
        return

    print(f"{'feature':<18}{'correlazione':>13}{'diff. mediana':>15}{'scarto medio':>14}")
    for c in CONTINUOUS:
        d = b[c] - a[c]
        print(f"{c:<18}{a[c].corr(b[c]):>13.2f}{d.abs().median():>15.3f}{d.mean():>14.3f}")

    ratio = b["tempo"] / a["tempo"]
    same = (ratio - 1).abs() <= 0.03
    octave = ((ratio - 2).abs() <= 0.06) | ((ratio - 0.5).abs() <= 0.015)
    print(f"\nBPM uguali (±3%): {same.mean():.0%} | doppi o dimezzati: {octave.mean():.0%} "
          f"| diversi: {(~same & ~octave).mean():.0%}")


def main() -> None:
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 400
    since = sys.argv[2] if len(sys.argv) > 2 else ""
    path = str(CATALOG).replace("'", "''")
    spotify = duckdb.connect().execute(
        f"SELECT id, {', '.join(PROVIDED)} FROM read_parquet('{path}') "
        "WHERE popularity >= 40 AND tempo > 0 AND release_date >= ? ORDER BY hash(id) LIMIT ?", [since, n]).df().set_index("id")
    if spotify.empty:
        sys.exit("Nessun brano nel catalogo da quella data.")
    recco = pd.DataFrame.from_dict(audio_features(spotify.index), orient="index", columns=PROVIDED)
    compare(spotify, recco)


if __name__ == "__main__":
    try:
        main()
    except ReccoBeatsError as e:
        sys.exit(str(e))
