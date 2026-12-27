# app/services/extensions.py
"""
Storage for dataset extensions.

data/archive/tracks.csv and artists.csv are never modified. Every "apply" from
the Extender writes a self-contained batch:

    data/archive/extensions/<batch_id>/tracks.csv
                                       artists.csv
                                       meta.json   {"active": true, ...}

DataStore concatenates the active batches when it loads. Switching a batch off
(meta.active = false) is a complete undo, and no data is deleted.
"""
from __future__ import annotations

import json
import os
import re
import shutil
from datetime import datetime
from pathlib import Path
from typing import Iterable, List, Optional, Tuple

import pandas as pd

FEATURE_COLS = [
    "danceability", "energy", "key", "loudness", "mode", "speechiness",
    "acousticness", "instrumentalness", "liveness", "valence", "tempo", "time_signature",
]
TRACK_COLUMNS = [
    "id", "name", "popularity", "duration_ms", "explicit", "artists", "id_artists",
    "release_date",
] + FEATURE_COLS
# Where a track's audio features come from: "catalog", "exportify" (both Spotify) or "reccobeats".
SOURCE_COLUMN = "features_source"
# True for the tracks of scripts/extend_from_catalog.py, False for those chosen by hand
BULK_COLUMN = "_bulk"
BULK_SOURCE = re.compile(r"Catalogo locale \d{4}-\d{4}")
ARTIST_COLUMNS = ["id", "followers", "genres", "name", "popularity"]

_BATCH_ID = re.compile(r"^\d{8}_\d{6}_\d{6}$")


def _write_meta(batch_dir: Path, meta: dict) -> None:
    tmp = batch_dir / "meta.json.tmp"
    tmp.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, batch_dir / "meta.json")


def list_batches(ext_dir: Path) -> List[dict]:
    """All complete batches, oldest first."""
    ext_dir = Path(ext_dir)
    if not ext_dir.is_dir():
        return []
    out = []
    for d in sorted(ext_dir.iterdir()):
        if _BATCH_ID.match(d.name) and (d / "meta.json").is_file():
            meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
            out.append({**meta, "id": d.name})
    return out


def write_batch(ext_dir: Path, tracks: pd.DataFrame, artists: pd.DataFrame, source: str) -> dict:
    ext_dir = Path(ext_dir)
    now = datetime.now()
    batch_id = now.strftime("%Y%m%d_%H%M%S_%f")
    tmp = ext_dir / f".tmp-{batch_id}"
    tmp.mkdir(parents=True)

    def listish(df: pd.DataFrame, cols) -> pd.DataFrame:
        # Same on-disk format as the archive: python-repr lists.
        df = df.copy()
        for c in cols:
            df[c] = df[c].map(lambda v: str(list(v)))
        return df

    # clean_year (first release of the song) is only known for bulk imports
    extra = [c for c in ("clean_year",) if c in tracks.columns]
    listish(tracks[TRACK_COLUMNS + [SOURCE_COLUMN] + extra], ["artists", "id_artists"]).to_csv(tmp / "tracks.csv", index=False)
    listish(artists[ARTIST_COLUMNS], ["genres"]).to_csv(tmp / "artists.csv", index=False)

    meta = {
        "created_at": now.isoformat(timespec="seconds"),
        "source": source,
        "tracks": len(tracks),
        "artists": len(artists),
        "active": True,
    }
    _write_meta(tmp, meta)
    # The rename publishes the batch: a crash before it leaves only an ignored .tmp dir.
    os.rename(tmp, ext_dir / batch_id)
    return {**meta, "id": batch_id}


def _batch_dir(ext_dir: Path, batch_id: str) -> Path:
    batch_dir = Path(ext_dir) / batch_id
    if not _BATCH_ID.match(batch_id) or not (batch_dir / "meta.json").is_file():
        raise KeyError(batch_id)
    return batch_dir


def _update_meta(ext_dir: Path, batch_id: str, **changes) -> dict:
    batch_dir = _batch_dir(ext_dir, batch_id)
    meta = {**json.loads((batch_dir / "meta.json").read_text(encoding="utf-8")), **changes}
    _write_meta(batch_dir, meta)
    return {**meta, "id": batch_id}


def set_batch_active(ext_dir: Path, batch_id: str, active: bool) -> dict:
    return _update_meta(ext_dir, batch_id, active=bool(active))


def rename_batch(ext_dir: Path, batch_id: str, name: str) -> dict:
    """A name to show. "source" stays: it says which batches go through the venue filter."""
    return _update_meta(ext_dir, batch_id, name=name)


def delete_batch(ext_dir: Path, batch_id: str) -> None:
    """For good. The rename first: a crash half way leaves only an ignored .tmp dir."""
    batch_dir = _batch_dir(ext_dir, batch_id)
    gone = batch_dir.with_name(f".tmp-deleted-{batch_id}")
    os.rename(batch_dir, gone)
    shutil.rmtree(gone)


def active_batch_ids(ext_dir: Path) -> List[str]:
    return [b["id"] for b in list_batches(ext_dir) if b.get("active")]


def load_active(ext_dir: Optional[Path], *, skip: Iterable[str] = (), only: Optional[Iterable[str]] = None) -> Tuple[pd.DataFrame, pd.DataFrame, List[str]]:
    """(tracks, artists, batch ids) of the active batches; empty frames if none.
    skip: batches to leave out. only: exactly these, active or not."""
    if ext_dir is None:
        return pd.DataFrame(), pd.DataFrame(), []
    if only is None:
        ids = [i for i in active_batch_ids(ext_dir) if i not in set(skip)]
    else:
        ids = [b["id"] for b in list_batches(ext_dir) if b["id"] in set(only)]
    if not ids:
        return pd.DataFrame(), pd.DataFrame(), []
    bulk = {b["id"]: bool(BULK_SOURCE.match(str(b.get("source", "")))) for b in list_batches(ext_dir)}
    tracks = pd.concat([pd.read_csv(Path(ext_dir) / i / "tracks.csv").assign(**{BULK_COLUMN: bulk[i]}) for i in ids],
                       ignore_index=True)
    artists = pd.concat([pd.read_csv(Path(ext_dir) / i / "artists.csv") for i in ids], ignore_index=True)
    return tracks, artists, ids
