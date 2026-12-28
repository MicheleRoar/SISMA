# app/services/clean_dataset.py
"""Builds data/clean (see clean_copy.py). Archive and extensions are only read."""
from __future__ import annotations

import json
import os
import shutil
from datetime import datetime
from pathlib import Path
from typing import Iterable, Optional

import pandas as pd

from . import cleaning
from .data_store import DataStore
from .extensions import active_batch_ids, load_active
from .genre_builder import parse_list
from .tidy import order_artists, tidy_date, tidy_title

COLUMNS = ["id", "name", "artists", "id_artists", "year", "release_date", "date_precision", "genres", "popularity",
           "duration_ms", "explicit", "tempo", "energy", "danceability", "valence", "acousticness", "instrumentalness",
           "speechiness", "liveness", "loudness", "key", "mode", "time_signature", "features_source", "original_name"]


def drop_repeats(df: pd.DataFrame, by_hand: set) -> pd.DataFrame:
    """Same title and an artist in common: the most played stays.

    A song chosen by hand never sends away a more played one. It stays beside it if its
    artists are not exactly the same (the original next to the one with a guest).
    """
    order = df.assign(_hand=df["id"].isin(by_hand)).sort_values(["popularity", "_hand"], ascending=False, kind="stable")
    composers = {i for ids, genres in zip(df["id_artists"], df["genres"])
                 if any(cleaning.CLASSICAL_GENRES.search(g) for g in genres) for i in ids}
    index, keep = cleaning.SongIndex(), []
    for row, track_id, name, ids, hand in zip(order.index, order["id"], order["name"], order["id_artists"], order["_hand"]):
        repeat = index.has_same(track_id, name, ids) if hand else index.has(track_id, name, ids, composers)
        if not repeat:
            keep.append(row)
            index.add(track_id, name, ids)
    return df.loc[sorted(keep)]


def build(data: Path, batches: Optional[Iterable[str]] = None) -> int:
    """Archive + these extensions (all the active ones by default) -> data/clean. Returns the number of tracks."""
    archive, target = Path(data) / "archive", Path(data) / "clean"
    ids = active_batch_ids(archive / "extensions") if batches is None else sorted(batches)
    store = DataStore(str(archive / "tracks.csv"), str(archive / "artists.csv"), extensions_dir=archive / "extensions",
                      cleaning_csv_path=str(Path(data) / "working" / "cleaning" / "decisions.csv"), venue_filter=True, only_batches=ids)
    df = store.get_df().rename(columns={"track_id": "id", "track_name": "original_name"})
    ext, ext_artists, _ = load_active(archive / "extensions", only=ids)
    by_hand = set(ext.loc[~ext["_bulk"], "id"]) if len(ext) else set()
    artists = pd.concat([pd.read_csv(archive / "artists.csv"), ext_artists], ignore_index=True).drop_duplicates("id", keep="last")
    followers = pd.to_numeric(artists.set_index("id")["followers"], errors="coerce").fillna(0).to_dict()

    df["original_name"] = df["original_name"].astype(str)
    df["name"] = df["original_name"].map(tidy_title)
    for c in ("artists", "id_artists"):
        df[c] = df[c].map(lambda v: [" ".join(str(x).split()) for x in parse_list(str(v))])
    ordered = [order_artists(n, a, i, followers) if s == "catalog" else (a, i)
               for n, a, i, s in zip(df["name"], df["artists"], df["id_artists"], df["features_source"])]
    df["artists"], df["id_artists"] = [o[0] for o in ordered], [o[1] for o in ordered]
    dates = df["release_date"].map(tidy_date)
    df["release_date"], df["date_precision"] = dates.str[0], dates.str[1]
    df["genres"] = df["genres_list"].map(lambda gs: sorted({str(g).strip().lower() for g in gs}))
    for c in ("year", "popularity", "duration_ms", "explicit", "key", "mode", "time_signature"):
        df[c] = df[c].round().astype(int)
    df["tempo"], df["loudness"] = df["tempo"].round(1), df["loudness"].round(1)
    for c in ("energy", "danceability", "valence", "acousticness", "instrumentalness", "speechiness", "liveness"):
        df[c] = df[c].round(3)
    before, everything = len(df), set(df["id"])
    df = drop_repeats(df, by_hand).sort_values(["popularity", "id"], ascending=[False, True])[COLUMNS]
    print(f"{before:,} brani in SISMA, {before - len(df):,} ripetizioni tolte, {len(df):,} nella copia")

    tmp = target / ".new"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    used = {i for ids in df["id_artists"] for i in ids}
    artists[artists["id"].isin(used)].to_csv(tmp / "artists.csv", index=False)
    out = df.copy()
    for c in ("artists", "id_artists", "genres"):
        out[c] = out[c].map(str)
    out.to_csv(tmp / "tracks.csv", index=False)
    (tmp / "left_out.txt").write_text("\n".join(sorted(store.cleaned_out_ids | (everything - set(df["id"])))), encoding="utf-8")
    info = {"created_at": datetime.now().isoformat(timespec="seconds"), "tracks": len(df), "artists": len(used),
            "filtered_out": store.filtered_out, "repeats": before - len(df),
            "merged": ids}
    (tmp / "info.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    for f in sorted(tmp.iterdir(), key=lambda f: f.name == "info.json"):  # the list of what is inside goes last
        os.replace(f, target / f.name)
    tmp.rmdir()
    return len(df)
