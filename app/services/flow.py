# app/services/flow.py
"""Order of the tracks inside a time slot. planner.js has the same rules (orderByFlow)."""
from __future__ import annotations

from typing import Any, List, Optional, Sequence

import pandas as pd

FLOWS = ("rise", "fall", "arc")
DEFAULT_FLOW = "rise"


def normalize_flow(value: Any, preset: Optional[dict] = None) -> str:
    """The requested flow, else the preset's, else BPM rising."""
    for candidate in (value, (preset or {}).get("flow")):
        candidate = str(candidate or "").strip().lower()
        if candidate in FLOWS:
            return candidate
    return DEFAULT_FLOW


def flow_order(bpm: Sequence[Any], artists: Sequence[Any], flow: str) -> List[int]:
    """Positions of the tracks in playing order.

    rise / fall: BPM up / down. arc: up for the first two thirds, then down.
    An artist never plays twice in a row, if another track is close enough."""
    values = pd.to_numeric(pd.Series(list(bpm)), errors="coerce")
    known = [int(i) for i in values.dropna().sort_values(kind="stable").index]
    unknown = [int(i) for i in values[values.isna()].index]
    if flow == "fall":
        known.reverse()
    elif flow == "arc":
        down = [t for n, t in enumerate(known) if n % 3 == 1]
        known = [t for n, t in enumerate(known) if n % 3 != 1] + down[::-1]
    order = known + unknown

    names = [str(a or "").strip().lower() for a in artists]
    for i in range(1, len(order)):
        if names[order[i]] and names[order[i]] == names[order[i - 1]]:
            for j in range(i + 1, min(i + 6, len(order))):
                if names[order[j]] != names[order[i - 1]]:
                    order[i], order[j] = order[j], order[i]
                    break
    return order


def order_playlist(df: pd.DataFrame, flow: str) -> pd.DataFrame:
    if df is None or df.empty:
        return df
    column = "bpm" if "bpm" in df.columns else "tempo"
    if column not in df.columns:
        return df
    artists = df["artists"] if "artists" in df.columns else [""] * len(df)
    return df.iloc[flow_order(df[column], artists, flow)].reset_index(drop=True)
