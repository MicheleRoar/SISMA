# app/services/venue_filter.py
"""Songs that pass the cleaning rules but have no place in a restaurant or a shop.

Applied when the dataset is loaded: no file changes. SISMA_FILTERS=0 turns it off.
Tracks chosen by hand in the Extender (a playlist, a CSV, a search) are never removed.
"""
from __future__ import annotations

import re
from typing import Dict

import numpy as np
import pandas as pd

# Music for far markets: Indian, Turkish, Arab, Israeli, Greek, Persian, East European, Asian.
FAR_GENRES = re.compile(
    r"filmi|\w+wood\b(?<!hollywood)|\bdesi\b|tamil|telugu|punjabi|bhangra|carnatic|hindustani|hindi|malayalam|kannada"
    r"|bhajan|ghazal|qawwali|\bsufi|bangla|bengali|marathi|gujarati|bhojpuri|haryanvi|\bindian\b|pakistan|nepal|sri lankan|sinhala|chutney"
    r"|^[jkcv]-|\b[jkcv]-pop|mandopop|cantopop|hokkien|korean|japan|chinese|taiwan|hong kong|singapor|\banime|otacore|vocaloid|visual kei"
    r"|\benka|kayo|shibuya-kei|classic city pop"
    r"|indones|\bindo\b|\bthai|luk thung|mor lam|malay|\bopm\b|pinoy|kundiman|vietnam|khmer|burmese|dangdut|lagu jawa|mongolian"
    r"|turk|anadolu|kapak|arabesk|karadeniz|\barab|egyptian|lebanese|khaleeji|\brai$|persian|iranian|israel|mizrahi|kurdish|azeri|armenian|georgian|kazakh|uzbek"
    r"|\bgreek|laiko|entehno|rebetiko"
    r"|polish|disco polo|sung poetry|russian|czech|\bczsk|slovak|sloven|hungarian|magyar|romanian|manele|bulgarian|chalga|serbian|croatian|bosnian"
    r"|yugoslav|\bex-yu|turbo folk|narodna|balkan|macedonian|albanian|ukrainian|belarus|estonian|latvian|lithuanian")
# Genres of performers of Chopin, Tchaikovsky or Liszt: not a sign of a far market.
CLASSICAL = re.compile(r"classical|romanticism")
ITALIAN = re.compile(r"ital|napol|neapol|genovese|d'autore|sanremo")
# With as many far genres as others, one of these means an international hit
# (Coldplay with BTS, Inna, Edward Maya).
INTERNATIONAL = re.compile(r"^(?:europop|eurodance|dance pop|pop dance|permanent wave|disco|new wave|funk|edm|soul|boy band|latin pop|hip hop|pop rap)$")
FAR_LETTER = re.compile(r"[\u0370-\u1dff\u3040-\u9fff\uac00-\ud7af]")
LATIN_LETTER = re.compile(r"[A-Za-z\u00c0-\u024f]")

# Drafts are recognised by the note after the title: "Take Five" and "Demons" are songs.
DRAFT = re.compile(
    r"[-(\[][^-(\[]*\b(?:demo|demos|outtake|out-take|rehearsal|rough mix|alternat(?:e|ive) take|take \d+|spoken|commentary|interview)\b"
    r"|\bskit\b|\bcommentary\b", re.I)
# "Intro" by The xx is a full song: short ones only.
BRIDGE = re.compile(r"\b(?:intro|outro|interlude|interludio)\b", re.I)
BRIDGE_MAX_MS = 120_000


def _far_market(genres) -> bool:
    genres = [str(g).lower() for g in genres]
    if any(ITALIAN.search(g) for g in genres):
        return False
    far = sum(1 for g in genres if FAR_GENRES.search(g) and not CLASSICAL.search(g))
    if far * 2 == len(genres):
        return far > 0 and not any(INTERNATIONAL.search(g) for g in genres)
    return far * 2 > len(genres)


def _far_script(name: str) -> bool:
    """Mostly letters of another alphabet, and more than one: "Ω" is a title like any other."""
    far = len(FAR_LETTER.findall(name))
    return far > 1 and far > len(LATIN_LETTER.findall(name))


def unsuitable(tracks: pd.DataFrame) -> Dict[str, np.ndarray]:
    """group -> which rows to leave out. Needs track_name, duration_ms and genres_list."""
    names = tracks["track_name"].fillna("").astype(str)
    italian = tracks["genres_list"].map(lambda gs: any(ITALIAN.search(str(g).lower()) for g in gs)).to_numpy(dtype=bool)
    far = tracks["genres_list"].map(_far_market).to_numpy(dtype=bool)
    script = names.map(_far_script).to_numpy(dtype=bool)
    duration = pd.to_numeric(tracks["duration_ms"], errors="coerce").fillna(0).to_numpy()
    draft = names.map(lambda n: bool(DRAFT.search(n))).to_numpy(dtype=bool)
    bridge = names.map(lambda n: bool(BRIDGE.search(n))).to_numpy(dtype=bool) & (duration < BRIDGE_MAX_MS)
    return {"far_markets": far | (script & ~italian), "drafts": draft | bridge}
