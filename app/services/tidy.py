# app/services/tidy.py
"""One way of writing titles, dates and artists, whatever the source of a track."""
from __future__ import annotations

import re
import unicodedata
from typing import Dict, List, Tuple

_QUOTES = str.maketrans({"\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"', "\u00a0": " ", "\u200b": None, "\ufeff": None})
_FEAT = re.compile(r"[(\[]\s*(?:feat|ft|with|con)\b\.?\s*([^)\]]+)[)\]]|\b(?:feat|ft)\.\s*(.+)$", re.I)
_SPLIT = re.compile(r"(\s+[-(\[].*)$", re.S)


def _is_shouted(text: str) -> bool:
    """All capitals and at least two real words: "NISSAN ALTIMA", not "SOS" or "R.E.M."."""
    return not any(c.islower() for c in text) and len(re.findall(r"[^\W\d_]{3,}", text)) >= 2


def _calm(text: str) -> str:
    def word(m):
        w = m.group()
        return w if re.fullmatch(r"[IVX]+", w) else w[0] + w[1:].lower()
    return re.sub(r"[^\W\d_]+(?:'[^\W\d_]+)*", word, text)


def tidy_title(name: str) -> str:
    """Clean spaces and quotes, no titles all in capitals, first letter a capital."""
    text = " ".join(unicodedata.normalize("NFC", str(name)).translate(_QUOTES).split())
    m = _SPLIT.search(text)
    main, note = (text[:m.start()], m.group(1)) if m else (text, "")
    if _is_shouted(main):
        text = _calm(main) + note
    for i, c in enumerate(text):
        if c.isalpha():
            up = c.upper()
            return text[:i] + up + text[i + 1:] if len(up) == 1 else text
        if c.isdigit():
            break
    return text


def tidy_date(value) -> Tuple[str, str]:
    """(YYYY-MM-DD, precision). A missing month or day is written 01 and said in the precision."""
    m = re.match(r"(\d{4})(?:-(\d{2}))?(?:-(\d{2}))?", str(value))
    if not m or m.group(1) == "0000":
        return "", ""
    year, month, day = m.groups()
    precision = "day" if day else "month" if month else "year"
    return f"{year}-{month or '01'}-{day or '01'}", precision


def order_artists(title: str, names: List[str], ids: List[str], followers: Dict[str, float]) -> Tuple[List[str], List[str]]:
    """Main artist first: the catalog lists them in no order. Guests named in the title go last."""
    if len(names) < 2 or len(names) != len(ids):
        return names, ids
    m = _FEAT.search(title)
    guests = ((m.group(1) or m.group(2)) if m else "").lower()
    order = sorted(range(len(names)), key=lambda i: (names[i].lower() in guests, -(followers.get(ids[i]) or 0)))
    return [names[i] for i in order], [ids[i] for i in order]
