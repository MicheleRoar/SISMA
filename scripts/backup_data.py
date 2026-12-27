"""Zip the data that git does not keep and SISMA needs to start.

    python scripts/backup_data.py                       -> data/backup/
    python scripts/backup_data.py /Volumes/NAS/sisma    -> another disk (safer)

Left out: data/processed and data/raw, about 110 GB of public catalogue. Without them
SISMA works, except for adding songs from the local catalogue and cleaning again."""
from __future__ import annotations

import sys
import zipfile
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
KEEP = [
    "data/archive/tracks.csv", "data/archive/artists.csv", "data/archive/extensions",
    "data/clean", "data/working/cleaning", "data/working/exportify_import", "data/regions_results.json",
]


def backup(target: Path, root: Path = ROOT) -> Path:
    files = []
    for item in map(root.joinpath, KEEP):
        if not item.exists():
            print(f"manca, salto: {item.relative_to(root)}")
        files += [item] if item.is_file() else sorted(f for f in item.rglob("*") if f.is_file())
    if not files:
        raise SystemExit("Non c'è niente da copiare.")
    target.mkdir(parents=True, exist_ok=True)
    out = target / f"sisma_data_{datetime.now():%Y-%m-%d_%H%M%S}.zip"
    part = out.with_suffix(".part")
    with zipfile.ZipFile(part, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for f in files:
            z.write(f, f.relative_to(root))
    with zipfile.ZipFile(part) as z:
        bad = z.testzip()
    if bad:
        raise SystemExit(f"Copia non riuscita: {bad} è danneggiato.")
    part.rename(out)
    print(f"{len(files)} file, {out.stat().st_size / 1e6:.0f} MB: {out}")
    return out


if __name__ == "__main__":
    backup(Path(sys.argv[1]).expanduser() if len(sys.argv) > 1 else ROOT / "data" / "backup")
