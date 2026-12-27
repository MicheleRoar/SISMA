"""Rebuild the tidy dataset (data/clean) that SISMA starts from.

    python scripts/build_clean_dataset.py

It puts together the archive and all the active extensions, without what the filters leave out.
The Extender page does the same with "Unisci al dataset pulito", one extension at a time.
SISMA_DATASET=archive python run.py starts from the original files instead."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.services.clean_dataset import build

if __name__ == "__main__":
    build(ROOT / "data")
