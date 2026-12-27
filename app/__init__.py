import os

from flask import Flask, redirect
from pathlib import Path

from .services.catalog import Catalog
from .services.clean_copy import CleanCopy
from .services.covers import Covers
from .services.favorites import Favorites
from .services.genre_rules import GenreRules
from .services.song_rules import SongRules
from .services.data_store import DataStore
from .services.extender_service import ExtenderService
from .services.jobs import JobRunner
from .services.recommender import PlaylistRecommender, RecommenderConfig
from .services.planner_service import PlannerService


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
EXTENSIONS_DIR = DATA_DIR / "archive" / "extensions"
CLEANING_CSV = DATA_DIR / "working" / "cleaning" / "decisions.csv"


def load_core_services(app):
    """(Re)build the dataset-backed singletons, then swap them in together."""
    # The tidy copy if there is one; these switches need the original files.
    original = os.environ.get("SISMA_DATASET") == "archive" or "0" in (os.environ.get("SISMA_CLEAN"), os.environ.get("SISMA_FILTERS"))
    clean = None if original else CleanCopy.open(DATA_DIR / "clean")
    store = DataStore(
        tracks_csv_path=str(clean.tracks if clean else DATA_DIR / "archive" / "tracks.csv"),
        artists_csv_path=str(clean.artists if clean else DATA_DIR / "archive" / "artists.csv"),
        ui_genre_min_count=50,
        ui_genre_top_k=200,
        extensions_dir=EXTENSIONS_DIR,
        cleaning_csv_path=None if clean or os.environ.get("SISMA_CLEAN") == "0" else str(CLEANING_CSV),
        venue_filter=os.environ.get("SISMA_FILTERS") != "0",
        clean_copy=clean,
    )

    config = RecommenderConfig(k=50, max_per_artist=2)
    recommender = PlaylistRecommender(store, config=config)
    recommender.never = lambda: app.config["SONG_RULES"].everywhere()
    planner_service = PlannerService(recommender)

    app.config.update(
        DATASTORE=store,
        RECOMMENDER=recommender,
        PLANNER_SERVICE=planner_service,
    )


def create_app():
    base_dir = Path(__file__).resolve().parent
    templates_dir = base_dir / "templates"
    static_dir = base_dir / "static"

    app = Flask(
        __name__,
        template_folder=str(templates_dir),
        static_folder=str(static_dir),
    )

    # Blueprints
    from app.blueprints.discovery import bp as discovery_bp
    from app.blueprints.spotify import bp as spotify_bp
    from app.blueprints.planner import bp as planner_bp
    from app.blueprints.extender import bp as extender_bp
    from app.blueprints.visualize import bp as visualize_bp

    app.register_blueprint(discovery_bp)
    app.register_blueprint(spotify_bp)
    app.register_blueprint(planner_bp)
    app.register_blueprint(extender_bp)
    app.register_blueprint(visualize_bp)
    app.add_url_rule("/visualize/", "old_visualize", lambda: redirect("/visualizer/"))  # its address until Dec 2026

    # -------------------------
    # Core services (singletons)
    # -------------------------
    app.config["SONG_RULES"] = SongRules(DATA_DIR / "song_rules.json")
    load_core_services(app)

    app.config["COVERS"] = Covers(DATA_DIR / "covers.json")
    app.config["FAVORITES"] = Favorites(DATA_DIR / "favorites.json")
    app.config["GENRE_RULES"] = GenreRules(DATA_DIR / "genre_rules.json")
    app.config["EXTENDER_JOBS"] = JobRunner()
    app.config["EXTENDER_SERVICE"] = ExtenderService(
        Catalog(
            tracks_parquet=DATA_DIR / "processed" / "tracks_sisma.parquet",
            artists_csv=DATA_DIR / "processed" / "artists.csv",
            archive_artists_csv=DATA_DIR / "archive" / "artists.csv",
        ),
        ext_dir=EXTENSIONS_DIR,
    )

    return app
