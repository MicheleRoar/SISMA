# app/blueprints/visualize/routes.py
from __future__ import annotations

from flask import Blueprint, Response, current_app, jsonify, render_template, request

from app.services.calendar import rules_calendar
from app.services.planner_service import PlannerService
from app.services.presets import PRESETS
from app.services.song_slots import slots_of
from app.services.visualize_service import service_for, MAX_NAMES

bp = Blueprint("visualize", __name__, url_prefix="/visualizer")


@bp.get("/")
def index():
    return render_template("visualize/index.html", presets=list(PRESETS.keys()))


@bp.get("/api/meta")
def api_meta():
    return jsonify(service_for(current_app).meta())


@bp.get("/api/columns")
def api_columns():
    """The numeric columns one after the other, in the order given by /api/meta."""
    service = service_for(current_app)
    return Response(service.columns(), mimetype="application/octet-stream",
                    headers={"Cache-Control": "no-store", "X-Dataset-Version": str(service.version)})


def _discovery():
    data = request.get_json(silent=True)
    found = data.get("discovery") if isinstance(data, dict) else None
    return found if isinstance(found, dict) else None


@bp.post("/api/universe")
def api_universe():
    discovery = _discovery()
    if discovery is None:
        return jsonify({"error": "Selezione mancante."}), 400
    return jsonify(service_for(current_app).universe(discovery))


@bp.post("/api/pool")
def api_pool():
    discovery = _discovery()
    if discovery is None:
        return jsonify({"error": "Selezione mancante."}), 400
    return jsonify(service_for(current_app).pool(discovery))


@bp.get("/api/names")
def api_names():
    rows = [int(r) for r in request.args.get("rows", "").split(",") if r.isdigit()]
    return jsonify(service_for(current_app).names(rows))


@bp.get("/api/favorites")
def api_favorites():
    """The starred tracks, the last one first."""
    service = service_for(current_app)
    rows = service.rows_of(current_app.config["FAVORITES"].ids())
    return jsonify([song for i in range(0, len(rows), MAX_NAMES) for song in service.names(rows[i:i + MAX_NAMES])])


@bp.get("/api/find")
def api_find():
    """Songs by title, artist or Spotify link."""
    service = service_for(current_app)
    return jsonify(service.names(service.finder.find(request.args.get("q", "")[:200])))


@bp.get("/api/slots_of")
def api_slots_of():
    """The calendar slots, with the choices of the Planner, seen from one song."""
    rows = service_for(current_app).rows_of([request.args.get("track_id", "")])
    if not rows:
        return jsonify({"error": "Il brano non è nel catalogo."}), 404
    slots = current_app.config["GENRE_RULES"].apply(rules_calendar())
    starred = request.args["track_id"] in current_app.config["FAVORITES"].ids()
    return jsonify(slots_of(PlannerService.from_app(current_app), slots, rows[0], current_app.config["SONG_RULES"], starred))


@bp.get("/api/song_choices")
def api_song_choices():
    """The songs excluded or put in by hand, with where."""
    service, found = service_for(current_app), {}
    for c in current_app.config["SONG_RULES"].choices():
        found.setdefault(c["genre"], []).append({"action": c["action"], "scope": c["scope"]})
    rows = service.rows_of(list(found)[::-1])
    songs = [song for i in range(0, len(rows), MAX_NAMES) for song in service.names(rows[i:i + MAX_NAMES])]
    return jsonify([{**song, "choices": found[song["id"]]} for song in songs])
