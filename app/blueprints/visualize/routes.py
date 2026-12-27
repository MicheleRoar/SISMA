# app/blueprints/visualize/routes.py
from __future__ import annotations

from flask import Blueprint, Response, current_app, jsonify, render_template, request

from app.services.presets import PRESETS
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
