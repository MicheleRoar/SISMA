# app/blueprints/extender/routes.py
from __future__ import annotations

from flask import Blueprint, current_app, jsonify, render_template, request

from app.services import exportify
from app.services.extensions import active_batch_ids, list_batches, set_batch_active
from app.services.jobs import JobBusy
from app.services.slot_profiles import slot_profiles, tracks_in_dataset
from app.services.spotify_client import SpotifyClient, SpotifyError, parse_playlist_id

bp = Blueprint("extender", __name__, url_prefix="/extender")

MAX_CSV_BYTES = 20 * 1024 * 1024


def _service():
    return current_app.config["EXTENDER_SERVICE"]


def _jobs():
    return current_app.config["EXTENDER_JOBS"]


def _error(message: str, status: int = 400):
    return jsonify({"ok": False, "error": message}), status


def _start(fn):
    try:
        return jsonify({"ok": True, "job_id": _jobs().start(fn)}), 202
    except JobBusy as e:
        return _error(str(e), 409)


def _str_list(value) -> list:
    return [str(v).strip() for v in value if str(v).strip()] if isinstance(value, list) else []


def _batches_payload() -> dict:
    ext_dir = _service().ext_dir
    return {
        "batches": list_batches(ext_dir)[::-1],
        "needs_reload": active_batch_ids(ext_dir) != current_app.config["DATASTORE"].extension_ids,
        "dataset_tracks": len(current_app.config["DATASTORE"].get_df()),
    }


@bp.get("/")
def index():
    return render_template(
        "extender/index.html", catalog_available=_service().catalog.available(),
        profiles=[{k: p[k] for k in ("id", "label", "group", "ranges")} for p in slot_profiles().values()])


@bp.post("/api/playlists")
def api_playlists():
    token = str((request.get_json(silent=True) or {}).get("token") or "").strip()
    if not token:
        return _error("Collega prima l'account Spotify.")
    try:
        return jsonify({"ok": True, "playlists": SpotifyClient(token).playlists()})
    except SpotifyError as e:
        return _error(str(e), 401 if e.status == 401 else 502)


@bp.post("/api/preview/spotify")
def api_preview_spotify():
    payload = request.get_json(silent=True) or {}
    token = str(payload.get("token") or "").strip()
    if not token:
        return _error("Collega prima l'account Spotify.")

    ids = []
    for value in _str_list(payload.get("playlists")):
        pid = parse_playlist_id(value)
        if not pid:
            return _error(f"Link di playlist non valido: {value}")
        ids.append(pid)
    ids = list(dict.fromkeys(ids))
    if not ids:
        return _error("Seleziona almeno una playlist.")

    use_reccobeats = payload.get("use_reccobeats", True) is True
    service, store = _service(), current_app.config["DATASTORE"]
    return _start(lambda progress: service.preview_playlists(
        store, SpotifyClient(token), ids, progress, use_reccobeats))


@bp.post("/api/preview/catalog")
def api_preview_catalog():
    payload = request.get_json(silent=True) or {}
    try:
        def number(name, default=None):
            value = payload.get(name)
            return default if value in (None, "") else int(value)

        filters = {
            "genres": _str_list(payload.get("genres")),
            "artists": _str_list(payload.get("artists")),
            "year_from": number("year_from"),
            "year_to": number("year_to"),
            "min_popularity": max(0, min(number("min_popularity", 40), 100)),
            "limit": number("limit", 500),
        }
    except (TypeError, ValueError):
        return _error("Anni, popolarità e numero di tracce devono essere numeri interi.")
    if filters["year_from"] and filters["year_to"] and filters["year_from"] > filters["year_to"]:
        return _error("L'anno iniziale è successivo a quello finale.")

    service, store = _service(), current_app.config["DATASTORE"]
    return _start(lambda progress: service.preview_catalog(store, filters, progress))


@bp.post("/api/preview/slot")
def api_preview_slot():
    payload = request.get_json(silent=True) or {}
    profile = slot_profiles().get(str(payload.get("slot") or ""))
    if profile is None:
        return _error("Scegli una fascia.")
    try:
        def number(name, default=None):
            value = payload.get(name)
            return default if value in (None, "") else int(value)

        year_from, year_to = number("year_from"), number("year_to")
        min_popularity, limit = max(0, min(number("min_popularity", 30), 100)), number("limit", 500)
    except (TypeError, ValueError):
        return _error("Anni, popolarità e numero di tracce devono essere numeri interi.")
    if year_from and year_to and year_from > year_to:
        return _error("L'anno iniziale è successivo a quello finale.")

    italian_only = payload.get("music") == "italian"
    service, store, rec = _service(), current_app.config["DATASTORE"], current_app.config["RECOMMENDER"]
    return _start(lambda progress: service.preview_slot(
        store, profile, italian_only=italian_only, year_from=year_from, year_to=year_to,
        min_popularity=min_popularity, limit=limit, progress=progress,
        in_dataset=tracks_in_dataset(rec, profile, italian_only)))


@bp.post("/api/preview/csv")
def api_preview_csv():
    file = request.files.get("file")
    if file is None or not file.filename:
        return _error("Scegli un file CSV.")
    data = file.read(MAX_CSV_BYTES + 1)
    if len(data) > MAX_CSV_BYTES:
        return _error("File troppo grande: esporta una playlist alla volta.", 413)
    try:
        found = exportify.read_csv(data)
    except exportify.ExportifyError as e:
        return _error(str(e))
    if found.empty:
        return _error("Il CSV non contiene brani Spotify.")

    name = file.filename.replace("\\", "/").rsplit("/", 1)[-1][:80]
    service, store = _service(), current_app.config["DATASTORE"]
    return _start(lambda progress: service.preview_csv(store, found, name, progress))


@bp.get("/api/jobs/<job_id>")
def api_job(job_id: str):
    job = _jobs().get(job_id)
    if job is None:
        return _error("Operazione non più disponibile: rilanciala.", 404)
    out = {"ok": True, "status": job["status"], "progress": job["progress"], "error": job["error"]}
    if job["status"] == "done" and isinstance(job["result"], dict) and "tracks" in job["result"]:
        out["preview"] = _service().preview_json(job["result"])
    return jsonify(out)


@bp.post("/api/apply")
def api_apply():
    payload = request.get_json(silent=True) or {}
    job = _jobs().get(str(payload.get("job_id") or ""))
    if job is None or not isinstance(job["result"], dict):
        return _error("Ricerca non più disponibile: rilanciala.", 404)
    if job.get("applied"):
        return _error("Questa ricerca è già stata aggiunta al dataset.", 409)

    track_ids = _str_list(payload.get("track_ids"))
    if not track_ids:
        return _error("Seleziona almeno una traccia.")
    genres = payload.get("genres")
    genres = {str(k): _str_list(v) for k, v in genres.items()} if isinstance(genres, dict) else {}

    try:
        result = _service().apply(job["result"], track_ids, genres)
    except ValueError as e:
        return _error(str(e))
    job["applied"] = True
    return jsonify({"ok": True, **result, **_batches_payload()})


@bp.get("/api/batches")
def api_batches():
    return jsonify({"ok": True, **_batches_payload()})


@bp.post("/api/batches/<batch_id>")
def api_batch_toggle(batch_id: str):
    active = (request.get_json(silent=True) or {}).get("active")
    if not isinstance(active, bool):
        return _error("Valore 'active' mancante.")
    try:
        set_batch_active(_service().ext_dir, batch_id, active)
    except KeyError:
        return _error("Estensione non trovata.", 404)
    return jsonify({"ok": True, **_batches_payload()})


@bp.post("/api/reload")
def api_reload():
    from app import load_core_services

    app = current_app._get_current_object()

    def run(progress):
        progress("Ricarico il dataset…")
        load_core_services(app)

    return _start(run)
