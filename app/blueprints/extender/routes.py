# app/blueprints/extender/routes.py
from __future__ import annotations

from flask import Blueprint, current_app, jsonify, render_template, request

from app.services import exportify
from app.services.extensions import delete_batch, list_batches, rename_batch, set_batch_active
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
    """The extensions still on their own: those inside the clean dataset are not listed."""
    store, clean = current_app.config["DATASTORE"], current_app.config["DATASTORE"].clean_copy
    batches = [b for b in list_batches(_service().ext_dir) if not clean or b["id"] not in clean.merged]
    return {
        "batches": batches[::-1],
        "needs_reload": [b["id"] for b in batches if b.get("active")] != store.extension_ids,
        "dataset_tracks": len(store.get_df()),
        "clean": clean and {"tracks": clean.info["tracks"], "created_at": clean.info["created_at"], "extensions": len(clean.merged)},
    }


def _own_batch(batch_id: str) -> None:
    """KeyError unless it is one of the listed extensions."""
    if batch_id not in {b["id"] for b in _batches_payload()["batches"]}:
        raise KeyError(batch_id)


@bp.get("/")
def index():
    return render_template(
        "extender/index.html", catalog_available=_service().catalog.available(),
        profiles=[{k: p[k] for k in ("id", "label", "group", "ranges")} for p in slot_profiles(current_app.config["GENRE_RULES"]).values()])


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
    profile = slot_profiles(current_app.config["GENRE_RULES"]).get(str(payload.get("slot") or ""))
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
def api_batch_change(batch_id: str):
    """{"active": bool} and/or {"name": str}"""
    payload = request.get_json(silent=True) or {}
    active, name = payload.get("active"), payload.get("name")
    if name is not None:
        name = " ".join(str(name).split())[:80]
        if not name:
            return _error("Scrivi un nome.")
    elif not isinstance(active, bool):
        return _error("Valore 'active' mancante.")
    try:
        _own_batch(batch_id)
        if name is not None:
            rename_batch(_service().ext_dir, batch_id, name)
        if isinstance(active, bool):
            set_batch_active(_service().ext_dir, batch_id, active)
    except KeyError:
        return _error("Estensione non trovata.", 404)
    return jsonify({"ok": True, **_batches_payload()})


@bp.post("/api/batches/<batch_id>/delete")
def api_batch_delete(batch_id: str):
    if _jobs().running():
        return _error("C'è già un'operazione in corso: attendi che finisca.", 409)
    try:
        _own_batch(batch_id)
        delete_batch(_service().ext_dir, batch_id)
    except KeyError:
        return _error("Estensione non trovata.", 404)
    return jsonify({"ok": True, **_batches_payload()})


@bp.post("/api/batches/<batch_id>/merge")
def api_batch_merge(batch_id: str):
    """Into the clean dataset, which is rebuilt: the extension then leaves the list."""
    from app import DATA_DIR, load_core_services
    from app.services.clean_dataset import build

    app, clean = current_app._get_current_object(), current_app.config["DATASTORE"].clean_copy
    if clean is None:
        return _error("Il dataset pulito non c'è ancora: crealo con python scripts/build_clean_dataset.py e riavvia SISMA.", 409)
    try:
        _own_batch(batch_id)
    except KeyError:
        return _error("Estensione non trovata.", 404)

    def run(progress):
        progress("Unisco l'estensione al dataset pulito: circa un minuto…")
        build(DATA_DIR, {*clean.merged, batch_id})
        progress("Ricarico il dataset…")
        load_core_services(app)

    return _start(run)


@bp.post("/api/reload")
def api_reload():
    from app import load_core_services

    app = current_app._get_current_object()

    def run(progress):
        progress("Ricarico il dataset…")
        load_core_services(app)

    return _start(run)
