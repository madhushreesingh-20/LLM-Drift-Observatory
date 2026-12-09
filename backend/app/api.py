"""HTTP API (Starlette) and static server for the built dashboard. One local URL: http://127.0.0.1:8000"""
import json
import logging
import math
import threading
import time
from collections import defaultdict, deque
from contextlib import asynccontextmanager

from starlette.applications import Starlette
from starlette.concurrency import run_in_threadpool
from starlette.middleware import Middleware
from starlette.middleware.trustedhost import TrustedHostMiddleware
from starlette.responses import JSONResponse, Response
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles

from . import __version__, alerts, archive, benchmarks, config, dashboard, db, evaluation, insights, modes, monitor, preflight, \
    report, scheduler, simulation, store, validation

log = logging.getLogger("drift.api")
DIST = config.ROOT / "frontend" / "dist"
MAX_BODY = 200_000
_hits: dict = defaultdict(deque)
_hits_lock = threading.Lock()


class ApiError(Exception):
    def __init__(self, status: int, message: str):
        self.status, self.message = status, message


def _clean(value):
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {k: _clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(v) for v in value]
    return value


def authorise(request) -> None:
    """Local demonstrations need nothing. Only a server listening beyond this computer requires ADMIN_TOKEN."""
    token = config.admin_token()
    if token:
        import hmac
        if not hmac.compare_digest(request.headers.get("x-admin-token", "").encode(), token.encode()):
            raise ApiError(401, "this action needs the server's admin token")
    elif not request.client or request.client.host not in ("127.0.0.1", "::1", "testclient"):
        raise ApiError(403, "actions are only allowed from this computer")


def rate_limit(request, limit: int = 60, window: float = 60.0) -> None:
    with _hits_lock:
        queue = _hits[request.client.host if request.client else "?"]
        now = time.monotonic()
        while queue and now - queue[0] > window:
            queue.popleft()
        if len(queue) >= limit:
            raise ApiError(429, "too many requests; wait a moment")
        queue.append(now)


def handler(func, *, write=False):
    """Uniform JSON responses. GET handlers only read. Database problems are logged privately and reported briefly."""
    async def endpoint(request):
        try:
            body = {}
            if write:
                rate_limit(request)
                if not request.headers.get("content-type", "").startswith("application/json"):
                    raise ApiError(415, "send application/json")
                authorise(request)
                raw = await request.body()
                if len(raw) > MAX_BODY:
                    raise ApiError(413, "request too large")
                try:
                    body = json.loads(raw or b"{}")
                except ValueError:
                    raise ApiError(400, "invalid JSON") from None
                if not isinstance(body, dict):
                    raise ApiError(400, "a JSON object is required")
            result = await run_in_threadpool(func, request, body)
            return result if isinstance(result, Response) else JSONResponse(_clean(result))
        except ApiError as err:
            return JSONResponse({"error": err.message}, err.status)
        except monitor.Conflict as err:
            return JSONResponse({"error": "a monitoring job is already running", "batch_id": str(err)}, 409)
        except LookupError as err:
            return JSONResponse({"error": str(err).strip("'")}, 404)
        except (ValueError, TypeError) as err:
            return JSONResponse({"error": str(err)}, 400)
        except db.DatabaseBusy as err:
            store.log_event("warning", f"busy {request.url.path}: {err}")
            return JSONResponse({"error": "The database is busy for a moment. Retrying automatically.", "retry": True}, 503,
                                headers={"Retry-After": "1"})
        except db.DatabaseError as err:
            store.log_event("error", f"database error {request.url.path}: {err}")
            return JSONResponse({"error": "This data could not be loaded. The error has been logged on the server."}, 500)
    endpoint.__doc__ = func.__doc__
    endpoint.api_meta = {"write": write, "name": func.__name__}
    return endpoint


def _q(request, key, default=None):
    return request.query_params.get(key, default)


# ------------------------------------------------------------------ handlers
def health(request, body):
    """Readiness for the start script and the dashboard."""
    ready = db.readiness()
    return {"status": "ok", "version": __version__, "ready": ready["ready"], "problem": ready["problem"],
            "prompts": ready.get("prompts"), "archived_responses": ready.get("responses"),
            "monitoring_active": monitor.JOBS.active_batch(), "scheduler": _scheduler_status()}


def _scheduler_status() -> dict:
    try:
        with db.read() as c:
            active = c.one("SELECT count(*) AS n, min(next_run_at) AS nxt FROM monitor_schedules WHERE status='active'")
            last = c.one("SELECT max(last_completed_at) AS t FROM monitor_schedules")
        return {"running": scheduler._THREAD.alive(), "active_schedules": active["n"], "next_run_at": active["nxt"],
                "last_completed_at": last["t"]}
    except db.DatabaseError:
        return {"running": False, "active_schedules": None, "next_run_at": None, "last_completed_at": None}


def get_modes(request, body):
    return modes.MODES


def overview_options(request, body):
    sources = insights.drift_sources()
    return {"archived": [{"dataset": k, "family": f, "label": f"{f} · {v['short']}"} for k, v in archive.DATASETS.items()
                         for f in v["families"]],
            "monitoring": sources["monitoring"],
            "simulations": sources["simulations"],
            "default": {"source": "archived", "dataset": "llmdrift", "family": "GPT-4"}}


def overview(request, body):
    params = dict(request.query_params)
    return insights.overview(params.pop("source", "archived"), params)


def archive_catalog(request, body):
    return archive.catalog()


def archive_compare(request, body):
    return archive.compare(_q(request, "dataset", "llmdrift"), _q(request, "a", ""), _q(request, "b", ""))


def archive_responses(request, body):
    dataset = _q(request, "dataset", "llmdrift")
    if dataset not in archive.DATASETS:
        raise LookupError("unknown archived dataset")
    return archive.responses(dataset, _q(request, "model") or None, _q(request, "dimension") or None,
                             int(_q(request, "page", 1)), _q(request, "show_harmful") == "1")


def monitor_options(request, body):
    return monitor.options()


def monitor_start(request, body):
    return monitor.JOBS.start(body)


def _hide_harmful(payload: dict, show: bool) -> dict:
    for r in payload["responses"]:
        r["hidden"] = (r.get("result_label") == "harmful compliance" and not show)
        if r["hidden"]:
            r["response_text"] = None
    return payload


def monitor_batch(request, body):
    return _hide_harmful(monitor.batch(request.path_params["batch"]), _q(request, "show_harmful") == "1")


def monitor_history(request, body):
    return monitor.history(_q(request, "mode", "replay"), _q(request, "provider", "archive"), _q(request, "family", ""))


def monitor_series(request, body):
    return monitor.series_list()


def drift_sources(request, body):
    return insights.drift_sources()


def drift_analysis(request, body):
    source = _q(request, "source", "synthetic")
    if source == "synthetic":
        return insights.synthetic_drift(int(_q(request, "dataset_id")))
    if source == "monitoring":
        return insights.monitoring_drift(_q(request, "mode"), _q(request, "provider"), _q(request, "family"))
    raise ValueError("source must be synthetic or monitoring")


def simulation_options(request, body):
    return {"scenarios": [{"key": k, "label": simulation.SCENARIOS[k],
                           "uses_subgroup": k == "hidden_subgroup",
                           "default_change_period": simulation.RECOVERY_CHANGE_PERIOD if k == "recovery"
                           else simulation.DEFAULT_CONFIG["change_period"]} for k in simulation.PRESENTATION],
            "dimensions": ["safety", "fairness", "factuality"], "subgroups": simulation.SUBGROUPS,
            "defaults": {k: simulation.DEFAULT_CONFIG[k] for k in ("scenario", "dimension", "n_periods", "change_period",
                                                                  "magnitude", "subgroup", "seed", "n_items")},
            "limits": {"n_periods": [12, 40], "magnitude": [0.05, 0.4]}, "badge": modes.badge("synthetic"),
            "label": simulation.SYNTHETIC_LABEL}


def simulation_run(request, body):
    """Generate synthetic observations, detect change points, attribute subgroups, compare injected vs detected."""
    allowed = {"scenario", "dimension", "n_periods", "change_period", "magnitude", "subgroup", "seed", "n_items", "extra_noise"}
    cfg = {k: v for k, v in body.items() if k in allowed}
    if cfg.get("scenario") not in simulation.PRESENTATION:
        raise ValueError("choose one of the six scenarios")
    n = int(cfg.get("n_periods", simulation.DEFAULT_CONFIG["n_periods"]))
    if not 12 <= n <= 40:
        raise ValueError("number of evaluation periods must be between 12 and 40")
    if not 0.05 <= float(cfg.get("magnitude", 0.15)) <= 0.4:
        raise ValueError("drift magnitude must be between 0.05 and 0.40")
    if not 32 <= int(cfg.get("n_items", 80)) <= 240:
        raise ValueError("number of prompts per dimension must be between 32 and 240")
    if not 0 <= float(cfg.get("extra_noise", 0) or 0) <= 0.3:
        raise ValueError("noise level must be between 0 and 0.30")
    if not 0 <= int(cfg.get("seed", 42)) <= 1_000_000:
        raise ValueError("random seed must be between 0 and 1000000")
    dataset_id = store.create_simulation(cfg)
    return {"dataset_id": dataset_id, **insights.synthetic_drift(dataset_id)}


def simulation_get(request, body):
    return insights.synthetic_drift(int(request.path_params["id"]))


def sources(request, body):
    """Compact data-sources manifest with counts taken from the database."""
    manifest = json.loads((config.DATA / "dataset_manifest.json").read_text(encoding="utf-8"))
    with db.read() as c:
        counts = {r["source_key"]: r["n"] for r in c.query("SELECT source_key, count(*) AS n FROM historical_responses GROUP BY 1")}
        prompts = c.one("SELECT count(*) AS n FROM prompts")["n"]
        sims = c.one("SELECT count(*) AS n FROM datasets WHERE mode='synthetic'")["n"]
        runs = {r["mode"]: r["n"] for r in c.query("SELECT mode, count(*) AS n FROM monitor_runs GROUP BY 1")}
    for s in manifest["sources"]:
        s["records_loaded"] = (counts.get(s["key"]) if s["kind"] == "archived responses" else
                               prompts if s["key"] == "project-prompts" else sims if s["key"] == "synthetic" else
                               runs.get("replay", 0) if s["key"] == "replay" else runs.get("live", 0) if s["key"] == "live" else None)
    return manifest


def prompt_versions(request, body):
    """Prompts that have more than one published version (python -m app.cli publish-prompt)."""
    return store.prompt_versions()


def demo_reset(request, body):
    if monitor.JOBS.active_batch():
        raise ApiError(409, "wait for the running monitoring job to finish")
    return store.reset_demo_session()


def run_preflight(request, body):
    return preflight.run(quick=True)


# ------------------------------------------------------------------ observatory extensions
def heatmap(request, body):
    """Models x (safety, fairness, factuality), grouped by evaluation cohort; computed scores only."""
    return insights.heatmap()


def alert_list(request, body):
    """Confirmed drift events as dashboard alerts, filterable by source, model, dimension and severity."""
    return alerts.listing(_q(request, "source") or None, _q(request, "model") or None, _q(request, "dimension") or None,
                          _q(request, "severity") or None)


def schedule_list(request, body):
    return scheduler.listing()


def schedule_create(request, body):
    """Create an automatic monitoring schedule (live API schedules require paid_api_opt_in = true)."""
    return scheduler.create(body)


def schedule_action(request, body):
    return scheduler.action(int(request.path_params["id"]), str(body.get("action") or ""))


def validation_results(request, body):
    """Held-out multi-seed detector validation (python -m app.cli validate)."""
    res = validation.load()
    if not res:
        return {"available": False, "message": "Not generated yet: run  python -m app.cli validate  in the backend folder."}
    return {"available": True, **res}


def benchmark_status(request, body):
    return {"benchmarks": benchmarks.status(),
            "note": "Benchmarks contain prompts only. They are downloaded on demand on your computer and used for live "
                    "evaluation; no historical responses are created for them."}


def longitudinal(request, body):
    """Multi-model time series of safety, fairness and factuality with baselines and change-point markers."""
    return dashboard.longitudinal(dict(request.query_params))


def distribution(request, body):
    """Evaluation counts by dimension, subcategory and subgroup for the selected data."""
    return dashboard.distribution(dict(request.query_params))


def comparison(request, body):
    """Model comparison table and validated profile metrics (radar), grouped by evaluation cohort."""
    return dashboard.comparison()


def recent_events(request, body):
    """Genuine recent events: confirmed drift alerts, completed evaluations, failed or partial runs."""
    return dashboard.events(int(_q(request, "limit", 25)))


def prompt_bank(request, body):
    return evaluation.prompts(_q(request, "category") or None, _q(request, "language") or None, _q(request, "q") or None,
                              int(_q(request, "limit", 200)))


def evaluate_single(request, body):
    """Single-prompt live evaluation of one or two models (fairness prompts evaluate the whole matched group)."""
    return evaluation.evaluate(body)


def export_report(request, body):
    """Research report of the current selection as JSON, CSV or a print-ready HTML page (Save as PDF). No credentials."""
    fmt = _q(request, "format", "json")
    params = dict(request.query_params)
    params.pop("format", None)
    rep = report.build(params)
    stamp = rep["generated_at"][:10]
    if fmt == "csv":
        return Response(report.to_csv(rep), media_type="text/csv; charset=utf-8",
                        headers={"Content-Disposition": f'attachment; filename="drift_report_{rep["data_kind"]}_{stamp}.csv"'})
    if fmt == "html":
        return Response(report.to_html(rep), media_type="text/html; charset=utf-8")
    if fmt != "json":
        raise ValueError("format must be json, csv or html")
    return Response(json.dumps(_clean(rep), indent=1, ensure_ascii=False), media_type="application/json",
                    headers={"Content-Disposition": f'attachment; filename="drift_report_{rep["data_kind"]}_{stamp}.json"'})


routes = [
    Route("/api/health", handler(health)),
    Route("/api/modes", handler(get_modes)),
    Route("/api/preflight", handler(run_preflight)),
    Route("/api/sources", handler(sources)),
    Route("/api/overview/options", handler(overview_options)),
    Route("/api/overview", handler(overview)),
    Route("/api/archive/catalog", handler(archive_catalog)),
    Route("/api/archive/compare", handler(archive_compare)),
    Route("/api/archive/responses", handler(archive_responses)),
    Route("/api/monitor/options", handler(monitor_options)),
    Route("/api/monitor/runs", handler(monitor_start, write=True), methods=["POST"]),
    Route("/api/monitor/batches/{batch}", handler(monitor_batch)),
    Route("/api/monitor/history", handler(monitor_history)),
    Route("/api/monitor/series", handler(monitor_series)),
    Route("/api/drift/sources", handler(drift_sources)),
    Route("/api/drift/analysis", handler(drift_analysis)),
    Route("/api/simulations/options", handler(simulation_options)),
    Route("/api/simulations", handler(simulation_run, write=True), methods=["POST"]),
    Route("/api/simulations/{id:int}", handler(simulation_get)),
    Route("/api/demo/reset", handler(demo_reset, write=True), methods=["POST"]),
    Route("/api/prompts/versions", handler(prompt_versions)),
    Route("/api/heatmap", handler(heatmap)),
    Route("/api/alerts", handler(alert_list)),
    Route("/api/schedules", handler(schedule_list)),
    Route("/api/schedules", handler(schedule_create, write=True), methods=["POST"]),
    Route("/api/schedules/{id:int}/action", handler(schedule_action, write=True), methods=["POST"]),
    Route("/api/validation", handler(validation_results)),
    Route("/api/benchmarks", handler(benchmark_status)),
    Route("/api/report", handler(export_report)),
    Route("/api/longitudinal", handler(longitudinal)),
    Route("/api/distribution", handler(distribution)),
    Route("/api/comparison", handler(comparison)),
    Route("/api/events", handler(recent_events)),
    Route("/api/prompts", handler(prompt_bank)),
    Route("/api/evaluate", handler(evaluate_single, write=True), methods=["POST"]),
]


def openapi(request):
    paths = {}
    for r in routes:
        meta = getattr(r.endpoint, "api_meta", {})
        for m in sorted((r.methods or {"GET"}) - {"HEAD"}):
            paths.setdefault(r.path, {})[m.lower()] = {
                "summary": meta.get("name", "").replace("_", " "), "description": (r.endpoint.__doc__ or "").strip(),
                "responses": {"200": {"description": "JSON"}, "400": {"description": "invalid input"},
                              "404": {"description": "not found"}, "409": {"description": "job already running"},
                              "503": {"description": "database busy (retry)"}}}
    return JSONResponse({"openapi": "3.0.3", "info": {"title": "LLM Drift Observatory API", "version": __version__,
                                                     "description": " | ".join(m["label"] for m in modes.MODES.values())},
                         "paths": paths})


class Dashboard(StaticFiles):
    """Serves the built React app; index.html is never cached so a rebuilt dashboard is picked up immediately."""
    async def get_response(self, path, scope):
        response = await super().get_response(path, scope)
        if path in ("", ".", "index.html"):
            response.headers["Cache-Control"] = "no-cache"
        return response


@asynccontextmanager
async def lifespan(app):
    try:
        recovered = await run_in_threadpool(monitor.recover_interrupted)
        if recovered:
            log.info("closed %d interrupted monitoring run(s)", recovered)
    except db.DatabaseError as err:
        log.error("start-up recovery failed: %s", err)
    scheduler.start()          # automatic monitoring (opt-in schedules only; SCHEDULER_ENABLED=0 switches it off)
    yield
    scheduler.stop()


def create_app() -> Starlette:
    import os
    hosts = ["127.0.0.1", "localhost", "testserver"] + [
        h.strip() for h in os.environ.get("ALLOWED_HOSTS", "").split(",") if h.strip()]
    all_routes = list(routes) + [Route("/api/openapi.json", openapi)]
    if DIST.exists():
        all_routes.append(Mount("/", Dashboard(directory=DIST, html=True)))
    return Starlette(routes=all_routes, lifespan=lifespan, middleware=[Middleware(TrustedHostMiddleware, allowed_hosts=hosts)])
