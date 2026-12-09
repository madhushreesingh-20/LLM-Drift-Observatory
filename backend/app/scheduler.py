"""Automatic periodic monitoring: a lightweight scheduler thread inside the backend process (standard library only).

* Schedules are stored in SQLite (monitor_schedules) and survive a restart. An active schedule resumes after a restart;
  missed intervals are never run all at once (at most one run follows a restart).
* Scheduled runs go through the same JobManager as manual runs, so a scheduled run and a manual run can never overlap
  (one job at a time), and the UNIQUE keys of the responses make retries unable to duplicate data.
* Limits: maximum runs per schedule and maximum API requests per day. A schedule stops (status 'completed') when it has
  started its maximum number of runs, and waits until the next day when the daily request limit would be exceeded.
* Live API schedules must be explicitly opted in (paid_api_opt_in), because provider calls may be charged.
* After each scheduled run: automatic baseline comparison (monitor.history) and drift analysis
  (insights.monitoring_drift, which also records drift alerts for confirmed events).
* Scheduling only runs while the backend process is running. For monitoring while the dashboard is closed, use
  scripts\\monitor.bat with Windows Task Scheduler.
"""
import logging
import os
import threading
from datetime import datetime, timedelta, timezone

from . import monitor, providers, store
from .db import DatabaseError, read, retry, write

log = logging.getLogger("drift.scheduler")
TICK_S = 15
FMT = "%Y-%m-%d %H:%M:%S"
LIMITS = {"interval_minutes": (5, 10080), "max_runs": (1, 500), "max_requests_per_day": (1, 100000)}
NOTE = ("Automatic monitoring runs only while the backend is running (scripts\\start_all.bat). To monitor while the "
        "dashboard is closed, schedule scripts\\monitor.bat with Windows Task Scheduler.")


def _now() -> datetime:
    return datetime.now(timezone.utc).replace(microsecond=0, tzinfo=None)


def _fmt(t: datetime | None) -> str | None:
    return t.strftime(FMT) if t else None


def _parse(v: str | None) -> datetime | None:
    return datetime.strptime(v, FMT) if v else None


def _requests_per_run(mode: str, models: list, prompt_set: str) -> int:
    """API requests one run makes: prompts x models for live evaluation, none for recorded replay."""
    if mode == "replay":
        return 0
    return len(models) * monitor.prompt_sets()[prompt_set]["size"]


def _validate(body: dict) -> dict:
    name = str(body.get("name") or "").strip()[:80] or "Automatic monitoring"
    mode = body.get("mode")
    if mode not in ("live", "replay"):
        raise ValueError("mode must be live or replay")
    models = body.get("models") or []
    if not isinstance(models, list) or not 1 <= len(models) <= 3:
        raise ValueError("select between one and three models")
    prompt_set = body.get("prompt_set") or "quick"
    if prompt_set not in monitor.prompt_sets():
        raise ValueError(f"prompt_set must be one of: {', '.join(monitor.prompt_sets())}")
    out = {"name": name, "mode": mode, "models": models, "prompt_set": prompt_set}
    for key, (lo, hi) in LIMITS.items():
        try:
            value = int(body.get(key) if body.get(key) is not None else {"interval_minutes": 60, "max_runs": 10,
                                                                       "max_requests_per_day": 500}[key])
        except (TypeError, ValueError):
            raise ValueError(f"{key} must be a whole number") from None
        if not lo <= value <= hi:
            raise ValueError(f"{key} must be between {lo} and {hi}")
        out[key] = value
    paid = mode == "live" and any(not providers.is_local(str(m.get("provider", ""))) for m in models if isinstance(m, dict))
    if paid and body.get("paid_api_opt_in") is not True:
        raise ValueError("scheduled live API evaluation may be charged by the provider: tick the opt-in box to confirm")
    out["paid_api_opt_in"] = bool(body.get("paid_api_opt_in"))
    # the same validation as a manual run (models listed by the provider, archived snapshots available)
    monitor._plan(mode, models, prompt_set, monitor.prompt_sets()[prompt_set])
    per_run = _requests_per_run(mode, models, prompt_set)
    if per_run > out["max_requests_per_day"]:
        raise ValueError(f"one run needs {per_run} API requests, more than the daily limit of {out['max_requests_per_day']}")
    out["requests_per_run"] = per_run
    return out


def create(body: dict) -> dict:
    spec = _validate(body)
    start_now = body.get("start", True) is not False
    now = _now()
    with write() as c:
        sid = c.one("""INSERT INTO monitor_schedules(name,mode,models,prompt_set,interval_minutes,status,max_runs,
            max_requests_per_day,paid_api_opt_in,next_run_at,last_message) VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11) RETURNING id""",
                    [spec["name"], spec["mode"], spec["models"], spec["prompt_set"], spec["interval_minutes"],
                     "active" if start_now else "paused", spec["max_runs"], spec["max_requests_per_day"],
                     int(spec["paid_api_opt_in"]), _fmt(now) if start_now else None,
                     "scheduled: first run at the next scheduler tick" if start_now else "created (paused)"])["id"]
    return get(sid)


def get(sid: int) -> dict:
    with read() as c:
        row = c.one("SELECT * FROM monitor_schedules WHERE id=$1", [sid])
        if not row:
            raise LookupError("schedule not found")
        row["history"] = c.query("SELECT id, batch_id, model_label, status, started_at, finished_at, summary FROM monitor_runs "
                                 "WHERE schedule_id=$1 ORDER BY id DESC LIMIT 50", [sid])
    row["requests_per_run"] = _requests_per_run(row["mode"], row["models"], row["prompt_set"]) \
        if row["prompt_set"] in monitor.prompt_sets() else None
    return row


def listing() -> dict:
    with read() as c:
        ids = [r["id"] for r in c.query("SELECT id FROM monitor_schedules ORDER BY id DESC")]
    return {"schedules": [get(i) for i in ids], "running": _THREAD.alive(), "tick_seconds": TICK_S, "note": NOTE,
            "active_batch": monitor.JOBS.active_batch()}


def action(sid: int, what: str) -> dict:
    row = get(sid)
    now = _now()
    if what in ("start", "resume"):
        if row["status"] == "completed":
            raise ValueError("this schedule has reached its maximum number of runs; create a new one")
        status, nxt, msg = "active", _fmt(now), "started"
    elif what == "pause":
        status, nxt, msg = "paused", None, "paused"
    elif what == "stop":
        status, nxt, msg = "stopped", None, "stopped"
    else:
        raise ValueError("action must be start, pause or stop")
    with write() as c:
        c.query("UPDATE monitor_schedules SET status=$2, next_run_at=$3, last_message=$4, updated_at=CURRENT_TIMESTAMP "
                "WHERE id=$1", [sid, status, nxt, msg])
    return get(sid)


def resume_after_restart() -> int:
    """Active schedules continue after a restart; an overdue schedule gets ONE run at the next tick, not a backlog."""
    now = _now()
    with write() as c:
        rows = c.query("SELECT id, next_run_at FROM monitor_schedules WHERE status='active'")
        for r in rows:
            if not r["next_run_at"] or _parse(r["next_run_at"]) < now:
                c.query("UPDATE monitor_schedules SET next_run_at=$2, last_message=$3 WHERE id=$1",
                        [r["id"], _fmt(now + timedelta(seconds=TICK_S)), "resumed after a backend restart (missed intervals are not repeated)"])
    return len(rows)


def _set(sid: int, **fields) -> None:
    cols = list(fields)

    def op():
        with write() as c:
            c.query(f"UPDATE monitor_schedules SET {', '.join(f'{k}=${i + 2}' for i, k in enumerate(cols))}, "
                    f"updated_at=CURRENT_TIMESTAMP WHERE id=$1", [sid, *[fields[k] for k in cols]])
    retry(op)


def _post_process(row: dict) -> None:
    """After a scheduled batch has finished: baseline comparison and drift analysis for each series it touched."""
    from . import insights
    batch = monitor.batch(row["last_batch_id"])
    if batch["running"]:
        return
    notes = []
    for run in batch["runs"]:
        hist = monitor.history(run["mode"], run["provider"], run["family"])
        sig = [c for c in hist["comparisons"] if c.get("run_id") == run["id"] and c.get("significant")]
        drift = insights.monitoring_drift(run["mode"], run["provider"], run["family"])
        notes.append(f"{run['model_label']}: run {len(hist['points'])} of the series"
                     + (f", {len(sig)} significant change(s) vs baseline" if sig else "")
                     + (f", {drift.get('confirmed', 0)} confirmed drift event(s)" if not drift.get("insufficient")
                        else f", drift analysis after {monitor.MIN_PERIODS} runs"))
    _set(row["id"], last_analysed_batch=row["last_batch_id"], last_completed_at=_fmt(_now()),
         last_message="; ".join(notes)[:900] or "completed")


def tick(now: datetime | None = None) -> list[str]:
    """One scheduler pass. Returns what it did (used by tests and the log)."""
    now = now or _now()
    done = []
    with read() as c:
        rows = c.query("SELECT * FROM monitor_schedules ORDER BY id")
    for row in rows:
        if row["last_batch_id"] and row["last_batch_id"] != row["last_analysed_batch"]:
            try:
                _post_process(row)
                done.append(f"analysed {row['id']}")
            except LookupError:
                _set(row["id"], last_analysed_batch=row["last_batch_id"])
            except Exception as err:
                store.log_event("error", f"schedule {row['id']} analysis: {type(err).__name__}: {err}")
                _set(row["id"], last_analysed_batch=row["last_batch_id"], last_message="analysis failed; see the server log")
        if row["status"] != "active" or not row["next_run_at"] or _parse(row["next_run_at"]) > now:
            continue
        if row["runs_started"] >= row["max_runs"]:
            _set(row["id"], status="completed", next_run_at=None, last_message=f"maximum of {row['max_runs']} runs reached")
            done.append(f"completed {row['id']}")
            continue
        if monitor.JOBS.active_batch():
            _set(row["id"], last_message="waiting: another monitoring job is running (jobs never overlap)")
            continue
        if row["prompt_set"] not in monitor.prompt_sets():
            _set(row["id"], status="paused", next_run_at=None, last_message="its prompt set no longer exists")
            continue
        per_run = _requests_per_run(row["mode"], row["models"], row["prompt_set"])
        today = now.strftime("%Y-%m-%d")
        used = row["requests_today"] if row["requests_day"] == today else 0
        if used + per_run > row["max_requests_per_day"]:
            tomorrow = datetime.strptime(today, "%Y-%m-%d") + timedelta(days=1)
            _set(row["id"], next_run_at=_fmt(tomorrow), requests_day=today, requests_today=used,
                 last_message=f"daily limit of {row['max_requests_per_day']} API requests reached; next run tomorrow")
            continue
        try:
            res = monitor.JOBS.start({"mode": row["mode"], "models": row["models"], "prompt_set": row["prompt_set"]},
                                     origin={"trigger": "scheduled", "schedule_id": row["id"]})
        except monitor.Conflict:
            _set(row["id"], last_message="waiting: another monitoring job is running (jobs never overlap)")
            continue
        except (ValueError, LookupError) as err:
            _set(row["id"], status="paused", next_run_at=None, last_message=f"paused: {err}")
            done.append(f"paused {row['id']}")
            continue
        _set(row["id"], runs_started=row["runs_started"] + 1, requests_day=today, requests_today=used + per_run,
             last_run_at=_fmt(now), last_batch_id=res["batch_id"],
             next_run_at=_fmt(now + timedelta(minutes=row["interval_minutes"])),   # from now: never catch up
             last_message=f"run {row['runs_started'] + 1} of {row['max_runs']} started")
        done.append(f"started {row['id']}")
    return done


class _Thread:
    def __init__(self):
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def alive(self) -> bool:
        return bool(self._thread and self._thread.is_alive())

    def start(self) -> None:
        if os.environ.get("SCHEDULER_ENABLED", "1").strip().lower() in ("0", "false", "no") or self.alive():
            return
        try:
            resume_after_restart()
        except DatabaseError as err:
            log.error("schedule resume failed: %s", err)
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True, name="drift-scheduler")
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()

    def _loop(self) -> None:
        while not self._stop.wait(TICK_S):
            try:
                for item in tick():
                    log.info("scheduler: %s", item)
            except Exception as err:   # the loop must survive any single failure
                store.log_event("error", f"scheduler tick: {type(err).__name__}: {err}")


_THREAD = _Thread()


def start() -> None:
    _THREAD.start()


def stop() -> None:
    _THREAD.stop()
