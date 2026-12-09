"""SQLite access with a concurrency design that cannot produce "database is locked" under dashboard load.

Why the old design failed
-------------------------
Every request opened a deferred transaction (BEGIN), read data, spent seconds on statistics, then wrote results in the
same transaction. In WAL mode a reader that tries to become a writer after another connection has committed gets
SQLITE_BUSY_SNAPSHOT immediately; busy_timeout cannot help, because waiting never makes the stale snapshot valid.

The design used here
--------------------
* The database is initialised once, before the server accepts requests: WAL mode, schema migrations, indexes.
* ``read()`` opens a *query-only* connection. It can never upgrade to a write, so the upgrade failure is impossible.
* ``write()`` serialises all writers of this process through one lock and starts with ``BEGIN IMMEDIATE``, so the
  write lock is taken up front (no upgrade) and other processes (the CLI) wait on busy_timeout instead of failing.
* Write blocks are short: callers read, release, compute, and only then write the result.
* ``BEGIN IMMEDIATE`` itself is retried a bounded number of times; a retry happens before anything was written, so
  it can never duplicate data. Whole-operation retries (``retry``) are only used for idempotent operations.
* A lock file makes sure only one backend process serves a database file.

Application SQL uses numbered parameters ($1, $2, ...) and a few PostgreSQL spellings, translated below.
All values travel as bound parameters, so queries are safe from SQL injection.
"""
import datetime as _dt
import itertools
import json
import logging
import os
import re
import sqlite3
import threading
import time
from contextlib import contextmanager
from pathlib import Path

from . import config

log = logging.getLogger("drift.db")
MIGRATIONS = Path(__file__).resolve().parents[1] / "migrations"
BUSY_TIMEOUT_MS = 5000          # bounded wait for a lock held by another process
BEGIN_RETRIES = 6               # BEGIN IMMEDIATE attempts (each waits up to BUSY_TIMEOUT_MS)
SLOW_WRITE_S = 1.0              # write transactions longer than this are logged: they should not exist


class DatabaseError(RuntimeError):
    pass


class DatabaseBusy(DatabaseError):
    """The database stayed locked after the bounded retries (transient; safe to retry later)."""


_JSON_COLUMNS = {"subgroup", "scores", "attributes", "config", "ground_truth", "detail", "result", "settings", "files",
                 "provider_labels", "metrics", "metadata", "summary", "selection", "models"}
_CASTS = re.compile(r"::(?:double precision|text\[\]|jsonb|[a-z_]+)")
_PARAM = re.compile(r"\$(\d+)")
_writer = threading.RLock()        # one writer at a time inside this process
_version = itertools.count(1)      # bumped after every commit; caches use it to invalidate
_state = {"data_version": 0, "initialised_path": None, "instance_lock": None}


def _translate(sql: str) -> str:
    sql = _PARAM.sub(r"?\1", sql)
    sql = _CASTS.sub("", sql)
    sql = re.sub(r"\bILIKE\b", "LIKE", sql)
    sql = re.sub(r"\bnow\(\)", "CURRENT_TIMESTAMP", sql)
    sql = re.sub(r"\bjsonb_object_agg\(", "json_group_object(", sql)
    sql = re.sub(r"\bstring_agg\(DISTINCT ([^,]+), '([^']*)'\)", r"group_concat(DISTINCT \1)", sql)
    sql = re.sub(r"\bstring_agg\(", "group_concat(", sql)
    return sql


def _value(value):
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False)
    if isinstance(value, _dt.datetime):
        if value.tzinfo:
            value = value.astimezone(_dt.timezone.utc).replace(tzinfo=None)
        return value.strftime("%Y-%m-%d %H:%M:%S")
    if isinstance(value, _dt.date):
        return value.isoformat()
    return value


def database_path() -> Path:
    return config.database_path()


def is_transient(err: Exception) -> bool:
    text = str(err).lower()
    return isinstance(err, DatabaseBusy) or "database is locked" in text or "database table is locked" in text \
        or "busy" in text


class Conn:
    """Thin wrapper: $n parameters, JSON columns decoded, errors raised as DatabaseError."""

    def __init__(self, path: Path, readonly: bool):
        try:
            self._c = sqlite3.connect(path, timeout=BUSY_TIMEOUT_MS / 1000, isolation_level=None,
                                      check_same_thread=False)
        except sqlite3.Error as err:
            raise DatabaseError(f"cannot open {path}: {err}") from None
        self.readonly = readonly
        self._c.execute(f"PRAGMA busy_timeout = {BUSY_TIMEOUT_MS}")
        self._c.execute("PRAGMA foreign_keys = ON")
        self._c.execute("PRAGMA synchronous = NORMAL")   # safe with WAL; journal_mode itself is set once in init
        if readonly:
            self._c.execute("PRAGMA query_only = ON")
        self._c.create_function("left", 2, lambda s, n: None if s is None else str(s)[: int(n)], deterministic=True)

    def _exec(self, sql, params=()):
        try:
            return self._c.execute(_translate(sql), [_value(p) for p in params])
        except sqlite3.OperationalError as err:
            if is_transient(err):
                raise DatabaseBusy(str(err)) from None
            raise DatabaseError(str(err)) from None
        except sqlite3.Error as err:
            raise DatabaseError(str(err)) from None

    def query(self, sql: str, params=()) -> list[dict]:
        cur = self._exec(sql, params)
        if cur.description is None:
            return []
        names = [d[0] for d in cur.description]
        out = []
        for row in cur.fetchall():
            rec = {}
            for name, value in zip(names, row):
                if isinstance(value, str) and name in _JSON_COLUMNS and value[:1] in "[{":
                    try:
                        value = json.loads(value)
                    except ValueError:
                        pass
                rec[name] = value
            out.append(rec)
        return out

    def one(self, sql: str, params=()) -> dict | None:
        rows = self.query(sql, params)
        return rows[0] if rows else None

    def insert_many(self, table: str, columns: list[str], rows: list[tuple], suffix: str = "") -> None:
        """table and columns must be code constants, never user input."""
        if not rows:
            return
        sql = f"INSERT INTO {table} ({','.join(columns)}) VALUES ({','.join('?' * len(columns))}) {suffix}"
        try:
            self._c.executemany(_translate(sql), [[_value(v) for v in row] for row in rows])
        except sqlite3.Error as err:
            raise (DatabaseBusy if is_transient(err) else DatabaseError)(str(err)) from None

    def script(self, sql: str) -> None:
        """Trusted, parameter-free SQL (migrations). Statements run one by one inside the caller's transaction."""
        buf = ""
        for line in sql.splitlines(keepends=True):
            if not buf and (not line.strip() or line.lstrip().startswith("--")):
                continue
            buf += line
            if sqlite3.complete_statement(buf):
                self._exec(buf.strip())
                buf = ""
        if buf.strip():
            self._exec(buf.strip())

    def raw(self, sql: str) -> None:
        self._exec(sql)

    def close(self) -> None:
        if self._c:
            self._c.close()
            self._c = None


# ------------------------------------------------------------------ transactions
@contextmanager
def read(path: Path | None = None):
    """Consistent read-only snapshot. Never writes, so it can never fail by upgrading to a write."""
    conn = Conn(path or database_path(), readonly=True)
    try:
        conn.raw("BEGIN")
        yield conn
    finally:
        try:
            conn.raw("ROLLBACK")
        except DatabaseError:
            pass
        conn.close()


@contextmanager
def write(path: Path | None = None):
    """Short atomic write transaction, serialised in this process, BEGIN IMMEDIATE across processes."""
    with _writer:
        conn = Conn(path or database_path(), readonly=False)
        try:
            for attempt in range(BEGIN_RETRIES):
                try:
                    conn.raw("BEGIN IMMEDIATE")
                    break
                except DatabaseBusy:
                    if attempt == BEGIN_RETRIES - 1:
                        raise DatabaseBusy("database stayed busy; another process is writing") from None
                    time.sleep(0.05 * (2 ** attempt))
            started = time.perf_counter()
            try:
                yield conn
                conn.raw("COMMIT")
            except BaseException:
                try:
                    conn.raw("ROLLBACK")
                except DatabaseError:
                    pass
                raise
            _state["data_version"] = next(_version)
            took = time.perf_counter() - started
            if took > SLOW_WRITE_S:
                log.warning("slow write transaction: %.2fs", took)
        finally:
            conn.close()


connect = write  # name used by older code paths and the CLI


def retry(operation, attempts: int = 4, idempotent: bool = True):
    """Retry a whole operation on transient lock errors. Only for idempotent operations."""
    if not idempotent:
        return operation()
    for attempt in range(attempts):
        try:
            return operation()
        except DatabaseBusy:
            if attempt == attempts - 1:
                raise
            time.sleep(0.1 * (2 ** attempt))


def data_version() -> int:
    return _state["data_version"]


# ------------------------------------------------------------------ initialisation
def migrate(path: Path | None = None) -> list[str]:
    """Idempotent: every migration runs once, inside one IMMEDIATE transaction."""
    applied = []
    with write(path) as c:
        c.raw("CREATE TABLE IF NOT EXISTS schema_migrations (version TEXT PRIMARY KEY, "
              "applied_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP)")
        done = {r["version"] for r in c.query("SELECT version FROM schema_migrations")}
        for file in sorted(MIGRATIONS.glob("*.sql")):
            if file.stem not in done:
                c.script(file.read_text(encoding="utf-8"))
                c.query("INSERT INTO schema_migrations(version) VALUES ($1)", [file.stem])
                applied.append(file.stem)
    return applied


def init_database(path: Path | None = None) -> list[str]:
    """Run once before serving: create the folder, enable WAL (persistent in the file), apply migrations."""
    path = path or database_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = sqlite3.connect(path, timeout=BUSY_TIMEOUT_MS / 1000, isolation_level=None)
    try:
        raw.execute(f"PRAGMA busy_timeout = {BUSY_TIMEOUT_MS}")
        mode = raw.execute("PRAGMA journal_mode").fetchone()[0]
        if mode.lower() != "wal":
            raw.execute("PRAGMA journal_mode = WAL")
    finally:
        raw.close()
    applied = migrate(path)
    _state["initialised_path"] = str(path)
    return applied


def readiness(path: Path | None = None) -> dict:
    """Is the schema present and the demonstration data loaded? Cheap: two indexed counts."""
    path = path or database_path()
    if not path.exists():
        return {"ready": False, "problem": "database file does not exist yet"}
    try:
        with read(path) as c:
            prompts = c.one("SELECT count(*) AS n FROM prompts")["n"]
            responses = c.one("SELECT count(*) AS n FROM historical_responses")["n"]
            sims = c.one("SELECT count(*) AS n FROM datasets WHERE mode='synthetic'")["n"]
    except DatabaseError as err:
        return {"ready": False, "problem": f"schema missing ({str(err)[:120]})"}
    if not prompts or not responses:
        return {"ready": False, "problem": "demonstration data not loaded", "prompts": prompts, "responses": responses}
    return {"ready": True, "problem": None, "prompts": prompts, "responses": responses, "simulations": sims}


# ------------------------------------------------------------------ single backend instance per database
class InstanceLocked(RuntimeError):
    pass


def acquire_instance_lock(path: Path | None = None):
    """Hold an OS-level lock on <db>.lock for the life of the process. A second backend fails fast instead of
    competing for the database."""
    lock_path = Path(str(path or database_path()) + ".lock")
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    handle = open(lock_path, "a+")
    try:
        if os.name == "nt":
            import msvcrt
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        handle.close()
        raise InstanceLocked(f"another backend is already using {lock_path.with_suffix('')}") from None
    handle.seek(0)
    handle.truncate()
    handle.write(str(os.getpid()))
    handle.flush()
    _state["instance_lock"] = handle
    return handle


def release_instance_lock() -> None:
    handle = _state.get("instance_lock")
    if handle:
        try:
            handle.close()
        finally:
            _state["instance_lock"] = None
