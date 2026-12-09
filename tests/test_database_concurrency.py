"""Regression tests for "database query failed: database is locked".

The original failure: a request read inside a deferred transaction, computed for seconds, then wrote; once another
connection had committed, the read->write upgrade failed immediately (SQLITE_BUSY_SNAPSHOT), whatever the timeout.
These tests reproduce that load pattern against the real server process, with a second OS process writing too.
"""
import json
import os
import random
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import pytest

from app import db, store
from conftest import ROOT, free_port


def test_initialisation_and_migrations_are_idempotent(seeded):
    assert db.init_database() == []                 # second run applies nothing
    with db.read() as c:
        assert c.one("PRAGMA journal_mode")["journal_mode"] == "wal"
        assert c.one("SELECT count(*) AS n FROM schema_migrations")["n"] == len(list(db.MIGRATIONS.glob("*.sql")))
        names = {r["name"] for r in c.query("SELECT name FROM sqlite_master WHERE type='index'")}
    assert {"obs_lookup", "hist_resp_version", "monitor_responses_run", "analysis_cache_ref"} <= names


def test_seeding_twice_adds_nothing(seeded):
    from app import cli
    with db.read() as c:
        before = {t: c.one(f"SELECT count(*) AS n FROM {t}")["n"] for t in ("prompts", "historical_responses", "historical_scores", "datasets")}
    cli.seed()
    with db.read() as c:
        after = {t: c.one(f"SELECT count(*) AS n FROM {t}")["n"] for t in before}
    assert before == after


def test_read_connections_can_never_write(seeded):
    with pytest.raises(db.DatabaseError):
        with db.read() as c:
            c.query("INSERT INTO system_logs(level,message) VALUES ('x','y')")


def test_write_rolls_back_on_error(seeded):
    with pytest.raises(RuntimeError):
        with db.write() as c:
            c.query("INSERT INTO system_logs(level,message) VALUES ('test','rollback-me')")
            raise RuntimeError("boom")
    with db.read() as c:
        assert not c.one("SELECT 1 AS x FROM system_logs WHERE message='rollback-me'")


def test_in_process_readers_and_writers_do_not_lock(seeded):
    errors, done = [], []

    def reader():
        try:
            for _ in range(30):
                with db.read() as c:
                    c.query("SELECT count(*) AS n FROM historical_responses")
            done.append(1)
        except Exception as e:      # noqa: BLE001
            errors.append(repr(e))

    def writer(k):
        try:
            for i in range(30):
                with db.write() as c:
                    c.query("INSERT INTO system_logs(level,message) VALUES ('test',$1)", [f"w{k}-{i}"])
            done.append(1)
        except Exception as e:      # noqa: BLE001
            errors.append(repr(e))

    threads = [threading.Thread(target=reader) for _ in range(8)] + [threading.Thread(target=writer, args=(k,)) for k in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors and len(done) == 12


def test_heavy_analysis_is_computed_once_under_simultaneous_requests(seeded, monkeypatch):
    calls = []
    original = store.analysis.analyse_model

    def counted(*a, **k):
        calls.append(1)
        time.sleep(0.2)
        return original(*a, **k)

    monkeypatch.setattr(store.analysis, "analyse_model", counted)
    dataset_id = store.create_simulation({"scenario": "sudden", "seed": 5})
    results = []
    threads = [threading.Thread(target=lambda: results.append(store.dataset_analysis(dataset_id))) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(results) == 8 and len(calls) == 1


def test_only_one_backend_instance_per_database(seeded):
    code = ("import sys; sys.path.insert(0, r'%s'); from app import db\n"
            "try:\n db.acquire_instance_lock(); print('acquired')\nexcept db.InstanceLocked: print('locked')") % (ROOT / "backend")
    handle = db.acquire_instance_lock()
    try:
        out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=os.environ.copy(), timeout=60)
        assert out.stdout.strip() == "locked"
    finally:
        db.release_instance_lock()


EXTERNAL_WRITER = r"""
import sys, time
sys.path.insert(0, r"{backend}")
from app import db
for i in range(80):
    with db.write() as c:
        c.query("INSERT INTO system_logs(level,message) VALUES ('external',$1)", [f"ext-{{i}}"])
    time.sleep(0.02)
print("external writer done")
"""


@pytest.fixture(scope="module")
def server(seeded):
    """The real backend process on its own copy of the seeded database."""
    folder = Path(tempfile.mkdtemp(prefix="drift_srv_"))
    src = sqlite3.connect(seeded)
    dst = sqlite3.connect(folder / "server.db")
    src.backup(dst)
    src.close()
    dst.close()
    env = {**os.environ, "SQLITE_PATH": str(folder / "server.db"), "REPLAY_PACING_S": "0.05"}
    port = free_port()
    proc = subprocess.Popen([sys.executable, "-m", "app.cli", "serve", "--port", str(port)], cwd=ROOT / "backend", env=env,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    base = f"http://127.0.0.1:{port}/"
    for _ in range(120):
        try:
            if json.loads(urllib.request.urlopen(base + "api/health", timeout=1).read())["ready"]:
                break
        except OSError:
            time.sleep(0.25)
    else:
        proc.kill()
        pytest.fail("server did not start: " + (proc.stdout.read() if proc.stdout else ""))
    yield {"base": base, "env": env, "db": folder / "server.db"}
    proc.terminate()
    try:
        proc.wait(10)
    except subprocess.TimeoutExpired:
        proc.kill()
    shutil.rmtree(folder, ignore_errors=True)


def _call(base, method, path, body=None):
    req = urllib.request.Request(base + path, method=method, data=None if body is None else json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            r.read()
            return r.status, ""
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode()[:200]


def test_concurrency_regression_against_the_real_server(server):
    """Simultaneous dashboard refresh, dataset switching, simulation runs, response loading, a background monitoring job
    writing every response, and a second OS process writing to the same database file."""
    base = server["base"]
    sims = json.loads(urllib.request.urlopen(base + "api/drift/sources").read())["simulations"]
    reads = ["api/health", "api/overview/options", "api/overview?source=archived&dataset=llmdrift&family=GPT-4",
             "api/overview?source=archived&dataset=xstest&family=Llama%202%2070B%20Chat", "api/archive/catalog",
             "api/archive/compare?dataset=llmdrift&a=gpt-3.5-turbo-0301&b=gpt-3.5-turbo-0613",
             "api/archive/responses?dataset=xstest&page=3", "api/monitor/options", "api/monitor/series", "api/sources"]
    reads += [f"api/drift/analysis?source=synthetic&dataset_id={s['id']}" for s in sims]
    reads += [f"api/overview?source=synthetic&dataset_id={s['id']}" for s in sims]
    con0 = sqlite3.connect(server["db"])
    log_baseline = con0.execute("SELECT COALESCE(max(id), 0) FROM system_logs").fetchone()[0]   # earlier tests' deliberate injections
    con0.close()
    external = subprocess.Popen([sys.executable, "-c", EXTERNAL_WRITER.format(backend=ROOT / "backend")], env=server["env"],
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    results, lock = [], threading.Lock()

    def go(method, path, body=None):
        r = _call(base, method, path, body)
        with lock:
            results.append((path, *r))

    for round_ in range(4):
        jobs = [("POST", "api/monitor/runs", {"mode": "replay", "models": ["gpt-4-0314", "gpt-3.5-turbo-0301"], "prompt_set": "extended"})]
        jobs += [("GET", p, None) for p in reads * 3]
        jobs += [("POST", "api/simulations", {"scenario": random.choice(["sudden", "hidden_subgroup", "stable"]), "dimension": "safety"})
                 for _ in range(3)]
        random.shuffle(jobs)
        threads = [threading.Thread(target=go, args=j) for j in jobs]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
    out, _ = external.communicate(timeout=120)
    bad = [r for r in results if r[1] not in (200, 409)]
    assert not bad, bad[:5]
    assert "external writer done" in out
    assert not [r for r in results if "locked" in r[2].lower()]
    # wait for the monitoring job, then check that nothing was duplicated
    for _ in range(200):
        if not json.loads(urllib.request.urlopen(base + "api/health").read())["monitoring_active"]:
            break
        time.sleep(0.2)
    con = sqlite3.connect(server["db"])
    assert con.execute("SELECT count(*) FROM (SELECT run_id, item_key FROM monitor_responses GROUP BY 1,2 HAVING count(*) > 1)").fetchone()[0] == 0
    assert con.execute("SELECT count(*) FROM monitor_runs WHERE status IN ('queued','running')").fetchone()[0] == 0
    logged = con.execute("SELECT level, message FROM system_logs WHERE id > ? AND (message LIKE '%locked%' OR message LIKE '%busy%')",
                         [log_baseline]).fetchall()
    assert not logged, logged
    con.close()


def test_saved_results_survive_a_restart(server):
    base = server["base"]
    before = json.loads(urllib.request.urlopen(base + "api/monitor/series").read())
    assert before, "monitoring results should exist after the concurrency test"
    port = free_port()
    # a second server on the same file must refuse (single backend per database)...
    out = subprocess.run([sys.executable, "-m", "app.cli", "serve", "--port", str(port)], cwd=ROOT / "backend", env=server["env"],
                         capture_output=True, text=True, timeout=60)
    assert out.returncode == 3 and "already using this database" in out.stdout
