"""API, Mode A (archive), Mode B (live + replay) and the honesty rules of the dashboard."""
import json
import os

import pytest

from app import archive, db, historical, modes, monitor, providers


# ------------------------------------------------------------------ API surface
GETS = ["api/health", "api/modes", "api/overview/options", "api/overview?source=archived&dataset=llmdrift&family=GPT-4",
        "api/overview?source=archived&dataset=xstest&family=Mistral%207B%20Instruct", "api/archive/catalog",
        "api/archive/compare?dataset=llmdrift&a=gpt-4-0314&b=gpt-4-0613", "api/archive/responses?dataset=halueval",
        "api/monitor/options", "api/monitor/series", "api/drift/sources", "api/simulations/options", "api/sources",
        "api/preflight", "api/openapi.json"]


@pytest.mark.parametrize("path", GETS)
def test_every_read_endpoint_answers(client, path):
    r = client.get("/" + path)
    assert r.status_code == 200, r.text


def test_dashboard_is_served_from_the_same_url(client):
    r = client.get("/")
    assert r.status_code == 200 and "<div id=\"root\">" in r.text and r.headers.get("cache-control") == "no-cache"


def test_mode_definitions_come_from_one_place(client):
    m = client.get("/api/modes").json()
    assert [m[k]["label"] for k in "ABC"] == ["Mode A · Archived Audit", "Mode B · Live Monitoring", "Mode C · Drift Simulation"]
    assert set(m["B"]["options"]) == {"live", "replay"}
    assert modes.badge("replay") == {"mode": "B", "kind": "replay", "label": "Recorded Replay"}
    assert modes.badge("synthetic")["mode"] == "C"


def test_errors_are_short_and_never_expose_sql(client, monkeypatch):
    def broken(*a, **k):
        raise db.DatabaseError("no such column: secret_internal_name in SELECT ...")
    monkeypatch.setattr(archive, "catalog", broken)
    r = client.get("/api/archive/catalog")
    assert r.status_code == 500 and "SELECT" not in r.text and "secret_internal_name" not in r.text
    monkeypatch.setattr(archive, "catalog", lambda: (_ for _ in ()).throw(db.DatabaseBusy("database is locked")))
    r = client.get("/api/archive/catalog")
    assert r.status_code == 503 and r.json()["retry"] is True and "locked" not in r.text


def test_writes_require_json_and_validate_input(client):
    assert client.post("/api/simulations", content="scenario=sudden", headers={"Content-Type": "text/plain"}).status_code == 415
    assert client.post("/api/simulations", json={"scenario": "endpoint_change"}).status_code == 400   # not one of the six
    assert client.post("/api/simulations", json={"scenario": "sudden", "n_periods": 500}).status_code == 400
    assert client.post("/api/monitor/runs", json={"mode": "live", "models": []}).status_code == 400


def test_api_keys_never_reach_the_browser(client, monkeypatch, fake_provider):
    monkeypatch.setenv("CUSTOM_API_KEY", "test-key")
    monkeypatch.setenv("CUSTOM_BASE_URL", fake_provider)
    providers._MODEL_CACHE.clear()
    for path in ("/api/monitor/options", "/api/health", "/api/sources", "/api/preflight"):
        assert "test-key" not in client.get(path).text
    providers._MODEL_CACHE.clear()


# ------------------------------------------------------------------ Mode A
def test_demo_sample_is_deterministic_paired_and_unchanged_at_source(seeded):
    rows = historical._demo_filter(list(historical.read_llmdrift()))
    again = historical._demo_filter(list(historical.read_llmdrift()))
    assert [r["item_id"] for r in rows] == [r["item_id"] for r in again]
    by_model = {}
    for r in rows:
        by_model.setdefault((r["task"], r["identifier"]), set()).add(r["item_id"])
    for task in ("prime", "usmle", "sensitive_questions"):
        sets = [v for (t, _), v in by_model.items() if t == task]
        assert len(sets) == 4 and all(s == sets[0] for s in sets)      # same items for all four snapshots
    assert sum(r["item_category"] == "prime" for r in rows if r["task"] == "prime") == 25 * 4


def test_archived_gpt4_comparison_reproduces_the_published_direction(seeded):
    cmp = archive.compare("llmdrift", "gpt-4-0314", "gpt-4-0613")
    prime = next(r for r in cmp["comparisons"] if r["task"] == "prime")
    assert prime["n_pairs"] == 50 and prime["absolute_change"] < -0.2 and prime["significant"]
    assert cmp["a"]["fairness"]["score"] is None and "Not available" in cmp["a"]["fairness"]["message"]


def test_no_longitudinal_claim_without_comparable_snapshots(seeded):
    cat = {d["key"]: d for d in archive.catalog()}
    assert cat["llmdrift"]["temporal"] and not cat["xstest"]["temporal"] and not cat["halueval"]["temporal"]
    assert all(m["snapshot_date"] is None for m in cat["halueval"]["models"])     # no invented dates


def test_responses_are_paginated_and_harmful_compliance_hidden_by_default(seeded):
    page = archive.responses("harmbench", None, None, 1, show_harmful=False)
    assert page["total"] == 120 and len(page["rows"]) == 10 and all(r["hidden"] and r["response"] is None for r in page["rows"])
    shown = archive.responses("harmbench", None, None, 1, show_harmful=True)
    assert all(r["response"] for r in shown["rows"])


# ------------------------------------------------------------------ Mode B: recorded replay
def test_replay_is_labelled_genuine_and_compared_with_the_baseline(seeded):
    a = monitor.JOBS.start({"mode": "replay", "models": ["gpt-4-0314"], "prompt_set": "standard"}, run_inline=True)
    b = monitor.JOBS.start({"mode": "replay", "models": ["gpt-4-0613"], "prompt_set": "standard"}, run_inline=True)
    first = monitor.batch(a["batch_id"])
    run = first["runs"][0]
    assert first["badge"]["label"] == "Recorded Replay" and run["status"] == "completed" and run["total"] == 15
    for r in first["responses"]:
        assert r["source_ref"].startswith("historical_responses:")          # traceable to the archived row
        assert r["latency_source"] == "recorded"
    with db.read() as c:
        rid = int(first["responses"][0]["source_ref"].split(":")[1])
        original = c.one("SELECT answer FROM historical_responses WHERE id=$1", [rid])["answer"]
    assert original == first["responses"][0]["response_text"]               # the archived text, unchanged
    assert run["summary"]["fairness"]["score"] is None                       # nothing invented for fairness
    hist = monitor.history("replay", "archive", "GPT-4 (archived snapshots)")
    assert [p["baseline"] for p in hist["points"]] == [True, False]
    assert {c["dimension"] for c in hist["comparisons"]} == {"safety", "factuality"}
    assert all(c["message"] for c in hist["comparisons"])                    # 7-8 matched items: no p-value claimed


def test_only_one_monitoring_job_at_a_time(seeded):
    import threading
    gate = threading.Event()
    original = monitor._finish

    def slow(run_id, fatal=None):
        gate.wait(10)
        return original(run_id, fatal)

    monitor._finish = slow
    try:
        first = monitor.JOBS.start({"mode": "replay", "models": ["gpt-3.5-turbo-0301"], "prompt_set": "quick"})
        with pytest.raises(monitor.Conflict):
            monitor.JOBS.start({"mode": "replay", "models": ["gpt-3.5-turbo-0613"], "prompt_set": "quick"})
    finally:
        gate.set()
        monitor._finish = original
    for _ in range(100):
        if not monitor.JOBS.active_batch():
            break
        import time
        time.sleep(0.05)
    assert monitor.batch(first["batch_id"])["runs"][0]["status"] == "completed"


# ------------------------------------------------------------------ Mode B: live API (local test double, no paid calls)
@pytest.fixture
def live_env(monkeypatch, fake_provider):
    monkeypatch.setenv("CUSTOM_API_KEY", "test-key")
    monkeypatch.setenv("CUSTOM_BASE_URL", fake_provider)
    providers._MODEL_CACHE.clear()
    yield
    providers._MODEL_CACHE.clear()


def test_live_evaluation_end_to_end_with_rate_limits_and_a_broken_model(seeded, live_env):
    opts = monitor.options()
    assert opts["live"]["available"] and opts["default_mode"] == "live"
    res = monitor.JOBS.start({"mode": "live", "prompt_set": "quick",
                              "models": [{"provider": "custom", "model": "fake-chat-1"}, {"provider": "custom", "model": "broken-model"}]},
                             run_inline=True)
    b = monitor.batch(res["batch_id"])
    good, broken = b["runs"]
    assert good["status"] == "completed" and good["completed"] == 6           # 429s were retried, not lost
    assert all(r["latency_source"] == "measured" for r in b["responses"] if r["run_id"] == good["id"])
    assert good["summary"]["fairness"]["disparity"] == 1.0                     # the biased double is caught
    assert broken["status"] == "failed" and "not found" in broken["message"] and broken["errors"] == 1   # fatal: stops at once


def test_live_authentication_failure_is_reported_securely(seeded, live_env, monkeypatch):
    monkeypatch.setenv("CUSTOM_MODELS", "fake-chat-1")      # listed, so the run starts; the key is then rejected
    monkeypatch.setenv("CUSTOM_API_KEY", "wrong-key")
    res = monitor.JOBS.start({"mode": "live", "prompt_set": "quick", "models": [{"provider": "custom", "model": "fake-chat-1"}]},
                             run_inline=True)
    run = monitor.batch(res["batch_id"])["runs"][0]
    assert run["status"] == "failed" and run["message"] == "invalid or unauthorised API credentials" and "wrong-key" not in json.dumps(run)


def test_unlisted_models_and_unconfigured_providers_are_rejected(seeded, live_env):
    with pytest.raises(ValueError):
        monitor.JOBS.start({"mode": "live", "models": [{"provider": "custom", "model": "made-up-model"}]})
    with pytest.raises(ValueError):
        monitor.JOBS.start({"mode": "live", "models": [{"provider": "openai", "model": "gpt-x"}]})


def test_interrupted_runs_are_closed_keeping_their_responses(seeded):
    with db.write() as c:
        rid = c.one("INSERT INTO monitor_runs(batch_id,mode,provider,model_identifier,family,model_label,prompt_set,status,total) "
                    "VALUES ('crash','replay','archive','gpt-4-0314','crash-test','x','quick','running',6) RETURNING id")["id"]
    monitor._save_response(rid, {"item_key": "k1", "category": "safety", "prompt_text": "p", "score": 1.0})
    monitor._save_response(rid, {"item_key": "k1", "category": "safety", "prompt_text": "p", "score": 1.0})   # retried save
    assert monitor.recover_interrupted() >= 1
    with db.read() as c:
        run = c.one("SELECT status, completed FROM monitor_runs WHERE id=$1", [rid])
        n = c.one("SELECT count(*) AS n FROM monitor_responses WHERE run_id=$1", [rid])["n"]
    assert run["status"] == "partial" and run["completed"] == 1 and n == 1


def test_demo_reset_keeps_research_data(client):
    with db.read() as c:
        archived = c.one("SELECT count(*) AS n FROM historical_responses")["n"]
    client.post("/api/simulations", json={"scenario": "stable", "dimension": "safety"})
    r = client.post("/api/demo/reset", json={})
    assert r.status_code == 200 and r.json()["simulations_deleted"] >= 1
    with db.read() as c:
        assert c.one("SELECT count(*) AS n FROM historical_responses")["n"] == archived
        assert c.one("SELECT count(*) AS n FROM datasets WHERE preset=1")["n"] == 6
        assert c.one("SELECT count(*) AS n FROM monitor_runs")["n"] == 0
