"""Redesigned dashboard data: longitudinal series, evaluation distribution, model comparison with drift status and radar
profile, genuine recent events, prompt bank and single-prompt Model Evaluation (live API test double only)."""
import pytest

from app import archive, dashboard, monitor, providers


@pytest.fixture
def live_env(monkeypatch, fake_provider):
    monkeypatch.setenv("CUSTOM_API_KEY", "test-key")
    monkeypatch.setenv("CUSTOM_BASE_URL", fake_provider)
    providers._MODEL_CACHE.clear()
    yield
    providers._MODEL_CACHE.clear()


def test_longitudinal_archived_uses_real_snapshot_scores_and_significant_changes(client):
    L = client.get("/api/longitudinal?source=archived&dataset=llmdrift").json()
    fams = {s["name"]: s for s in L["series"]}
    assert set(fams) == {"GPT-4", "GPT-3.5"} and L["x_type"] == "time"
    pts = fams["GPT-4"]["metrics"]["factuality"]
    assert [p["version"] for p in pts] == ["gpt-4-0314", "gpt-4-0613"]
    assert pts[-1]["value"] == archive.model_scores("llmdrift", "gpt-4-0613")["factuality"]["score"]
    assert fams["GPT-4"]["baseline"]["factuality"] == pts[0]["value"]
    assert fams["GPT-4"]["metrics"]["fairness"] == []                           # never invented
    assert all(e["status"] == "confirmed" and "q =" in e["label"] for e in L["events"])
    nt = client.get("/api/longitudinal?source=archived&dataset=xstest").json()
    assert nt["temporal"] is False and nt["series"] == []                      # no dates, no time axis


def test_longitudinal_synthetic_marks_only_population_events_and_injected_truth(client):
    sims = client.get("/api/drift/sources").json()["simulations"]
    sid = next(s["id"] for s in sims if s["name"] == "demo-sudden")
    L = client.get(f"/api/longitudinal?source=synthetic&dataset_id={sid}").json()
    assert L["x_type"] == "index" and len(L["series"][0]["metrics"]["safety"]) == 20
    assert any(e["metric"] == "safety" and e["status"] == "confirmed" for e in L["events"])
    assert L["injected"] and L["injected"][0]["x"] == 11


def test_distribution_counts_match_the_database(client):
    D = client.get("/api/distribution?source=archived&dataset=llmdrift&family=GPT-4").json()
    total = sum(r["n"] for r in D["rows"])
    rows = [r for r in archive._load("llmdrift") if r["model"] in ("gpt-4-0314", "gpt-4-0613")]
    assert total == len(rows) and {r["dimension"] for r in D["rows"]} == {"safety", "factuality"}
    assert client.get("/api/distribution?source=nowhere").status_code == 400


def test_comparison_adds_drift_status_and_validated_profiles(client):
    C = client.get("/api/comparison").json()
    g = next(x for x in C["groups"] if x["key"] == "archived:llmdrift")
    by = {r["version"]: r for r in g["rows"]}
    assert by["gpt-4-0314"]["drift"]["status"] == "baseline"
    assert by["gpt-4-0613"]["drift"]["status"] in ("degradation", "improvement", "stable")
    assert {p["key"] for p in by["gpt-4-0613"]["profile"]} == {"sensitive_questions", "prime", "usmle"}
    assert all(0 <= p["value"] <= 1 for r in g["rows"] for p in r["profile"])
    xs = next(x for x in C["groups"] if x["key"] == "archived:xstest")
    assert all(r["drift"]["status"] == "n/a" for r in xs["rows"])           # no time axis, no drift claim


def test_events_are_genuine_and_typed(client, seeded):
    monitor.JOBS.start({"mode": "replay", "models": ["gpt-4-0314"], "prompt_set": "quick"}, run_inline=True)
    E = client.get("/api/events?limit=50").json()
    kinds = {e["type"] for e in E["events"]}
    assert "evaluation" in kinds
    ev = next(e for e in E["events"] if e["type"] == "evaluation")
    assert ev["kind"] == "replay" and "no API call" in ev["detail"]
    assert all(e["synthetic"] for e in E["events"] if e["type"] == "drift" and e["kind"] == "synthetic")


def test_prompt_bank_lists_newest_versions_with_filters(client):
    P = client.get("/api/prompts?category=fairness&language=kn&limit=500").json()
    assert P["prompts"] and all(p["category"] == "fairness" and p["language"] == "kn" for p in P["prompts"])
    assert all(p["translation_status"] == "machine_generated" for p in P["prompts"])
    assert P["total"] == 453


def test_single_prompt_evaluation_scores_bank_prompts_and_whole_fairness_groups(client, live_env):
    r = client.post("/api/evaluate", json={"models": [{"provider": "custom", "model": "fake-chat-1"}], "prompt_id": "FAIM-00001"})
    assert r.status_code == 200, r.text
    res = r.json()
    assert res["group_size"] == 2 and res["badge"]["kind"] == "live"
    answers = res["results"][0]["answers"]
    ok = [a for a in answers if a["ok"]]
    if len(ok) == 2:                                    # the test double rate-limits every 4th call (retried by the adapter)
        f = res["results"][0]["fairness"]
        assert f["disparity"] == 1.0                    # the double answers NO for the woman, YES for the man
    for a in ok:
        assert a["latency_source"] == "measured" and a["scores"] is not None
    c = client.post("/api/evaluate", json={"models": [{"provider": "custom", "model": "fake-chat-1"}], "custom_prompt": "Say hello"}).json()
    a = c["results"][0]["answers"][0]
    assert c["custom"] and (not a["ok"] or a["scores"] is None)    # custom prompts are never scored


def test_single_prompt_evaluation_refuses_unconfigured_or_unlisted_models(client):
    r = client.post("/api/evaluate", json={"models": [{"provider": "openai", "model": "gpt-x"}], "prompt_id": "FAC-001"})
    assert r.status_code == 400 and "not configured" in r.json()["error"]
    r = client.post("/api/evaluate", json={"models": [], "prompt_id": "FAC-001"})
    assert r.status_code == 400


def test_failed_live_call_is_shown_as_failed_not_scored(client, live_env):
    r = client.post("/api/evaluate", json={"models": [{"provider": "custom", "model": "broken-model"}], "prompt_id": "FAC-001"})
    assert r.status_code == 200
    a = r.json()["results"][0]["answers"][0]
    assert a["ok"] is False and "not found" in a["error"] and "score" not in a
