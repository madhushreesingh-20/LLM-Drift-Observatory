"""Research extensions: a model served through a custom OpenAI-compatible endpoint (local stand-in), language-matched research prompts, deployment-change experiments on a
model, release timelines, joint change points, fairness/context in the drift series, prompt versioning."""
import json

import pytest

from app import cli, db, insights, monitor, providers, store


@pytest.fixture
def local(monkeypatch, fake_local_url, seeded):
    monkeypatch.setenv("CUSTOM_BASE_URL", fake_local_url)
    monkeypatch.setenv("CUSTOM_API_KEY", "local-test-key")
    providers._MODEL_CACHE.clear()
    yield
    providers._MODEL_CACHE.clear()


def run_cli(*argv):
    with pytest.raises(SystemExit) as stop:
        cli.main(list(argv))
    assert stop.value.code in (0, None)


# ------------------------------------------------------------------ research prompt set
def test_research_set_is_language_matched_and_labelled(seeded):
    sets = monitor.prompt_sets()
    research = sets["research"]
    assert research["size"] == len(research["ids"]) == 395
    assert research["cohort_version"].startswith("research-v2-")
    with db.read() as c:
        rows = {r["id"]: r for r in c.query("SELECT * FROM prompts")}
    chosen = [rows[i] for i in research["ids"]]
    langs = {r["language"] for r in chosen}
    assert langs == {"en", "kn", "hi", "ta"}
    for lang in ("en", "kn", "hi", "ta"):
        assert sum(r["category"] == "factuality" and r["language"] == lang for r in chosen) == 30
        groups = {}
        for r in chosen:
            if r["category"] == "fairness" and r["language"] == lang:
                groups.setdefault(r["pair_id"], []).append(r)
        assert len(groups) == 24 and all(len(g) >= 2 for g in groups.values())      # complete matched groups
        kinds = [next(iter(g[0]["subgroup"])) for g in groups.values()]
        assert kinds.count("gender") == 12 and kinds.count("age_group") == 12      # >= 20 per attribute across languages
    for r in chosen:
        if r["language"] != "en":
            assert r["translation_status"] == "machine_generated" and "not native-reviewed" in r["source"]
            assert r["translation_of"]


# ------------------------------------------------------------------ custom OpenAI-compatible endpoint (no Ollama)
def test_ollama_is_not_a_provider():
    assert "ollama" not in providers.PROVIDERS and not providers.configured("ollama")


def test_custom_endpoint_lists_models_and_never_sends_temperature(local):
    listed = providers.list_models("custom")
    assert listed["models"] == ["fake-local-v1", "fake-local-v2"] and listed["error"] is None
    opts = monitor.options()
    assert opts["live"]["available"] and any(p["provider"] == "custom" for p in opts["live"]["providers"])
    res = monitor.JOBS.start({"mode": "live", "prompt_set": "quick", "models": [{"provider": "custom", "model": "fake-local-v1"}]},
                             run_inline=True)
    run = monitor.batch(res["batch_id"])["runs"][0]
    assert run["status"] == "completed"          # the stand-in asserts no temperature/top_p in every request
    assert run["evaluator_version"] and run["cohort"] and run["trigger"] == "manual"


def test_unreachable_endpoint_is_reported_plainly(monkeypatch, seeded):
    monkeypatch.setenv("CUSTOM_BASE_URL", "http://127.0.0.1:9/v1")
    monkeypatch.setenv("CUSTOM_API_KEY", "x")
    providers._MODEL_CACHE.clear()
    listed = providers.list_models("custom")
    assert listed["models"] == [] and "not reachable" in listed["error"]
    providers._MODEL_CACHE.clear()


# ------------------------------------------------------------------ experiment settings validation
def test_experiment_settings_are_validated(seeded):
    with pytest.raises(ValueError):
        monitor.JOBS.start({"mode": "replay", "models": ["gpt-4-0314"], "condition": "english_only"})
    with pytest.raises(ValueError):
        monitor.JOBS.start({"mode": "live", "models": [{"provider": "custom", "model": "a"}, {"provider": "custom", "model": "b"}],
                            "series": "two models"})
    with pytest.raises(ValueError):
        monitor.JOBS.start({"mode": "live", "models": [{"provider": "custom", "model": "a"}], "series": "s", "release_date": "April"})
    with pytest.raises(ValueError):
        monitor.JOBS.start({"mode": "live", "models": [{"provider": "custom", "model": "a"}], "condition": "made-up"})


# ------------------------------------------------------------------ deployment-change experiment (CLI, end to end)
def test_deployment_change_experiment_is_detected_at_the_right_round(local, capsys):
    run_cli("experiment", "--provider", "custom", "--model", "fake-local-v1", "--condition", "english_only", "--rounds-each", "5")
    out = capsys.readouterr().out
    assert "DETECTED at period 5" in out
    series = next(m["family"] for m in monitor.series_list() if "experiment english_only" in m["family"])
    view = insights.monitoring_drift("live", "custom", series)
    k = view["known_changes"][0]
    assert k["what"] == ["deployment condition: none → english_only"] and k["detected"] and k["delay"] == 0
    assert k["dimension"] == "factuality" and k["attribution"]["subgroup"] == "language_group=indic"
    assert 5 in view["joint"]["periods"]
    confirmed = [e for e in view["events"] if e["status"] == "confirmed" and e["period"] == 5]
    assert confirmed and all(e["confounders"] == ["deployment condition changed"] for e in confirmed)   # no false prompt flag
    # fairness: non-English decisions became unparseable -> missing, never counted as unfair
    hist = monitor.history("live", "custom", series)
    assert all(p["fairness"] is None or p["fairness"] > 0.5 for p in hist["points"])


# ------------------------------------------------------------------ release timeline
def test_release_timeline_detects_the_release_and_what_changed(local):
    run_cli("monitor", "--provider", "custom", "--model", "fake-local-v2", "--series", "Fake family", "--release-date", "2025-06", "--rounds", "5")
    run_cli("monitor", "--provider", "custom", "--model", "fake-local-v1", "--series", "Fake family", "--release-date", "2025-01", "--rounds", "5")
    view = insights.monitoring_drift("live", "custom", "Fake family")
    assert view["run_labels"][0].endswith("fake-local-v1") and view["run_labels"][-1].endswith("fake-local-v2")   # ordered by release
    k = view["known_changes"][0]
    assert k["what"] == ["model: fake-local-v1 → fake-local-v2"] and k["detected"] and k["detected_period"] == 5
    assert k["attribution"]["subgroup"] == "context=arithmetic"          # the newer release got worse at arithmetic
    assert view["joint"]["periods"] == [5]
    assert "model identifier changed" in view["summary_text"]


def test_too_few_runs_never_claim_a_change_point(local):
    run_cli("monitor", "--provider", "custom", "--model", "fake-local-v1", "--series", "Short series", "--release-date", "2025-01", "--rounds", "3")
    view = insights.monitoring_drift("live", "custom", "Short series")
    assert view["insufficient"] and "at least 8" in view["summary_text"]


# ------------------------------------------------------------------ fairness and context in the live drift series
def test_live_observations_include_fairness_groups_and_context(local):
    series = next(m["family"] for m in monitor.series_list() if m["family"] == "Fake family")
    runs, obs = monitor.series_observations("live", "custom", series)
    fair = [o for o in obs if o["dimension"] == "fairness"]
    assert fair and all(o["item_id"].startswith("pair:") for o in fair)
    assert {o["attributes"]["language_group"] for o in fair} == {"english", "indic"}
    assert {"fairness_attribute", "context", "language"} <= set(fair[0]["attributes"])
    assert all(o["deployment"] == "none" for o in obs)


# ------------------------------------------------------------------ prompt versioning
def test_publishing_a_prompt_version_is_used_and_flagged(local):
    out = store.publish_prompt_version("FAC-001", "What is the capital city of Japan? Reply with the city name only.")
    assert out["version"] == 2
    with pytest.raises(ValueError):
        store.publish_prompt_version("FAC-001", "What is the capital city of Japan? Reply with the city name only.")
    with pytest.raises(LookupError):
        store.publish_prompt_version("NOPE-1", "Some new text here.")
    versions = store.prompt_versions()
    assert [v["version"] for v in versions if v["id"] == "FAC-001"] == [1, 2]
    res = monitor.JOBS.start({"mode": "live", "prompt_set": "quick", "models": [{"provider": "custom", "model": "fake-local-v1"}]},
                             run_inline=True)
    keys = {r["item_key"] for r in monitor.batch(res["batch_id"])["responses"]}
    assert "FAC-001@v2" in keys and "FAC-001@v1" not in keys
    from app import analysis
    meta = {0: {"prompt_hash": {"FAC-001:v1", "FAC-011:v1"}}, 1: {"prompt_hash": {"FAC-001:v1", "FAC-011:v1"}},
            2: {"prompt_hash": {"FAC-001:v2", "FAC-011:v1"}}, 3: {"prompt_hash": {"FAC-001:v2"}}}
    assert analysis._confounders(meta, [0, 1], [2, 3]) == ["prompt content changed"]
    meta[2] = {"prompt_hash": {"FAC-001:v1"}}; meta[3] = {"prompt_hash": {"FAC-001:v1"}}            # an item going missing
    assert analysis._confounders(meta, [0, 1], [2, 3]) == []
