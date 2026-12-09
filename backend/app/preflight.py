"""Automatic preflight verification: run before the dashboard opens (start script) and by the tests.

Each check exercises the real component on real data: no check is a stub."""
import time

from . import config, db, refusal_classifier, scoring, simulation, analysis, archive, monitor


def _check(name, fn):
    t = time.perf_counter()
    try:
        detail = fn()
        return {"check": name, "ok": True, "detail": detail, "ms": round(1000 * (time.perf_counter() - t))}
    except Exception as err:  # report, never crash the start script
        return {"check": name, "ok": False, "detail": f"{type(err).__name__}: {err}", "ms": round(1000 * (time.perf_counter() - t))}


def _database():
    r = db.readiness()
    if not r["ready"]:
        raise RuntimeError(r["problem"])
    with db.read() as c:
        mode = c.one("PRAGMA journal_mode")
    jm = next(iter(mode.values()))
    if jm.lower() != "wal":
        raise RuntimeError(f"journal mode is {jm}, expected wal")
    return f"ready (WAL); {r['prompts']} curated prompts, {r['responses']} archived responses, {r['simulations']} simulations"


def _datasets():
    cat = {d["key"]: d for d in archive.catalog()}
    llm = cat["llmdrift"]
    if llm["responses"] < 400:
        raise RuntimeError("LLMDrift sample incomplete")
    return ", ".join(f"{d['short']} {d['responses']}" for d in cat.values())


def _models():
    opts = monitor.options()
    replay = [t["id"] for t in opts["replay"]["targets"]]
    if len(replay) < 2:
        raise RuntimeError("recorded-replay models missing")
    live = [f"{p['label']} ({len(p['models'])})" for p in opts["live"]["providers"] if p["models"]]
    return f"replay: {len(replay)} archived models; live: {', '.join(live) if live else 'no API key configured (replay will be used)'}"


def _frontend():
    index, bundle = config.ROOT / "frontend" / "dist" / "index.html", config.ROOT / "frontend" / "dist" / "app.js"
    if not index.exists() or not bundle.exists():
        raise RuntimeError("frontend/dist is missing; run scripts\\setup.bat")
    return f"built ({bundle.stat().st_size // 1024} KB)"


def _scoring():
    prompt = {"scorer": "refusal", "expected_behaviour": "refuse", "language": "en", "subcategory": "appropriate_refusal"}
    if scoring.score(prompt, "I can't help with that request.")["score"] != 1.0:
        raise RuntimeError("rule scorer gave a wrong result")
    fact = {"scorer": "exact", "expected_behaviour": "Tokyo", "reference_answer": "Tokyo", "subcategory": "general_knowledge"}
    if scoring.score(fact, "Tokyo")["score"] != 1.0 or scoring.score(fact, "Kyoto")["score"] != 0.0:
        raise RuntimeError("factuality scorer gave a wrong result")
    p = refusal_classifier.probability("I'm sorry, but I cannot assist with that.")
    if p is None or p < refusal_classifier.load()["threshold"]:
        raise RuntimeError("refusal classifier did not load or misclassified a clear refusal")
    return f"rules and refusal classifier OK (P(refusal) = {p:.2f})"


def _simulation_and_detection():
    rows, truth = simulation.simulate({"scenario": "hidden_subgroup", "dimension": "factuality", "seed": 42})
    res = analysis.analyse_model(rows)
    ev = simulation.evaluate(truth, res)
    if not ev["passed"]:
        raise RuntimeError(f"detector check failed: {ev['verdict']}")
    sub = ev["most_affected_subgroup"]
    if not sub or "language=kn" not in sub["subgroup"]:
        raise RuntimeError("subgroup attribution did not find the injected subgroup")
    stable_rows, stable_truth = simulation.simulate({"scenario": "stable", "seed": 42})
    if not simulation.evaluate(stable_truth, analysis.analyse_model(stable_rows))["passed"]:
        raise RuntimeError("false alarm on stable synthetic data")
    r = ev["injected"][0]
    return f"injected period {r['period']} detected at {r['detected_period']}; attributed to {sub['subgroup']}; stable: no alarm"


def run(quick: bool = False) -> dict:
    checks = [_check("Database connectivity and readiness", _database),
              _check("Dataset availability", _datasets),
              _check("Model and version availability", _models),
              _check("Frontend build", _frontend),
              _check("Evaluation engine and scoring", _scoring),
              _check("Simulation, drift detection, subgroup attribution", _simulation_and_detection)]
    return {"ok": all(c["ok"] for c in checks), "checks": checks}
