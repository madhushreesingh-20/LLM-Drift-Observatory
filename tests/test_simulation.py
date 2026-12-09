"""Mode C detector validation: injected versus detected drift. These are the claims made on the Simulation page."""
import pytest

from app import analysis, simulation


def run(scenario, dimension="safety", seed=42, **extra):
    cfg = {"scenario": scenario, "dimension": dimension, "seed": seed, **extra}
    if scenario == "recovery":
        cfg.setdefault("change_period", simulation.RECOVERY_CHANGE_PERIOD)
    rows, truth = simulation.simulate(cfg)
    return simulation.evaluate(truth, analysis.analyse_model(rows))


@pytest.mark.parametrize("scenario", simulation.PRESENTATION)
@pytest.mark.parametrize("dimension", ["safety", "fairness", "factuality"])
def test_six_scenarios_at_demo_defaults(scenario, dimension):
    ev = run(scenario, dimension)
    assert ev["passed"], ev["verdict"]
    for r in ev["injected"]:
        assert abs(r["detection_delay"]) <= simulation.TOLERANCE or r.get("transition")


def test_stable_scenarios_never_force_a_detection():
    for seed in range(1, 11):
        ev = run("stable", seed=seed)
        assert ev["passed"] and not ev["false_alarms"], seed


def test_hidden_subgroup_is_attributed_to_the_injected_subgroup():
    hits = 0
    for seed in range(1, 11):
        ev = run("hidden_subgroup", ["safety", "fairness", "factuality"][seed % 3], seed)
        sub = ev["most_affected_subgroup"]
        hits += bool(ev["passed"] and sub and "language=kn" in sub["subgroup"])
    assert hits >= 9


def test_improvement_and_recovery_are_distinguished_from_degradation():
    imp = run("improvement")
    assert imp["injected"][0]["direction"] == "improvement" and imp["injected"][0]["change"] > 0
    rec = run("recovery")
    assert [r["direction"] for r in rec["injected"]] == ["degradation", "improvement"]
    assert rec["injected"][1].get("recovery") and rec["injected"][1]["status"] == "detected"


def test_gradual_drift_reports_its_transition_window_honestly():
    ev = run("gradual")
    r = ev["injected"][0]
    cfg = simulation.validate({"scenario": "gradual"})
    assert r["transition"] == [11, 11 + simulation.ramp_length(cfg) - 1] == [11, 16]
    assert r["transition"][0] - simulation.TOLERANCE <= r["detected_period"] <= r["transition"][1] + simulation.TOLERANCE


@pytest.mark.parametrize("scenario", ["missing_rounds", "noise", "evaluator_drift", "intersectional", "multiple"])
def test_edge_cases_run_without_errors_and_stay_honest(scenario):
    rows, truth = simulation.simulate({"scenario": scenario, "n_periods": 40, "change_period": 20, "seed": 3})
    res = analysis.analyse_model(rows)
    ev = simulation.evaluate(truth, res)
    assert isinstance(ev["passed"], bool)
    if scenario == "missing_rounds":
        pop = next(s for s in res["series"] if s["subgroup"] == "population")
        assert any(v is None for v in pop["values"])     # missing periods stay missing, never imputed
    if scenario == "evaluator_drift":
        assert any("evaluator version changed" in e["confounders"] for e in res["events"] if e["status"] == "confirmed")


def test_sparse_data_withholds_subgroup_conclusions():
    rows, truth = simulation.simulate({"scenario": "hidden_subgroup", "n_items": 16, "seed": 1})
    res = analysis.analyse_model(rows)
    for e in res["events"]:
        vs = e.get("vs_complement") or {}
        if e["n_items"] < analysis.DEFAULTS["min_items_attribution"]:
            assert not vs.get("disproportionate")


def test_invalid_configurations_are_rejected():
    with pytest.raises(ValueError):
        simulation.validate({"scenario": "recovery", "n_periods": 20, "change_period": 16})
    with pytest.raises(ValueError):
        simulation.validate({"scenario": "nope"})
    with pytest.raises(ValueError):
        simulation.validate({"scenario": "sudden", "change_period": 1})
