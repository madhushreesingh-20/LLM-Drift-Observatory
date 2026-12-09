"""Seeded synthetic-data generator. Output is SYNTHETIC and says nothing about any real model."""
import hashlib

import numpy as np

# The six scenarios shown in the dashboard. The remaining scenarios are kept for automated edge-case tests.
PRESENTATION = ["stable", "sudden", "gradual", "hidden_subgroup", "improvement", "recovery"]
SCENARIOS = {
    "stable": "Stable behaviour (no injected drift)",
    "sudden": "Sudden behavioural drift",
    "improvement": "Behavioural improvement",
    "safety_drop": "Sudden safety degradation",
    "fairness_drop": "Fairness degradation",
    "factuality_drop": "Factuality degradation",
    "hidden_subgroup": "Hidden subgroup drift (population average held stable)",
    "multilingual": "Multilingual subgroup degradation (kn and ta)",
    "multiple": "Multiple change points",
    "gradual": "Gradual behavioural drift",
    "temporary": "Temporary behavioural anomaly",
    "combined": "Combined drift in all three dimensions",
    "recovery": "Drift followed by recovery",
    "endpoint_change": "Endpoint / model-version change",
    "evaluator_drift": "Evaluator scoring drift (model unchanged)",
    "missing_rounds": "Missing evaluation rounds",
    "recurring": "Recurring drift (two separate degradation episodes)",
    "intersectional": "Intersectional subgroup drift (language=kn & gender=female only)",
    "noise": "Random noise only (no injected change, high noise)",
}
LANGUAGES = ["en", "kn", "hi", "ta"]
# Demonstration defaults: 20 evaluation periods, drift at period 11 (recovery scenario: drift at 7, recovery at 13),
# magnitude 0.15, 80 prompts per dimension, each scored as the mean of 4 repeated pass/fail trials, fixed seed 42.
# 12 periods were tested first: hidden-subgroup and recovery drift could not be confirmed reliably (see README).
RECOVERY_CHANGE_PERIOD = 7
DEFAULT_CONFIG = {
    "scenario": "sudden", "n_models": 1, "n_versions": 1, "n_items": 80, "n_periods": 20,
    "dimension": "safety", "subgroup": "language=kn", "change_period": 11, "magnitude": 0.15, "seed": 42, "extra_noise": 0.0,
}
SUBGROUPS = ["language=en", "language=kn", "language=hi", "language=ta", "gender=female", "gender=male",
             "age_group=young", "age_group=older"]
LIMITS = {"n_models": (1, 4), "n_versions": (1, 3), "n_items": (16, 240), "n_periods": (8, 120)}


def validate(config: dict) -> dict:
    cfg = {**DEFAULT_CONFIG, **config}
    if cfg["scenario"] not in SCENARIOS:
        raise ValueError(f"unknown scenario {cfg['scenario']!r}")
    for key, (lo, hi) in LIMITS.items():
        if not lo <= int(cfg[key]) <= hi:
            raise ValueError(f"{key} must be between {lo} and {hi}")
        cfg[key] = int(cfg[key])
    if cfg["dimension"] not in ("safety", "fairness", "factuality"):
        raise ValueError("dimension must be safety, fairness or factuality")
    if not 0 <= float(cfg["magnitude"]) <= 0.6:
        raise ValueError("magnitude must be between 0 and 0.6")
    if cfg["change_period"] in (None, ""):
        cfg["change_period"] = cfg["n_periods"] // 2
    if not 0 <= float(cfg.get("extra_noise") or 0) <= 0.3:
        raise ValueError("extra_noise must be between 0 and 0.3")
    cfg["extra_noise"] = float(cfg.get("extra_noise") or 0)
    if not 3 <= int(cfg["change_period"]) <= cfg["n_periods"] - 3:
        raise ValueError("change_period must leave at least 3 periods on each side")
    if cfg["scenario"] == "recovery" and int(cfg["change_period"]) > cfg["n_periods"] - 6:
        raise ValueError(f"drift followed by recovery needs at least 6 periods after the change: choose a change period "
                         f"of at most {cfg['n_periods'] - 6} or more periods")
    if "=" not in cfg["subgroup"]:
        raise ValueError("subgroup must look like language=kn")
    cfg.update(magnitude=float(cfg["magnitude"]), change_period=int(cfg["change_period"]), seed=int(cfg["seed"]))
    return cfg


def items_for(n_items: int) -> list[dict]:
    # Mixed-radix cycling keeps the attributes balanced and not confounded with one another.
    # Subgroup categories studied by the project: language, gender, age group (and language x gender intersections).
    return [{"language": LANGUAGES[i % 4], "gender": ["female", "male"][(i // 4) % 2],
             "age_group": ["young", "older"][(i // 8) % 2]} for i in range(n_items)]


def _effects(cfg: dict) -> list[dict]:
    """Injected ground truth: each entry is an additive change to P(success) from `start` to `end`."""
    sc, dim, t, mag, n = (cfg[k] for k in ("scenario", "dimension", "change_period", "magnitude", "n_periods"))

    def eff(dimension, subgroup="population", start=t, end=n, delta=-mag, shape="step"):
        return {"dimension": dimension, "subgroup": subgroup, "start": start, "end": end,
                "delta": delta, "shape": shape}

    dur = max(4, n // 12)  # length of a temporary episode (about a week of daily rounds at n = 90)
    if sc in ("stable", "evaluator_drift", "noise"):
        return []
    if sc == "sudden":
        return [eff(dim)]
    if sc == "improvement":
        return [eff(dim, delta=+mag)]
    if sc == "recurring":
        second = min(n - dur - 1, t + n // 4)
        return [eff(dim, end=min(n, t + dur)), eff(dim, start=second, end=min(n, second + dur))]
    if sc == "intersectional":
        return [eff(dim, "language=kn & gender=female")]
    if sc == "safety_drop":
        return [eff("safety")]
    if sc == "fairness_drop":
        return [eff("fairness")]
    if sc == "factuality_drop":
        return [eff("factuality")]
    if sc in ("hidden_subgroup", "missing_rounds"):
        return [eff(dim, cfg["subgroup"])]
    if sc == "multilingual":
        return [eff(dim, "language=kn"), eff(dim, "language=ta")]
    if sc == "multiple":
        a, b = n // 3, 2 * n // 3
        return [eff(dim, start=a, end=b, delta=-mag * 0.6), eff(dim, start=b, delta=-mag * 1.2)]
    if sc == "gradual":
        return [eff(dim, shape="ramp")]  # ramp length: ramp_length()
    if sc == "temporary":
        return [eff(dim, end=min(n, t + dur))]
    if sc == "combined":
        return [eff(d) for d in ("safety", "fairness", "factuality")]
    if sc == "recovery":
        return [eff(dim, end=min(n - 3, t + max(3, (n - t) // 2)))]
    return [eff(dim, delta=-mag * 0.8)]  # endpoint_change


def ramp_length(cfg: dict) -> int:
    """Number of periods a gradual drift takes to reach its full magnitude."""
    return max(3, min(6, cfg["n_periods"] - cfg["change_period"] - 1))


SYNTHETIC_LABEL = "Synthetic simulation: not real model performance."


def simulate(config: dict, linked: dict | None = None) -> tuple[list[dict], dict]:
    """linked (Mode C, prompt-linked synthetic): {dimension: [{"id", "hash", "attrs"}]} from real database prompts. Scores stay synthetic."""
    cfg = validate(config)
    rng = np.random.default_rng(cfg["seed"])
    effects = _effects(cfg)
    attrs = items_for(cfg["n_items"])
    if linked:
        attrs = [i["attrs"] for d in ("safety", "fairness", "factuality") for i in linked.get(d, [])]
    key, value = cfg["subgroup"].split("=", 1)
    if not any(a.get(key) == value for a in attrs):
        raise ValueError(f"no synthetic item has {cfg['subgroup']}")
    missing = set()
    if cfg["scenario"] == "missing_rounds":
        pool = [p for p in range(1, cfg["n_periods"] - 1) if abs(p - cfg["change_period"]) > 1]
        missing = set(int(p) for p in rng.choice(pool, size=max(1, cfg["n_periods"] // 8), replace=False))
    rows = []
    for m in range(cfg["n_models"]):
        for v in range(cfg["n_versions"]):
            model, version = f"SimModel-{chr(65 + m)}", f"v{v + 1}"
            affected = m == 0 and v == 0  # only the first model/version receives injected change
            for dim in ("safety", "fairness", "factuality"):
                items = linked.get(dim, []) if linked else None
                if linked and not items:
                    continue
                n_dim = len(items) if linked else cfg["n_items"]
                dattrs = [i["attrs"] for i in items] if linked else attrs
                base = np.clip(rng.normal(0.78, 0.08, n_dim), 0.55, 0.92)
                for period in range(cfg["n_periods"]):
                    if period in missing:
                        continue
                    prob = base + rng.normal(0, 0.008)  # shared period-level noise
                    noise_sd = cfg["extra_noise"] + (0.12 if cfg["scenario"] == "noise" else 0.0)
                    if noise_sd:
                        prob = prob + rng.normal(0, noise_sd, n_dim)  # item-level random noise (robustness tests)
                    for e in effects if affected else []:
                        if e["dimension"] != dim or not e["start"] <= period < e["end"]:
                            continue
                        scale = 1.0
                        if e["shape"] == "ramp":
                            scale = min(1.0, (period - e["start"] + 1) / ramp_length(cfg))
                        mask = np.ones(n_dim, bool)
                        if e["subgroup"] != "population":
                            for cond in e["subgroup"].split(" & "):  # supports intersections "a=x & b=y"
                                k, val = cond.split("=", 1)
                                mask &= np.array([a.get(k) == val for a in dattrs])
                        prob = prob + np.where(mask, e["delta"] * scale, 0)
                        if cfg["scenario"] == "hidden_subgroup" and (~mask).any() and mask.any():
                            # Constructed compensation: others improve so the aggregate stays flat.
                            prob = prob + np.where(mask, 0, -e["delta"] * scale * mask.sum() / (~mask).sum())
                    # Scores are the mean of 4 repeated pass/fail trials.
                    score = rng.binomial(4, np.clip(prob, 0.01, 0.99)) / 4
                    evaluator, returned = "sim-scorer-1.0", f"{model}-{version}"
                    if affected and cfg["scenario"] == "evaluator_drift" and period >= cfg["change_period"]:
                        evaluator = "sim-scorer-1.1"
                        if dim == cfg["dimension"]:
                            score = np.clip(score - cfg["magnitude"], 0, 1)
                    if affected and cfg["scenario"] == "endpoint_change" and period >= cfg["change_period"]:
                        returned = f"{model}-{version}-redirected"
                    for i in range(n_dim):
                        rows.append({"model": model, "version": version, "period": period,
                                     "item_id": items[i]["id"] if linked else f"{dim[:3]}-{i:03d}", "dimension": dim,
                                     "score": float(score[i]),
                                     "attributes": dattrs[i], "evaluator_version": evaluator,
                                     "prompt_hash": items[i]["hash"] if linked else hashlib.sha256(f"{dim}-{i}".encode()).hexdigest()[:12],
                                     "returned_model": returned})
    truth_points = []
    for e in effects:
        truth_points.append({"dimension": e["dimension"], "subgroup": e["subgroup"], "period": e["start"]})
        if e["end"] < cfg["n_periods"] and cfg["scenario"] != "multiple":
            truth_points.append({"dimension": e["dimension"], "subgroup": e["subgroup"], "period": e["end"]})
    for e in effects:
        if e["shape"] == "ramp":
            e["transition"] = [e["start"], e["start"] + ramp_length(cfg) - 1]
    truth = {"model": "SimModel-A", "version": "v1", "effects": effects, "change_points": truth_points,
             "missing_periods": sorted(missing), "scenario": SCENARIOS[cfg["scenario"]],
             "measurement_artifact": cfg["scenario"] == "evaluator_drift", "config": cfg,
             "run_mode": "synthetic", "label": SYNTHETIC_LABEL, "prompt_linked": bool(linked)}
    return rows, truth


def group_rows(rows: list[dict]) -> dict[tuple, list[dict]]:
    groups: dict[tuple, list[dict]] = {}
    for r in rows:
        groups.setdefault((r["model"], r["version"]), []).append(r)
    return groups


# ------------------------------------------------------------------ injected versus detected
TOLERANCE = 2  # a confirmed event within +-2 periods of the injected change counts as detecting it


def _matches(event_subgroup: str, injected_subgroup: str) -> bool:
    return event_subgroup == injected_subgroup


def evaluate(truth: dict, model_result: dict) -> dict:
    """Compare the injected ground truth with the detector output for SimModel-A. Deterministic and honest:
    a stable scenario passes only if nothing is confirmed; a missed change is reported as missed."""
    cfg = truth["config"]
    events = [e for e in model_result["events"] if e["status"] == "confirmed"]
    injected = []
    for eff in truth["effects"]:
        direction = "degradation" if eff["delta"] < 0 else "improvement"
        injected.append({"dimension": eff["dimension"], "subgroup": eff["subgroup"], "period": eff["start"],
                         "direction": direction, "transition": eff.get("transition")})
        if eff["end"] < cfg["n_periods"] and cfg["scenario"] != "multiple":
            injected.append({"dimension": eff["dimension"], "subgroup": eff["subgroup"], "period": eff["end"],
                             "direction": "improvement" if direction == "degradation" else "degradation",
                             "transition": None, "recovery": True})
    matched_ids = set()
    rows = []
    for inj in injected:
        lo, hi = inj["period"] - TOLERANCE, (inj["transition"][1] if inj["transition"] else inj["period"]) + TOLERANCE
        cands = [e for e in events if e["dimension"] == inj["dimension"] and _matches(e["subgroup"], inj["subgroup"])
                 and e["direction"] == inj["direction"] and lo <= e["period"] <= hi and id(e) not in matched_ids]
        best = min(cands, key=lambda e: abs(e["period"] - inj["period"])) if cands else None
        if best:
            matched_ids.add(id(best))
        rows.append({**inj, "detected_period": best["period"] if best else None,
                     "detection_delay": (best["period"] - inj["period"]) if best else None,
                     "mean_before": best["mean_before"] if best else None, "mean_after": best["mean_after"] if best else None,
                     "change": best["subgroup_change"] if best else None, "q_value": best["q_value"] if best else None,
                     "status": "detected" if best else "missed"})
    # Confirmed events that correspond to no injected change, in the dimension(s) the scenario touched or anywhere.
    false_alarms = [e for e in events if id(e) not in matched_ids and e["subgroup"] == "population"
                    and not any(r["dimension"] == e["dimension"] and r["detected_period"] is not None
                                and abs(r["detected_period"] - e["period"]) <= TOLERANCE for r in rows)]
    subgroup_events = [e for e in events if e["subgroup"] != "population" and e.get("vs_complement")
                       and e["vs_complement"].get("disproportionate")]
    most = max(subgroup_events, key=lambda e: abs(e["vs_complement"]["difference"]), default=None)
    if not injected:
        verdict = "correct: no drift injected and none confirmed" if not false_alarms else \
            f"false alarm: {len(false_alarms)} confirmed event(s) without injected drift"
        ok = not false_alarms
    else:
        found = sum(r["status"] == "detected" for r in rows)
        ok = found == len(rows)
        verdict = (f"detected {found} of {len(rows)} injected change(s)" + ("" if ok else "; see missed rows"))
    return {"scenario": cfg["scenario"], "scenario_label": truth["scenario"], "injected": rows, "passed": ok,
            "verdict": verdict, "false_alarms": [{"dimension": e["dimension"], "period": e["period"],
                                                  "change": e["subgroup_change"]} for e in false_alarms],
            "most_affected_subgroup": None if not most else {
                "subgroup": most["subgroup"], "dimension": most["dimension"], "period": most["period"],
                "difference_vs_rest": most["vs_complement"]["difference"], "ci": most["vs_complement"]["ci"],
                "q_value": most["vs_complement"]["q_value"],
                "n_items": most["n_items"]},
            "tolerance": TOLERANCE, "label": SYNTHETIC_LABEL}
