"""Reproducible multi-seed validation of the drift detector on synthetic data with known injected changes.

    python -m app.cli validate            (in the backend folder; about 2-4 minutes)

Design (stated in the output, so the numbers can be checked):
* Development seeds: 0-19 were used while the defaults (20 periods, penalty 3, BH per dimension) were chosen
  (tests/test_simulation.py). They are NOT used here.
* Held-out seeds: 3000-3029, never used during development. Every reported number comes from these seeds, with the
  detector settings fixed in advance (analysis.DEFAULTS). Nothing is tuned on them.
* A detection counts when a confirmed change in the injected dimension, subgroup and direction lies within +-2 periods
  of the injected change (simulation.evaluate). Precision counts unmatched confirmed population-level events as false
  detections. Attribution accuracy: the most disproportionately affected subgroup equals the injected subgroup.
Results are written to backend/data/validation/detector_validation.json and .csv.
"""
import csv
import json
import time
from datetime import datetime, timezone

import numpy as np

from . import analysis, config, simulation

HELD_OUT = list(range(3000, 3030))
OUT_DIR = config.DATA / "validation"
CASES = [  # (label, config overrides, kind)
    ("stable", {"scenario": "stable"}, "null"),
    ("noise only (high noise)", {"scenario": "noise"}, "null"),
    ("sudden", {"scenario": "sudden"}, "change"),
    ("gradual", {"scenario": "gradual"}, "change"),
    ("improvement", {"scenario": "improvement"}, "change"),
    ("recovery", {"scenario": "recovery", "change_period": 7}, "change"),
    ("hidden subgroup", {"scenario": "hidden_subgroup", "dimension": "factuality"}, "subgroup"),
    ("intersectional subgroup", {"scenario": "intersectional"}, "subgroup"),
    ("combined (all three dimensions)", {"scenario": "combined"}, "joint"),
    ("missing evaluation periods", {"scenario": "missing_rounds", "dimension": "safety", "subgroup": "language=kn"}, "subgroup"),
    ("sudden, high item noise", {"scenario": "sudden", "extra_noise": 0.15}, "change"),
    ("hidden subgroup, small sample (32 prompts)", {"scenario": "hidden_subgroup", "n_items": 32}, "subgroup"),
    ("evaluator change (model unchanged)", {"scenario": "evaluator_drift"}, "confounder"),
    ("model-version change", {"scenario": "endpoint_change"}, "confounder"),
    ("prompt-bank change", {"scenario": "sudden"}, "prompt_change"),
]


def _prompt_change(rows: list[dict], t: int) -> list[dict]:
    """A prompt-bank change at period t: the same items get a new prompt hash (the rewording changes difficulty)."""
    return [dict(r, prompt_hash=f"{r['prompt_hash']}-v2") if r["period"] >= t else r for r in rows]


def run_case(label: str, overrides: dict, kind: str, seeds: list[int], penalty: float | None = None) -> dict:
    tp = fn = fp = 0
    runs_with_false_alarm, delays, attributed, attributable, flagged, flaggable = 0, [], 0, 0, 0, 0
    joint_hits = joint_false = 0
    for seed in seeds:
        cfg = {**overrides, "seed": seed}
        rows, truth = simulation.simulate(cfg)
        if kind == "prompt_change":
            rows = _prompt_change(rows, truth["config"]["change_period"])
        group = simulation.group_rows(rows)[("SimModel-A", "v1")]
        res = analysis.analyse_model(group, {"penalty": penalty} if penalty else None)
        ev = simulation.evaluate(truth, res)
        hits = [r for r in ev["injected"] if r["status"] == "detected"]
        tp += len(hits)
        fn += len(ev["injected"]) - len(hits)
        fp += len(ev["false_alarms"])
        runs_with_false_alarm += bool(ev["false_alarms"])
        delays += [abs(r["detection_delay"]) for r in hits]
        if kind == "subgroup":
            attributable += 1
            injected = truth["effects"][0]["subgroup"]
            attributed += bool(ev["most_affected_subgroup"] and ev["most_affected_subgroup"]["subgroup"] == injected)
        if kind in ("confounder", "prompt_change"):
            t = truth["config"]["change_period"]
            near = [e for e in res["events"] if e["status"] == "confirmed" and abs(e["period"] - t) <= simulation.TOLERANCE]
            if near:
                flaggable += 1
                flagged += any(e.get("confounders") for e in near)
        joint = res.get("joint") or {}
        confirmed_joint = [e for e in joint.get("events", []) if e["status"] == "confirmed"]
        if kind == "joint":
            t = truth["config"]["change_period"]
            joint_hits += any(abs(e["period"] - t) <= simulation.TOLERANCE for e in confirmed_joint)
        if kind == "null":
            joint_false += bool(confirmed_joint)
    n = len(seeds)
    return {
        "scenario": label, "kind": kind, "runs": n, "injected_changes": tp + fn, "detected": tp,
        "recall": None if kind == "null" else (tp / (tp + fn) if tp + fn else None),
        # an evaluator-only change has no real behavioural change to find: precision is undefined there
        "precision": (tp / (tp + fp)) if tp + fp and (tp + fn) else None,
        "false_alarm_rate": runs_with_false_alarm / n,
        "mean_abs_delay": round(float(np.mean(delays)), 2) if delays else None,
        "attribution_accuracy": attributed / attributable if attributable else None,
        "confounder_flag_rate": flagged / flaggable if flaggable else None,
        "joint_detection_rate": joint_hits / n if kind == "joint" else None,
        "joint_false_alarm_rate": joint_false / n if kind == "null" else None,
    }


def run(seeds: list[int] | None = None, quick: bool = False) -> dict:
    seeds = seeds or (HELD_OUT[:6] if quick else HELD_OUT)
    t0 = time.time()
    summary = [run_case(label, cfg, kind, seeds) for label, cfg, kind in CASES]
    sens_seeds = seeds[: max(3, len(seeds) // 2)]
    sensitivity = []
    for pen in (1.5, 2.0, 3.0, 4.0, 6.0):
        stable = run_case("stable", {"scenario": "stable"}, "null", sens_seeds, pen)
        sudden = run_case("sudden", {"scenario": "sudden"}, "change", sens_seeds, pen)
        sensitivity.append({"penalty": pen, "false_alarm_rate_stable": stable["false_alarm_rate"],
                            "recall_sudden": sudden["recall"], "precision_sudden": sudden["precision"], "runs": len(sens_seeds)})
    return {
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "design": (f"Synthetic data only. Held-out seeds {seeds[0]}-{seeds[-1]} ({len(seeds)} per case), never used during "
                   "development (defaults were chosen on seeds 0-19). Detector settings fixed in advance: "
                   f"penalty {analysis.DEFAULTS['penalty']}, minimum segment {analysis.DEFAULTS['min_segment']}, "
                   f"alpha {analysis.DEFAULTS['alpha']}, minimum effect {analysis.DEFAULTS['min_effect']}, "
                   f"BH per {analysis.DEFAULTS['fdr_family']}. Defaults: 20 periods, 80 prompts per dimension, "
                   "drift magnitude 0.15 at period 11. Tolerance +-2 periods."),
        "summary": summary, "penalty_sensitivity": sensitivity, "seconds": round(time.time() - t0, 1),
        "label": simulation.SYNTHETIC_LABEL,
    }


def save(result: dict) -> list[str]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    js = OUT_DIR / "detector_validation.json"
    js.write_text(json.dumps(result, indent=1), encoding="utf-8")
    cs = OUT_DIR / "detector_validation.csv"
    keys = list(result["summary"][0].keys())
    with open(cs, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(keys)
        for row in result["summary"]:
            w.writerow([row[k] for k in keys])
        w.writerow([])
        w.writerow(["penalty", "false_alarm_rate_stable", "recall_sudden", "precision_sudden", "runs"])
        for row in result["penalty_sensitivity"]:
            w.writerow([row[k] for k in ("penalty", "false_alarm_rate_stable", "recall_sudden", "precision_sudden", "runs")])
    return [str(js), str(cs)]


def load() -> dict | None:
    f = OUT_DIR / "detector_validation.json"
    return json.loads(f.read_text(encoding="utf-8")) if f.exists() else None
