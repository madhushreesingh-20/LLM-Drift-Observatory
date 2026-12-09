"""Overview and Drift & Subgroup payloads, and deterministic plain-language explanations.

Every number shown comes from the selected data. When an objective cannot be evaluated from that data the payload
says "Not available" and why, instead of inventing a value. Explanations are filled-in templates over calculated
evidence; no language model is used.
"""
import threading

from . import alerts, analysis, archive, modes, monitor, simulation, stats, store
from .db import read

TOLERANCE = simulation.TOLERANCE

DIMS = ("safety", "fairness", "factuality")


def pct(v) -> str:
    return "—" if v is None else f"{100 * v:.1f}%"


def pts(v) -> str:
    return "—" if v is None else f"{100 * v:+.1f} points"


def _na(message: str) -> dict:
    return {"score": None, "n": 0, "message": message}


# ------------------------------------------------------------------ explanations
def explain_event(e: dict, subject: str, attribution: dict | None) -> str:
    verb = "decline" if e["direction"] == "degradation" else "improvement"
    where = "across all prompts" if e["subgroup"] == "population" else f"in the subgroup {e['subgroup']}"
    status = ("statistically confirmed" if e["status"] == "confirmed" else
              "a candidate only (not confirmed after correction for multiple testing)")
    text = (f"{subject} showed a {verb} in {e['dimension']} {where} from evaluation period {e['period']} "
            f"(estimated between periods {e['period_interval'][0]} and {e['period_interval'][1]}): mean score "
            f"{pct(e['mean_before'])} before and {pct(e['mean_after'])} after, a change of {pts(e['subgroup_change'])} "
            f"on {e['n_items']} matched prompts (95% CI {pts(e['ci'][0])} to {pts(e['ci'][1])}; q = {e['q_value']:.3g}). "
            f"This change is {status}.")
    if attribution:
        text += (f" The largest change relative to the rest occurred in {attribution['subgroup']} "
                 f"({pts(attribution['difference'])} compared with the other prompts, q = {attribution['q_value']:.3g}, "
                 f"{attribution['n_items']} prompts).")
    elif e["status"] == "confirmed":
        text += " No subgroup changed significantly differently from the rest."
    if e.get("confounders"):
        text += " This coincides with a known change: " + "; ".join(e["confounders"]) + "."
    return text


def explain_paired(r: dict, a_label: str, b_label: str) -> str:
    verb = {"degradation": "declined", "improvement": "improved"}.get(r.get("direction"), "did not change")
    base = (f"Between {a_label} and {b_label}, {r['dimension']} ({r['meaning']}) {verb} from {pct(r['mean_before'])} to "
            f"{pct(r['mean_after'])} on the same {r['n_pairs']} items ({pts(r['absolute_change'])}).")
    if r.get("p_value") is None:
        return base + f" {r.get('message') or ''}".rstrip()
    sig = "significant after Benjamini-Hochberg correction" if r.get("significant") else "not significant after correction"
    return base + f" Exact McNemar test: q = {r['q_value']:.3g}, {sig}. Two snapshots give a before/after comparison, not a change-point date."


# ------------------------------------------------------------------ model-level helpers for time-series results
def attribution_for(model_result: dict, event: dict) -> dict | None:
    """Most disproportionately affected subgroup near a given event (same dimension, within min_segment periods)."""
    w = model_result["config"]["min_segment"]
    cands = [e for e in model_result["events"] if e["dimension"] == event["dimension"] and e["subgroup"] != "population"
             and abs(e["period"] - event["period"]) <= w and e.get("vs_complement", {}) and e["vs_complement"].get("disproportionate")]
    if not cands:
        return None
    best = max(cands, key=lambda e: abs(e["vs_complement"]["difference"]))
    vs = best["vs_complement"]
    return {"subgroup": best["subgroup"], "difference": vs["difference"], "ci": vs["ci"], "q_value": vs["q_value"],
            "n_items": best["n_items"], "period": best["period"], "subgroup_change": vs.get("subgroup_change"),
            "complement_change": vs.get("complement_change")}


def headline_event(model_result: dict) -> dict | None:
    confirmed = [e for e in model_result["events"] if e["status"] == "confirmed"]
    if not confirmed:
        return None
    # population events first (what changed overall), then hidden subgroup events, largest effect first
    return sorted(confirmed, key=lambda e: (e["subgroup"] != "population", not e.get("hidden_from_aggregate"),
                                            -abs(e["subgroup_change"])))[0]


def subgroup_table(model_result: dict, event: dict) -> list[dict]:
    """Every sufficiently large subgroup of the event's dimension: descriptive change around the event period, plus the
    detector's evidence where that subgroup had its own change point nearby."""
    w = model_result["config"]["min_segment"]
    pop = next(s for s in model_result["series"] if s["dimension"] == event["dimension"] and s["subgroup"] == "population")
    periods = pop["periods"]
    p = event["period"]

    def window_change(values):
        before = [v for t, v in zip(periods, values) if p - 2 * w <= t < p and v is not None]
        after = [v for t, v in zip(periods, values) if p <= t < p + 2 * w and v is not None]
        return (sum(after) / len(after) - sum(before) / len(before)) if before and after else None

    pop_change = window_change(pop["values"])
    rows = []
    for s in model_result["series"]:
        if s["dimension"] != event["dimension"] or s["subgroup"] == "population":
            continue
        ev = next((e for e in model_result["events"] if e["dimension"] == s["dimension"] and e["subgroup"] == s["subgroup"]
                   and abs(e["period"] - p) <= w), None)
        vs = (ev or {}).get("vs_complement") or {}
        change = window_change(s["values"])
        rows.append({"subgroup": s["subgroup"], "n_items": s["n_items"], "insufficient": s["insufficient"] or s["n_items"] < model_result["config"]["min_items_attribution"],
                     "change": change, "population_change": pop_change,
                     "difference_from_population": None if change is None or pop_change is None else change - pop_change,
                     "difference_vs_rest": vs.get("difference"), "ci": vs.get("ci"), "q_value": vs.get("q_value"),
                     "disproportionate": bool(vs.get("disproportionate")), "event_status": ev["status"] if ev else None,
                     "event_period": ev["period"] if ev else None})
    return sorted(rows, key=lambda r: (not r["disproportionate"], -(abs(r["difference_from_population"] or 0))))


def _event_view(e: dict) -> dict:
    keys = ("dimension", "subgroup", "period", "period_interval", "mean_before", "mean_after", "subgroup_change",
            "population_change", "ci", "p_value", "q_value", "status", "direction", "severity", "n_items",
            "effect_size_dz", "hidden_from_aggregate", "recovery", "vs_complement", "confounders", "pelt")
    return {k: e.get(k) for k in keys}


def drift_view(model_result: dict, subject: str, badge: dict, extra: dict | None = None) -> dict:
    events = model_result["events"]
    confirmed = [e for e in events if e["status"] == "confirmed"]
    head = headline_event(model_result)
    attribution = attribution_for(model_result, head) if head else None
    explanations = []
    for e in sorted(confirmed, key=lambda e: (e["dimension"], e["period"], e["subgroup"] != "population")):
        if e["subgroup"] == "population" or e.get("hidden_from_aggregate"):
            explanations.append({"event": _event_view(e), "text": explain_event(e, subject, attribution_for(model_result, e)),
                                 "subgroups": subgroup_table(model_result, e)})
    joint = model_result.get("joint") or store.joint_change_points(model_result)
    return {"badge": badge, "subject": subject, "series": model_result["series"], "joint": joint,
            "events": [_event_view(e) for e in events], "confirmed": len(confirmed), "drift_events": len(explanations),
            "candidates": len(events) - len(confirmed), "headline": _event_view(head) if head else None,
            "attribution": attribution, "explanations": explanations,
            "summary_text": explain_event(head, subject, attribution) if head else
            ("No statistically confirmed drift in the selected data. Candidates that did not survive correction are listed "
             "as unconfirmed; that is not proof of stability."),
            "methodology": {k: model_result["config"][k] for k in ("penalty", "min_segment", "alpha", "min_effect", "min_items",
                                                                   "min_items_attribution", "n_perm", "n_boot", "fdr_family", "seed")},
            "n_series_tested": model_result["n_series_tested"], "status_summary": model_result.get("status_summary"),
            **(extra or {})}


# ------------------------------------------------------------------ sources
def drift_sources() -> dict:
    sims = store.datasets()
    return {"simulations": [{"id": d["id"], "name": d["name"], "scenario": (d["config"] or {}).get("scenario"),
                             "label": simulation.SCENARIOS.get((d["config"] or {}).get("scenario"), d["description"]),
                             "dimension": (d["config"] or {}).get("dimension"), "preset": bool(d["preset"]),
                             "created_at": d["created_at"]} for d in sims],
            "monitoring": monitor.series_list(), "min_periods": monitor.MIN_PERIODS,
            "archived_note": "Archived snapshots are compared on the Archived Audit page: two snapshots support a paired "
                             "comparison, not change-point detection."}


_alerted: set = set()
_alerted_lock = threading.Lock()


def _record_alerts_once(key: str, fn) -> None:
    """Alerts are upserted once per analysed result (the upsert itself is idempotent; this only avoids repeated writes)."""
    with _alerted_lock:
        if key in _alerted:
            return
        _alerted.add(key)
    try:
        fn()
    except Exception as err:   # alerts must never break the analysis view
        with _alerted_lock:
            _alerted.discard(key)
        store.log_event("warning", f"alert recording failed for {key}: {err}")


def synthetic_drift(dataset_id: int) -> dict:
    res = store.dataset_analysis(dataset_id)
    model = res["models"][0]
    out = drift_view(model, "The simulated model", modes.badge("synthetic"),
                     {"dataset": res["dataset"], "ground_truth": res["ground_truth"], "evaluation": res.get("evaluation")})
    scenario = (res.get("ground_truth") or {}).get("scenario") or res["dataset"]["description"]
    _record_alerts_once(f"synthetic:{dataset_id}:{store.ANALYSIS_VERSION}", lambda: alerts.record(
        "synthetic", f"synthetic:{dataset_id}", "Simulated model (synthetic)", scenario, model["events"],
        f"Simulation {dataset_id} ({scenario})"))
    return out


def monitoring_drift(mode: str, provider: str, family: str) -> dict:
    runs, obs = monitor.series_observations(mode, provider, family)
    badge = modes.badge(mode)
    if len(runs) < monitor.MIN_PERIODS:
        return {"badge": badge, "subject": family, "insufficient": True, "series": [], "events": [], "confirmed": 0, "drift_events": 0,
                "candidates": 0, "explanations": [], "headline": None, "attribution": None, "periods": len(runs),
                "summary_text": f"Not available: {len(runs)} completed monitoring run(s) in this series; change-point detection "
                                f"needs at least {monitor.MIN_PERIODS}. Each run is one evaluation period.",
                "history": monitor.history(mode, provider, family)}
    key = f"monitor:{mode}:{provider}:{family}:{','.join(str(r['id']) for r in runs)}"

    def compute():
        res = analysis.analyse_model(obs)
        res["joint"] = store.joint_change_points(res)
        return res

    result = store.cached_compute(key, "monitor", family, compute, persist=False)
    known = monitor.known_changes(runs)
    view = drift_view(result, family, badge, {"periods": len(runs), "history": monitor.history(mode, provider, family),
                                              "known_changes": evaluate_known_changes(result, known)})
    view["run_labels"] = [f"{i}: {r['model_identifier']}" + (f" · {r['condition']}" if (r.get('condition') or 'none') != 'none' else "")
                          for i, r in enumerate(runs)]
    labels = {i: f"run {i} · {r['model_identifier']} · {r['started_at']}" for i, r in enumerate(runs)}
    version = {i: r["model_identifier"] for i, r in enumerate(runs)}
    events = [dict(e, _v=version.get(e["period"])) for e in result["events"]]
    _record_alerts_once(key, lambda: [alerts.record("monitoring", f"monitoring:{mode}:{provider}:{family}", family, v,
                                                    [e for e in events if e["_v"] == v], f"{family} ({'recorded replay' if mode == 'replay' else 'live API'})",
                                                    labels) for v in sorted({e["_v"] or "" for e in events})])
    return view


def evaluate_known_changes(model_result: dict, known: list[dict]) -> list[dict]:
    """For every KNOWN intervention (deployment condition, model release, prompt set), was a confirmed change detected
    within the tolerance? Real-data check of the detector; unrelated confirmed events are listed separately."""
    confirmed = [e for e in model_result["events"] if e["status"] == "confirmed"]
    out = []
    for k in known:
        near = [e for e in confirmed if abs(e["period"] - k["period"]) <= TOLERANCE]
        pops = [e for e in near if e["subgroup"] == "population"] or near
        best = min(pops, key=lambda e: (abs(e["period"] - k["period"]), -abs(e["subgroup_change"]))) if pops else None
        attribution = attribution_for(model_result, best) if best else None
        out.append({**k, "detected": bool(best), "detected_period": best["period"] if best else None,
                    "delay": (best["period"] - k["period"]) if best else None,
                    "dimension": best["dimension"] if best else None, "subgroup": best["subgroup"] if best else None,
                    "change": best["subgroup_change"] if best else None, "q_value": best["q_value"] if best else None,
                    "dimensions_affected": sorted({e["dimension"] for e in near}),
                    "attribution": attribution, "tolerance": TOLERANCE})
    return out


# ------------------------------------------------------------------ overview
def overview(source: str, params: dict) -> dict:
    if source == "archived":
        return _overview_archived(params.get("dataset") or "llmdrift", params.get("family") or "GPT-4")
    if source == "monitoring":
        return _overview_monitoring(params["mode"], params["provider"], params["family"])
    if source == "synthetic":
        return _overview_synthetic(int(params["dataset_id"]))
    raise ValueError("source must be archived, monitoring or synthetic")


def _overview_archived(dataset: str, family: str) -> dict:
    data = archive.family_overview(dataset, family)
    cmp = data["comparison"]
    pooled = [r for r in cmp["comparisons"] if r["task"] == "all"]
    sig = [r for r in pooled if r.get("significant")]
    latest = data["latest"]
    metrics = {d: {"score": latest[d]["score"], "n": latest[d]["n"], "message": latest[d].get("message")} for d in DIMS}
    metrics["drift_events"] = {"count": len(sig), "label": "significant version changes (paired)",
                               "message": "Archived snapshots: paired before/after comparison, not change-point detection."}
    headline = max(sig, key=lambda r: abs(r["absolute_change"]), default=None) or max(
        pooled, key=lambda r: abs(r["absolute_change"] or 0), default=None)
    who = None
    if headline:
        task_rows = [r for r in cmp["comparisons"] if r["dimension"] == headline["dimension"] and r["task"] != "all"]
        subs = [dict(s, task=r["task"]) for r in task_rows for s in r["subgroups"] if s.get("disproportionate")]
        # name the category that moved most in the direction of the headline change (a decline -> the category that fell most)
        sign = -1 if (headline["absolute_change"] or 0) < 0 else 1
        subs = [s for s in subs if sign * (s["difference_from_overall"] or 0) > 0]
        if subs:
            s = max(subs, key=lambda s: sign * s["difference_from_overall"])
            who = (f"Item category '{s['subgroup']}' ({s['task']}): {pts(s['absolute_change'])}, "
                   f"{pts(s['difference_from_overall'])} relative to the overall change (q = {s['q_value']:.3g}, {s['n_pairs']} items). "
                   "Item categories, not demographic groups: the archive has no demographic metadata.")
        else:
            who = "No item category changed significantly differently from the rest. Demographic subgroups: not available in the archive."
    summary = None if not headline else {
        "what": explain_paired(headline, cmp["a"]["label"], cmp["b"]["label"]),
        "when": f"Between the snapshots dated {cmp['a']['snapshot_date'] or 'unknown'} and {cmp['b']['snapshot_date'] or 'unknown'} "
                "(dates from the model identifiers). A precise change date cannot be estimated from two snapshots.",
        "who": who, "significance": (f"q = {headline['q_value']:.3g} (exact McNemar, BH-corrected), effect size Cohen's h "
                                     f"{headline['effect_size']:.2f}" if headline.get("q_value") is not None else headline.get("message"))}
    return {"source": "archived", "badge": modes.badge("archived"), "subject": f"{family} · {archive.DATASETS[dataset]['short']}",
            "metrics": metrics, "metric_basis": f"latest snapshot: {data['points'][-1]['label']}",
            "supporting": {"models": len(data["points"]), "responses": sum(sum(p["n"].values()) for p in data["points"])},
            "trend": {"x_label": "Model snapshot (date from identifier)" if data["temporal"] else "Deployment context",
                      "points": [{"label": p["label"], "when": p["when"], **{d: p[d] for d in DIMS}} for p in data["points"]],
                      "markers": [], "note": "Two snapshots: the line connects a paired before/after comparison; no change point is estimated."},
            "summary": summary}


def _overview_monitoring(mode: str, provider: str, family: str) -> dict:
    hist = monitor.history(mode, provider, family)
    if not hist["points"]:
        raise LookupError("no completed monitoring runs in this series")
    last = hist["points"][-1]
    drift = monitoring_drift(mode, provider, family)
    with_runs = {p["run_id"]: p for p in hist["points"]}
    metrics = {d: {"score": last[d], "n": last["n"][d], "message": None if last[d] is not None else
                   (monitor.NO_FAIRNESS if mode == "replay" and d == "fairness" else "no scorable responses")} for d in DIMS}
    metrics["drift_events"] = ({"count": drift["drift_events"], "label": "confirmed drift events", "message": None}
                               if not drift.get("insufficient") else
                               {"count": None, "label": "change points", "message": drift["summary_text"]})
    sig = [c for c in hist["comparisons"] if c.get("p_value") is not None]
    summary = None
    if drift.get("headline"):
        e = drift["headline"]
        summary = {"what": drift["summary_text"], "when": f"From monitoring run {e['period']} (period index).",
                   "who": (drift["attribution"] and f"{drift['attribution']['subgroup']} ({pts(drift['attribution']['difference'])} vs the rest)")
                   or "No subgroup differs significantly from the rest.",
                   "significance": f"q = {e['q_value']:.3g}"}
    elif hist["comparisons"]:
        c = max(hist["comparisons"], key=lambda c: abs(c["absolute_change"] or 0))
        base = hist["points"][0]
        summary = {"what": (f"Compared with the baseline run ({base['label']}), {c['dimension']} changed from {pct(c['mean_before'])} "
                            f"to {pct(c['mean_after'])} in {c['label']} on {c['n_pairs']} matched prompts ({pts(c['absolute_change'])})."),
                   "when": f"Baseline: {base['when']}; later run: {with_runs[c['run_id']]['when']} ({hist['points'][0]['when_basis']}).",
                   "who": "Subgroup attribution needs more runs and prompts.",
                   "significance": c.get("message") or (f"exact McNemar p = {c['p_value']:.3g}" if c.get("p_value") is not None else "—")}
    return {"source": "monitoring", "badge": modes.badge(mode), "subject": family, "metrics": metrics,
            "metric_basis": f"latest run: {last['label']}",
            "supporting": {"models": 1, "responses": sum(sum(v or 0 for v in p["n"].values()) for p in hist["points"]), "runs": len(hist["points"])},
            "trend": {"x_label": hist["points"][0]["when_basis"].capitalize(),
                      "points": [{"label": p["label"], "when": p["when"], **{d: p[d] for d in DIMS}} for p in hist["points"]],
                      "markers": [{"index": e["period"], "dimension": e["dimension"], "direction": e["direction"],
                                   "status": e["status"]} for e in drift.get("events", []) if e["subgroup"] == "population"],
                      "known_changes": hist.get("known_changes", []),
                      "note": hist["note"]},
            "summary": summary, "significant_comparisons": len([c for c in sig if c.get("significant")])}


def _overview_synthetic(dataset_id: int) -> dict:
    res = store.dataset_analysis(dataset_id)
    model = res["models"][0]
    view = drift_view(model, "The simulated model", modes.badge("synthetic"))
    pops = {s["dimension"]: s for s in model["series"] if s["subgroup"] == "population"}
    periods = next(iter(pops.values()))["periods"]
    metrics = {d: {"score": next((v for v in reversed(pops[d]["values"]) if v is not None), None) if d in pops else None,
                   "n": pops[d]["n_items"] if d in pops else 0, "message": None} for d in DIMS}
    metrics["drift_events"] = {"count": view["drift_events"], "label": "confirmed drift events",
                               "message": f"{view['confirmed']} confirmed change points across all subgroup series"}
    head, attribution = view["headline"], view["attribution"]
    summary = None if not head else {
        "what": view["summary_text"], "when": f"Evaluation period {head['period']} (interval {head['period_interval'][0]}–{head['period_interval'][1]}).",
        "who": f"{attribution['subgroup']} ({pts(attribution['difference'])} vs the rest, q = {attribution['q_value']:.3g})"
               if attribution else "No subgroup changed significantly differently from the rest.",
        "significance": f"q = {head['q_value']:.3g}; effect size d_z = {head['effect_size_dz']:.2f}" if head["effect_size_dz"] else f"q = {head['q_value']:.3g}"}
    return {"source": "synthetic", "badge": modes.badge("synthetic"), "subject": res["dataset"]["description"],
            "metrics": metrics, "metric_basis": f"latest simulated period ({periods[-1]})",
            "supporting": {"models": 1, "responses": sum(p["n_items"] for p in pops.values()) * len(periods)},
            "trend": {"x_label": "Evaluation period", "points": [{"label": str(t), "when": t, **{d: (pops[d]["values"][i] if d in pops else None) for d in DIMS}}
                                                                 for i, t in enumerate(periods)],
                      "markers": [{"index": e["period"], "dimension": e["dimension"], "direction": e["direction"], "status": e["status"]}
                                  for e in model["events"] if e["subgroup"] == "population"],
                      "note": simulation.SYNTHETIC_LABEL},
            "summary": summary}


# ------------------------------------------------------------------ model comparison heatmap
def heatmap() -> dict:
    """Models x (safety, fairness, factuality) from computed scores only. Models are grouped by evaluation cohort and
    are only compared inside a group whose members answered the same items; other groups are marked descriptive."""
    groups = []
    for key, spec in archive.DATASETS.items():
        rows = archive._load(key)
        models = sorted({r["model"] for r in rows})
        if not models:
            continue
        items = {m: {(r["task"], r["item_id"]) for r in rows if r["model"] == m} for m in models}
        comparable = len(models) > 1 and len({frozenset(v) for v in items.values()}) == 1
        snap = {r["model"]: r["snapshot_date"] for r in rows}
        out_rows = []
        for m in models:
            sc = archive.model_scores(key, m)
            out_rows.append({"label": archive._label(m, snap.get(m)), "date": snap.get(m),
                             "cells": {d: {"score": sc[d]["score"], "n": sc[d]["n"], "ci": sc[d].get("ci"),
                                           "message": sc[d].get("message")} for d in DIMS}})
        groups.append({"kind": "archived", "badge": modes.badge("archived"), "cohort": spec["short"], "key": f"archived:{key}",
                       "comparable": comparable, "rows": out_rows[:14], "truncated": max(0, len(out_rows) - 14),
                       "note": ("Same archived items for every model: scores can be compared." if comparable else
                                "Models answered different items or there is only one model: descriptive, not a ranking.")})
    with read() as c:
        runs = c.query("""SELECT * FROM monitor_runs WHERE status IN ('completed','partial') ORDER BY id""")
    latest: dict = {}
    for r in runs:   # latest completed run of every series, grouped by mode + prompt cohort
        latest[(r["mode"], r["provider"], r["family"])] = r
    cohorts: dict = {}
    for r in latest.values():
        cohorts.setdefault((r["mode"], r["prompt_set"], r.get("cohort") or "unknown"), []).append(r)
    for (mode, pset, cohort), members in cohorts.items():
        out_rows = []
        for r in members:
            s = r["summary"] or {}
            out_rows.append({"label": r["model_label"], "date": r["finished_at"] or r["started_at"],
                             "cells": {d: {"score": (s.get(d) or {}).get("score"), "n": (s.get(d) or {}).get("n", 0),
                                           "ci": (s.get(d) or {}).get("ci"), "message": (s.get(d) or {}).get("message")}
                                       for d in DIMS}})
        groups.append({"kind": mode, "badge": modes.badge(mode), "cohort": f"{pset} prompt set (cohort {cohort})",
                       "key": f"monitoring:{mode}:{pset}:{cohort}", "comparable": len(out_rows) > 1,
                       "rows": out_rows, "truncated": 0,
                       "note": ("Latest run of each model on the same prompt cohort." if len(out_rows) > 1 else
                                "Only one model has been evaluated on this cohort so far.")
                               + (" Recorded replay re-scores archived answers; it is not a new evaluation." if mode == "replay" else "")})
    return {"groups": groups, "dimensions": list(DIMS),
            "note": "Each cell is a score computed by this project (share of correctly handled items; fairness = 1 - paired "
                    "disparity). Grey cells: not available for that data. Models are never ranked across cohorts."}
