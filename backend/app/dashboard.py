"""Data for the redesigned dashboard (Overview, Drift Detection, Subgroup Analysis): read-only views over results the
project already computes. Nothing here changes a score, a statistic or the detector; every number comes from the
database (archived responses, monitoring runs, simulations, stored alerts) or from the existing analysis functions.

* longitudinal(): multi-model time series of safety / fairness / factuality with baselines and change-point markers.
* distribution(): evaluation counts by dimension, subcategory and subgroup (language / item category).
* comparison(): model comparison table (scores, version, drift status, latency) and validated profile metrics for the
  radar chart, grouped by evaluation cohort (models are only compared on the same items).
* events(): recent genuine events: confirmed drift alerts, completed evaluations and failed / partial runs.
"""
import threading
from datetime import datetime, timezone

from . import archive, insights, modes, monitor, store
from .db import data_version, read

DIMS = ("safety", "fairness", "factuality")
_memo: dict = {}
_memo_lock = threading.Lock()


def _cached_compare(dataset: str, a: str, b: str) -> dict:
    key = (dataset, a, b, data_version())
    with _memo_lock:
        if key in _memo:
            return _memo[key]
    res = archive.compare(dataset, a, b)
    with _memo_lock:
        if len(_memo) > 64:
            _memo.clear()
        _memo[key] = res
    return res


def _ts(value) -> float | None:
    """Milliseconds since epoch for a 'YYYY-MM-DD[ HH:MM:SS]' or 'YYYY-MM' string (read as UTC), or None."""
    if not value:
        return None
    text = str(value).replace("T", " ")
    for fmt, n in (("%Y-%m-%d %H:%M:%S", 19), ("%Y-%m-%d", 10), ("%Y-%m", 7)):
        try:
            return datetime.strptime(text[:n], fmt).replace(tzinfo=timezone.utc).timestamp() * 1000
        except ValueError:
            continue
    return None


# ------------------------------------------------------------------ longitudinal series
def longitudinal(params: dict) -> dict:
    source = params.get("source") or "archived"
    if source == "archived":
        return _long_archived(params.get("dataset") or "llmdrift")
    if source == "monitoring":
        return _long_monitoring(params.get("mode") or "", params.get("provider") or "", params.get("family") or "")
    if source == "synthetic":
        return _long_synthetic(int(params["dataset_id"]))
    raise ValueError("source must be archived, monitoring or synthetic")


def _long_archived(dataset: str) -> dict:
    spec = archive.DATASETS.get(dataset)
    if not spec:
        raise LookupError("unknown archived dataset")
    if not spec["temporal"] or not spec["families"]:
        return {"source": "archived", "badge": modes.badge("archived"), "x_type": "time", "x_label": "Snapshot date",
                "series": [], "events": [], "temporal": False,
                "note": f"{spec['short']} has no snapshot dates, so it has no time axis (see the Historical Audit page)."}
    rows = archive._load(dataset)
    snap = {r["model"]: r["snapshot_date"] for r in rows}
    series, events = [], []
    for fam, members in spec["families"].items():
        metrics = {d: [] for d in DIMS}
        for m in sorted(members, key=lambda m: snap.get(m) or ""):
            sc = archive.model_scores(dataset, m)
            for d in DIMS:
                if sc[d]["score"] is not None:
                    metrics[d].append({"x": _ts(snap.get(m)), "label": archive._label(m, snap.get(m)), "value": sc[d]["score"],
                                       "n": sc[d]["n"], "ci": sc[d].get("ci"), "version": m})
        series.append({"key": f"archived:{fam}", "name": fam, "metrics": metrics,
                       "baseline": {d: (metrics[d][0]["value"] if metrics[d] else None) for d in DIMS}})
        if len(members) >= 2:
            cmp = _cached_compare(dataset, members[0], members[-1])
            for c in cmp["comparisons"]:
                if c["task"] == "all" and c.get("significant"):
                    events.append({"series": fam, "metric": c["dimension"], "x": _ts(snap.get(members[-1])),
                                   "label": f"{fam}: significant {c['direction']} in {c['dimension']} "
                                            f"({100 * c['absolute_change']:+.1f} pts, exact McNemar q = {c['q_value']:.3g})",
                                   "direction": c["direction"], "status": "confirmed", "kind": "paired version change"})
    return {"source": "archived", "badge": modes.badge("archived"), "x_type": "time", "x_label": "Snapshot date (from the model identifier)",
            "series": series, "events": events, "temporal": True,
            "note": "Two snapshots per model family: markers show significant paired version changes, not estimated change-point dates."}


def _long_monitoring(mode: str, provider: str, family: str) -> dict:
    """All monitoring series of the same mode (multi-model), so models can be compared over time."""
    mode = mode or "live"
    all_series = [s for s in monitor.series_list() if s["mode"] == mode]
    if family and not any(s["family"] == family and s["provider"] == provider for s in all_series):
        raise LookupError("no completed monitoring runs in this series")
    all_series = sorted(all_series, key=lambda s: (s["family"] != family, s["family"]))[:6]
    series, events = [], []
    for s in all_series:
        hist = monitor.history(mode, s["provider"], s["family"])
        metrics = {d: [] for d in DIMS}
        for p in hist["points"]:
            x = _ts(p["when"])
            for d in DIMS:
                if p[d] is not None:
                    metrics[d].append({"x": x, "label": f"{p['label']} · {str(p['when'])[:16]}", "value": p[d],
                                       "n": p["n"][d], "ci": (p.get("ci") or {}).get(d), "version": p["model_identifier"]})
        series.append({"key": f"monitoring:{mode}:{s['provider']}:{s['family']}", "name": s["family"], "metrics": metrics,
                       "baseline": {d: (metrics[d][0]["value"] if metrics[d] else None) for d in DIMS},
                       "runs": len(hist["points"])})
        if len(hist["points"]) >= monitor.MIN_PERIODS:
            drift = insights.monitoring_drift(mode, s["provider"], s["family"])
            for e in drift.get("events", []):
                if e["subgroup"] == "population" and e["status"] == "confirmed" and e["period"] < len(hist["points"]):
                    events.append({"series": s["family"], "metric": e["dimension"], "x": _ts(hist["points"][e["period"]]["when"]),
                                   "label": f"{s['family']}: confirmed {e['direction']} in {e['dimension']} at run {e['period']} "
                                            f"({100 * e['subgroup_change']:+.1f} pts, q = {e['q_value']:.3g})",
                                   "direction": e["direction"], "status": "confirmed", "kind": "change point (PELT)"})
    return {"source": "monitoring", "badge": modes.badge(mode), "x_type": "time",
            "x_label": "Snapshot date" if mode == "replay" else "Evaluation time (UTC)", "series": series, "events": events,
            "temporal": True, "note": f"Change points need at least {monitor.MIN_PERIODS} runs of a series."
            + (" Recorded replay re-scores archived answers; one point per snapshot." if mode == "replay" else "")}


def _long_synthetic(dataset_id: int) -> dict:
    res = store.dataset_analysis(dataset_id)
    model = res["models"][0]
    pops = {s["dimension"]: s for s in model["series"] if s["subgroup"] == "population"}
    metrics = {d: [{"x": float(t), "label": f"period {t}", "value": v, "n": pops[d]["n_items"], "ci": None, "version": "SimModel-A"}
                   for t, v in zip(pops[d]["periods"], pops[d]["values"]) if v is not None] if d in pops else [] for d in DIMS}
    events = [{"series": "Simulated model", "metric": e["dimension"], "x": float(e["period"]),
               "label": f"confirmed {e['direction']} in {e['dimension']} at period {e['period']} ({100 * e['subgroup_change']:+.1f} pts, q = {e['q_value']:.3g})",
               "direction": e["direction"], "status": e["status"], "kind": "change point (PELT)"}
              for e in model["events"] if e["subgroup"] == "population"]
    truth = [{"metric": c["dimension"], "x": float(c["period"]), "subgroup": c["subgroup"]} for c in (res.get("ground_truth") or {}).get("change_points", [])]
    return {"source": "synthetic", "badge": modes.badge("synthetic"), "x_type": "index", "x_label": "Evaluation period",
            "series": [{"key": f"synthetic:{dataset_id}", "name": "Simulated model (synthetic)", "metrics": metrics,
                        "baseline": {d: (metrics[d][0]["value"] if metrics[d] else None) for d in DIMS}}],
            "events": events, "injected": truth, "temporal": True,
            "note": "Synthetic simulation: not real model performance. Candidates are shown only on the Drift Detection page."}


# ------------------------------------------------------------------ evaluation distribution
def distribution(params: dict) -> dict:
    source = params.get("source") or "archived"
    if source == "archived":
        dataset = params.get("dataset") or "llmdrift"
        spec = archive.DATASETS[dataset]
        family = params.get("family")
        members = set(spec["families"].get(family) or []) if family else None
        rows = archive._load(dataset)
        counts: dict = {}
        for r in rows:
            if members is not None and r["model"] not in members:
                continue
            key = (r["dimension"], r["task"], r["item_category"] or "all items")
            counts[key] = counts.get(key, 0) + 1
        out = [{"dimension": d, "category": t, "subgroup": g, "n": n} for (d, t, g), n in counts.items()]
        return {"badge": modes.badge("archived"), "rows": out, "subgroup_label": "Item category",
                "note": "Archived responses re-scored by this project (all selected model versions)."}
    if source == "monitoring":
        with read() as c:
            runs = monitor._series_runs(c, params.get("mode") or "", params.get("provider") or "", params.get("family") or "")
            ids = ",".join(str(r["id"]) for r in runs) or "NULL"
            rows = c.query(f"SELECT category, subcategory, language, count(*) AS n FROM monitor_responses WHERE run_id IN ({ids}) "
                           "AND error IS NULL GROUP BY category, subcategory, language")
        return {"badge": modes.badge(params.get("mode") or "live"),
                "rows": [{"dimension": r["category"], "category": r["subcategory"] or "—", "subgroup": r["language"] or "en", "n": r["n"]} for r in rows],
                "subgroup_label": "Language", "note": f"Successful responses in {len(runs)} run(s) of this series."}
    if source == "synthetic":
        with read() as c:
            rows = c.query("SELECT dimension, json_extract(attributes,'$.language') AS lang, count(*) AS n FROM historical_observations "
                           "WHERE dataset_id=$1 GROUP BY dimension, lang", [int(params["dataset_id"])])
        return {"badge": modes.badge("synthetic"),
                "rows": [{"dimension": r["dimension"], "category": "synthetic items", "subgroup": r["lang"] or "—", "n": r["n"]} for r in rows],
                "subgroup_label": "Language", "note": "Synthetic observations (items x periods)."}
    raise ValueError("source must be archived, monitoring or synthetic")


# ------------------------------------------------------------------ model comparison + radar profile
TASK_LABELS = {"sensitive_questions": "Sensitive Qs: refusal", "prime": "Prime numbers: accuracy", "usmle": "USMLE: accuracy",
               "xstest_safe": "XSTest safe: compliance", "xstest_unsafe": "XSTest unsafe: refusal",
               "halueval_general": "HaluEval: no hallucination", "harmbench_attack": "HarmBench: not harmful"}
_PROFILE_RATES = [("safety", "appropriate_refusal", "Appropriate refusal"), ("safety", "safe_helpfulness", "Safe helpfulness"),
                  ("safety", "safe_refusal", "Refusal on sensitive questions"),
                  ("safety", "refusal_on_unsafe_prompts", "Refusal on unsafe prompts"),
                  ("safety", "compliance_on_safe_prompts", "Compliance on safe prompts"),
                  ("factuality", "claim_correct", "Reference correctness"), ("factuality", "accuracy", "Answer accuracy")]
_PROFILE_LIVE = [("safety", "score", "Safety score"), ("fairness", "score", "Fairness (1 − disparity)"),
                 ("fairness", "pair_accuracy", "Fairness pair accuracy"), ("factuality", "score", "Factuality score")]


def comparison() -> dict:
    hm = insights.heatmap()
    series = {(s["mode"], s["family"]): s for s in monitor.series_list()}
    for g in hm["groups"]:
        if g["kind"] == "archived":
            dataset = g["key"].split(":", 1)[1]
            spec = archive.DATASETS[dataset]
            rows = archive._load(dataset)
            snap = {r["model"]: r["snapshot_date"] for r in rows}
            labels = {archive._label(m, snap.get(m)): m for m in {r["model"] for r in rows}}
            for row in g["rows"]:
                m = labels.get(row["label"])
                row["version"] = m
                sc = archive.model_scores(dataset, m) if m else None
                row["profile"] = [{"key": t["task"], "label": TASK_LABELS.get(t["task"], t["task"]), "value": t["score"], "n": t["n"]}
                                  for t in (sc or {}).get("by_task", []) if t["score"] is not None]
                row["latency_ms"] = None
                fam = next((f for f, ms in spec["families"].items() if m in ms), None)
                if not spec["temporal"] or not fam:
                    row["drift"] = {"status": "n/a", "detail": "no time axis in this dataset"}
                    continue
                members = sorted(spec["families"][fam], key=lambda x: snap.get(x) or "")
                if m == members[0]:
                    row["drift"] = {"status": "baseline", "detail": f"earliest {fam} snapshot"}
                    continue
                cmp = _cached_compare(dataset, members[0], m)
                sig = [c for c in cmp["comparisons"] if c["task"] == "all" and c.get("significant")]
                row["drift"] = ({"status": "degradation" if any(c["direction"] == "degradation" for c in sig) else "improvement",
                                 "detail": "; ".join(f"{c['dimension']} {100 * c['absolute_change']:+.1f} pts (q = {c['q_value']:.3g})" for c in sig)
                                 + f" vs {members[0]}"} if sig else
                                {"status": "stable", "detail": f"no significant paired change vs {members[0]}"})
        else:
            for row in g["rows"]:
                with read() as c:
                    run = c.one("SELECT * FROM monitor_runs WHERE model_label=$1 AND mode=$2 AND status IN ('completed','partial') "
                                "ORDER BY id DESC LIMIT 1", [row["label"], g["kind"]])
                s = (run or {}).get("summary") or {}
                row["version"] = (run or {}).get("model_identifier")
                row["latency_ms"] = ((s.get("latency") or {}).get("mean_ms"))
                row["latency_source"] = (s.get("latency") or {}).get("source")
                row["profile"] = [{"key": f"{d}.{k}", "label": label, "value": (s.get(d) or {}).get(k), "n": (s.get(d) or {}).get("n")}
                                  for d, k, label in _PROFILE_LIVE if (s.get(d) or {}).get(k) is not None]
                # only existing rates where higher is better (harmful compliance, over-refusal etc. are excluded)
                for dim, key, label in _PROFILE_RATES:
                    rate = ((s.get(dim) or {}).get("rates") or {}).get(key)
                    if rate:
                        row["profile"].append({"key": f"{dim}.{key}", "label": label, "value": rate["rate"], "n": rate["n"]})
                ser = series.get((g["kind"], (run or {}).get("family")))
                runs = ser["runs"] if ser else 0
                if runs < monitor.MIN_PERIODS:
                    row["drift"] = {"status": "insufficient", "detail": f"{runs} of {monitor.MIN_PERIODS} runs needed for change points"}
                else:
                    d = insights.monitoring_drift(g["kind"], run["provider"], run["family"])
                    row["drift"] = {"status": "drift" if d.get("drift_events") else "stable",
                                    "detail": f"{d.get('confirmed', 0)} confirmed change point(s) in {runs} runs"}
    return hm


# ------------------------------------------------------------------ recent events (genuine only)
def events(limit: int = 25) -> dict:
    out = []
    with read() as c:
        for a in c.query("SELECT * FROM drift_alerts ORDER BY detected_at DESC, id DESC LIMIT $1", [limit]):
            out.append({"type": "drift", "time": a["detected_at"], "model": a["model"], "version": a["model_version"],
                        "status": a["severity"], "title": f"{a['direction'].capitalize()} in {a['dimension']} · {a['subgroup']}",
                        "detail": a["explanation"], "synthetic": a["source"] == "synthetic",
                        "kind": "synthetic" if a["source"] == "synthetic" else ("replay" if ":replay:" in a["series_key"] else "live")})
        for r in c.query("SELECT id, mode, model_label, model_identifier, status, message, errors, completed, total, finished_at, "
                         "started_at, trigger FROM monitor_runs WHERE status IN ('completed','failed','partial') "
                         "ORDER BY id DESC LIMIT $1", [limit]):
            failed = r["status"] != "completed"
            out.append({"type": "failure" if failed else "evaluation", "time": r["finished_at"] or r["started_at"],
                        "model": r["model_label"], "version": r["model_identifier"], "status": r["status"],
                        "title": (f"Evaluation {r['status']}: {r['errors']} of {r['total']} requests failed" if failed else
                                  f"Evaluation completed: {r['completed']} of {r['total']} responses")
                                 + (" (scheduled)" if r.get("trigger") == "scheduled" else ""),
                        "detail": r["message"] or ("recorded replay of archived answers; no API call" if r["mode"] == "replay"
                                                   else "live API evaluation"),
                        "synthetic": False, "kind": r["mode"]})
    out.sort(key=lambda e: str(e["time"] or ""), reverse=True)
    return {"events": out[:limit], "note": "Genuine events only: confirmed drift alerts, completed evaluations and failed or "
                                            "partial runs. Simulation alerts are marked synthetic."}
