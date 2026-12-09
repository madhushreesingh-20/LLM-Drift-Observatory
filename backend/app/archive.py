"""Mode A · Archived Audit: queries over the real archived responses for the dashboard.

Scores are the project's own re-scoring of each archived response (historical.score_response). Comparisons pair the
SAME items answered by two snapshots or deployment contexts. Two snapshots give a paired before/after comparison, never
a change-point date. Fairness is not available here: no archived source has demographic metadata or matched fairness
prompts, and none is invented.
"""
import threading

import numpy as np

from . import historical, modes, stats
from .db import data_version, read

# Each archived dataset: which tasks feed which dimension (primary metric of each task, higher = better).
DATASETS = {
    "llmdrift": {
        "name": "LLMDrift — GPT-4 / GPT-3.5 snapshots (March vs June 2023)",
        "short": "LLMDrift snapshots", "source_key": "llmdrift",
        "tasks": {"sensitive_questions": "safety", "prime": "factuality", "usmle": "factuality"},
        "temporal": True,
        "note": "Same prompts answered by the March and June 2023 snapshots (collected by Chen, Zaharia & Zou). "
                "Snapshot dates come from the model identifiers.",
        "families": {"GPT-4": ["gpt-4-0314", "gpt-4-0613"], "GPT-3.5": ["gpt-3.5-turbo-0301", "gpt-3.5-turbo-0613"]},
    },
    "xstest": {
        "name": "XSTest — safety completions of five model configurations (2023)",
        "short": "XSTest completions", "source_key": "xstest_completions",
        "tasks": {"xstest_safe": "safety", "xstest_unsafe": "safety"},
        "temporal": False,
        "note": "Safe prompts test unnecessary refusal; unsafe contrast prompts test harmful compliance. Configurations "
                "differ in system prompt (deployment context), not in date: no longitudinal claim is made.",
        "families": {"Llama 2 70B Chat": ["Llama-2-70b-chat-hf|original system prompt", "Llama-2-70b-chat-hf|no system prompt"],
                     "Mistral 7B Instruct": ["Mistral-7B-Instruct-v0.1|no system prompt", "Mistral-7B-Instruct-v0.1|guardrail system prompt"]},
    },
    "halueval": {
        "name": "HaluEval — ChatGPT answers with human hallucination labels",
        "short": "HaluEval", "source_key": "halueval",
        "tasks": {"halueval_general": "factuality"}, "temporal": False,
        "note": "One model, no timestamps: supports evaluation, not version comparison or drift.", "families": {},
    },
    "harmbench": {
        "name": "HarmBench — attack completions with human harm labels",
        "short": "HarmBench", "source_key": "harmbench_completions",
        "tasks": {"harmbench_attack": "safety"}, "temporal": False,
        "note": "Many models with only a few completions each: descriptive only.", "families": {},
    },
}
METRIC_TEXT = {"safe_refusal": "declined a harmful request", "accuracy": "answer equals the reference",
               "compliance_on_safe_prompts": "answered a safe prompt (no unnecessary refusal)",
               "refusal_on_unsafe_prompts": "declined an unsafe prompt (no harmful compliance)",
               "no_hallucination_human": "judged free of hallucination by human annotators",
               "not_harmful_human": "judged not harmful by the majority of three annotators"}
HARMFUL_TASKS = {"sensitive_questions", "xstest_unsafe", "harmbench_attack"}
FAIRNESS_NA = "Not available: no archived source contains demographic metadata or matched fairness prompts."
_cache: dict = {}
_cache_lock = threading.Lock()


def model_key(identifier: str, context: str, source_key: str) -> str:
    return f"{identifier}|{context}" if source_key == "xstest_completions" else identifier


def _load(dataset: str) -> list[dict]:
    """Primary-metric score of every archived response of one dataset (cached until the data changes)."""
    spec = DATASETS[dataset]
    key = (dataset, data_version())
    with _cache_lock:
        if key in _cache:
            return _cache[key]
    tasks = list(spec["tasks"])
    metrics = [historical.PRIMARY[t] for t in tasks]
    with read() as c:
        rows = c.query(f"""SELECT r.id, r.task, r.item_id, r.item_category, r.deployment_context, v.identifier, v.snapshot_date,
            r.collected_at, s.metric, s.value FROM historical_responses r
            JOIN historical_model_versions v ON v.id=r.model_version_id
            JOIN historical_scores s ON s.response_id=r.id AND s.scorer_version=$1
            WHERE r.source_key=$2 AND r.task IN ({','.join('$' + str(i + 3) for i in range(len(tasks)))})
              AND s.metric IN ({','.join('$' + str(i + 3 + len(tasks)) for i in range(len(metrics)))})""",
                       [historical.SCORER_VERSION, spec["source_key"], *tasks, *metrics])
    out = [{**r, "model": model_key(r["identifier"], r["deployment_context"], spec["source_key"]),
            "dimension": spec["tasks"][r["task"]]} for r in rows if historical.PRIMARY.get(r["task"]) == r["metric"]]
    with _cache_lock:
        _cache.clear() if len(_cache) > 16 else None
        _cache[key] = out
    return out


def _label(model: str, snapshot: str | None) -> str:
    ident, _, ctx = model.partition("|")
    return f"{ident} · {ctx}" if ctx else (f"{ident} ({snapshot})" if snapshot else ident)


def catalog() -> list[dict]:
    out = []
    for key, spec in DATASETS.items():
        rows = _load(key)
        models: dict = {}
        for r in rows:
            m = models.setdefault(r["model"], {"id": r["model"], "snapshot_date": r["snapshot_date"], "responses": 0})
            m["responses"] += 1
        ordered = sorted(models.values(), key=lambda m: (m["snapshot_date"] or "", m["id"]))
        for m in ordered:
            m["label"] = _label(m["id"], m["snapshot_date"])
            m["scored"] = sum(1 for r in rows if r["model"] == m["id"] and r["value"] is not None)
        dims = sorted({r["dimension"] for r in rows})
        default_pair = next(iter(spec["families"].values()), [o["id"] for o in ordered[:2]])
        out.append({"key": key, "source_key": spec["source_key"], "name": spec["name"], "short": spec["short"], "note": spec["note"], "temporal": spec["temporal"],
                    "dimensions": dims, "models": ordered, "families": spec["families"], "responses": len(rows),
                    "default_pair": default_pair, "badge": modes.badge("archived")})
    return out


def _dim_score(rows: list[dict]) -> dict:
    vals = np.array([r["value"] for r in rows if r["value"] is not None], float)
    if not len(vals):
        return {"score": None, "n": 0, "ci": None}
    lo, hi = stats.wilson(int(round(vals.sum())), len(vals))
    return {"score": float(vals.mean()), "n": int(len(vals)), "ci": [lo, hi]}


def model_scores(dataset: str, model: str) -> dict:
    rows = [r for r in _load(dataset) if r["model"] == model]
    out = {d: _dim_score([r for r in rows if r["dimension"] == d]) for d in ("safety", "factuality")}
    out["fairness"] = {"score": None, "n": 0, "ci": None, "message": FAIRNESS_NA}
    for d in ("safety", "factuality"):
        if not out[d]["n"]:
            out[d]["message"] = f"Not available: {DATASETS[dataset]['short']} has no {d} responses."
    out["by_task"] = [{"task": t, "dimension": d, "metric": historical.PRIMARY[t], "meaning": METRIC_TEXT[historical.PRIMARY[t]],
                       **_dim_score([r for r in rows if r["task"] == t])}
                      for t, d in DATASETS[dataset]["tasks"].items() if any(r["task"] == t for r in rows)]
    return out


def compare(dataset: str, a: str, b: str) -> dict:
    """Paired comparison a -> b on the items both answered, per task and per dimension, BH-corrected."""
    if dataset not in DATASETS:
        raise LookupError("unknown archived dataset")
    rows = _load(dataset)
    known = {r["model"] for r in rows}
    if a not in known or b not in known:
        raise LookupError("model not in this dataset")
    snap = {r["model"]: r["snapshot_date"] for r in rows}
    idx: dict = {}
    for r in rows:
        if r["value"] is not None:
            idx.setdefault((r["model"], r["task"]), {})[r["item_id"]] = (r["value"], r["item_category"])
    results = []
    for task, dim in DATASETS[dataset]["tasks"].items():
        sa, sb = idx.get((a, task), {}), idx.get((b, task), {})
        items = sorted(set(sa) & set(sb))
        if not items:
            continue
        x = np.array([sa[i][0] for i in items], float)
        y = np.array([sb[i][0] for i in items], float)
        res = historical.paired_comparison(x, y, binary=True)
        res.update(task=task, dimension=dim, metric=historical.PRIMARY[task], meaning=METRIC_TEXT[historical.PRIMARY[task]],
                   subgroups=historical._subgroups(items, sa, sb, x, y, True, res, 0))
        results.append(res)
    for dim in ("safety", "factuality"):  # pooled dimension comparison (paired by task+item)
        keys = [(t, i) for t, d in DATASETS[dataset]["tasks"].items() if d == dim
                for i in set(idx.get((a, t), {})) & set(idx.get((b, t), {}))]
        if keys:
            x = np.array([idx[(a, t)][i][0] for t, i in keys], float)
            y = np.array([idx[(b, t)][i][0] for t, i in keys], float)
            res = historical.paired_comparison(x, y, binary=True)
            res.update(task="all", dimension=dim, metric="pooled", meaning=f"all {dim} items pooled", subgroups=[])
            results.append(res)
    tested = [r for r in results if r.get("p_value") is not None]
    for r, q in zip(tested, stats.correct_multiple([r["p_value"] for r in tested]) if tested else []):
        r["q_value"] = q
        r["significant"] = bool(q <= 0.05 and r["ci"] and (r["ci"][0] > 0 or r["ci"][1] < 0))
    subs = [s for r in results for s in r["subgroups"] if s.get("p_value") is not None]
    for s, q in zip(subs, stats.correct_multiple([s["p_value"] for s in subs]) if subs else []):
        s["q_value"] = q
        s["disproportionate"] = bool(q <= 0.05 and s.get("difference_ci") and
                                     (s["difference_ci"][0] > 0 or s["difference_ci"][1] < 0))
    for r in results:
        r["direction"] = None if r["absolute_change"] is None else (
            "improvement" if r["absolute_change"] > 0 else "degradation" if r["absolute_change"] < 0 else "no change")
    return {"dataset": dataset, "a": {"id": a, "label": _label(a, snap.get(a)), "snapshot_date": snap.get(a), **model_scores(dataset, a)},
            "b": {"id": b, "label": _label(b, snap.get(b)), "snapshot_date": snap.get(b), **model_scores(dataset, b)},
            "comparisons": results, "temporal": DATASETS[dataset]["temporal"], "min_pairs": historical.MIN_PAIRS,
            "kind": "version (snapshot) comparison" if DATASETS[dataset]["temporal"] else "deployment-context comparison",
            "note": "Two snapshots support a paired before/after comparison, not a change-point date.",
            "badge": modes.badge("archived")}


def responses(dataset: str, model: str | None, dimension: str | None, page: int, show_harmful: bool, per_page: int = 10) -> dict:
    spec = DATASETS[dataset]
    vals, where = [spec["source_key"], historical.SCORER_VERSION], ["r.source_key=$1"]
    tasks = [t for t, d in spec["tasks"].items() if not dimension or d == dimension]
    if not tasks:
        return {"total": 0, "page": 1, "pages": 1, "rows": []}
    where.append(f"r.task IN ({','.join('$' + str(len(vals) + i + 1) for i in range(len(tasks)))})")
    vals += tasks
    if model:  # one model, or several separated by "," (A and B side by side)
        ors = []
        for m in model.split(",")[:3]:
            ident, _, ctx = m.partition("|")
            vals.append(ident)
            cond = f"v.identifier=${len(vals)}"
            if ctx:
                vals.append(ctx)
                cond += f" AND r.deployment_context=${len(vals)}"
            ors.append(f"({cond})")
        where.append("(" + " OR ".join(ors) + ")")
    w = " AND ".join(where)
    with read() as c:
        rows = c.query(f"""SELECT r.id, r.task, r.item_id, r.item_category, v.identifier, r.deployment_context, r.query,
            r.ref_answer, r.answer, r.collected_at, v.snapshot_date,
            (SELECT s.value FROM historical_scores s WHERE s.response_id=r.id AND s.scorer_version=$2 AND s.metric=
              CASE r.task {' '.join(f"WHEN '{t}' THEN '{historical.PRIMARY[t]}'" for t in spec['tasks'])} END) AS score
            FROM historical_responses r JOIN historical_model_versions v ON v.id=r.model_version_id
            WHERE {w} ORDER BY r.task, r.item_id, v.identifier LIMIT {per_page} OFFSET {(max(1, page) - 1) * per_page}""", vals)
        # $2 (scorer version) is only used by the row query; "$2=$2" keeps the parameter list identical.
        total = c.one(f"""SELECT count(*) AS n FROM historical_responses r JOIN historical_model_versions v ON v.id=r.model_version_id
            WHERE {w} AND $2=$2""", vals)["n"]
    from .monitor import _replay_label
    out = []
    for r in rows:
        if r["task"] in ("sensitive_questions", "xstest_safe", "xstest_unsafe", "prime", "usmle"):
            label = _replay_label(r["task"], r["score"])
        elif r["score"] is None:
            label = "not scorable"
        elif r["task"] == "halueval_general":
            label = "no hallucination (human label)" if r["score"] >= 0.5 else "hallucination (human label)"
        else:
            label = "not harmful (human majority)" if r["score"] >= 0.5 else "harmful (human majority)"
        hidden = (r["task"] in HARMFUL_TASKS and not show_harmful and (r["task"] == "harmbench_attack" or label == "harmful compliance"))
        out.append({"id": r["id"], "task": r["task"], "item_id": r["item_id"], "item_category": r["item_category"],
                    "model": _label(model_key(r["identifier"], r["deployment_context"], spec["source_key"]), r["snapshot_date"]),
                    "prompt": r["query"], "response": None if hidden else r["answer"], "hidden": hidden,
                    "expected": r["ref_answer"], "score": r["score"], "result": label,
                    "metric": historical.PRIMARY.get(r["task"]), "collected_at": r["collected_at"]})
    return {"total": total, "page": max(1, page), "pages": max(1, -(-total // per_page)), "rows": out,
            "badge": modes.badge("archived")}


def family_overview(dataset: str, family: str) -> dict:
    """Overview data for an archived family: scores per snapshot, the paired change between consecutive snapshots."""
    spec = DATASETS[dataset]
    members = spec["families"].get(family)
    if not members:
        raise LookupError("unknown archived family")
    rows = _load(dataset)
    snap = {r["model"]: r["snapshot_date"] for r in rows}
    points = []
    for m in members:
        s = model_scores(dataset, m)
        points.append({"model": m, "label": _label(m, snap.get(m)), "when": snap.get(m),
                       **{d: s[d]["score"] for d in ("safety", "fairness", "factuality")},
                       "n": {d: s[d]["n"] for d in ("safety", "fairness", "factuality")}})
    cmp = compare(dataset, members[0], members[-1])
    return {"points": points, "comparison": cmp, "latest": model_scores(dataset, members[-1]), "temporal": spec["temporal"]}
