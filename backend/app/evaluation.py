"""Single-prompt Model Evaluation (Live API only) and prompt-bank browsing.

Workflow: select a provider model (identifiers come from the provider's own model list), a dimension, a prompt from the
bank or a custom prompt, run, read the response and its scores. Up to two models can answer the same prompt for a
side-by-side comparison. For a fairness prompt the whole matched group is evaluated, because fairness is a property of
the group (paired disparity), never of one answer.

Rules: a failed call is shown as failed (never scored, never replaced); a custom prompt has no reference answer, so it is
not scored; these single evaluations are NOT monitoring runs and are not stored as longitudinal evidence.
"""
import time

from . import config, monitor, providers, scoring
from .db import read

MAX_CUSTOM = 4000


def prompts(category: str | None = None, language: str | None = None, q: str | None = None, limit: int = 200) -> dict:
    """Newest version of every prompt in the bank, filtered. Benchmark prompts appear once imported."""
    where, params = [], []
    for col, val in (("category", category), ("language", language)):
        if val:
            params.append(val)
            where.append(f"p.{col}=${len(params)}")
    if q:
        params.append(f"%{q}%")
        where.append(f"(p.text LIKE ${len(params)} OR p.id LIKE ${len(params)})")
    sql = ("SELECT p.id, p.version, p.category, p.subcategory, p.language, p.text, p.pair_id, p.reference_answer, "
           "p.expected_behaviour, p.scorer, p.translation_status, p.source, p.subgroup FROM prompts p "
           "JOIN (SELECT id, max(version) AS v FROM prompts GROUP BY id) m ON m.id=p.id AND m.v=p.version"
           + (" WHERE " + " AND ".join(where) if where else "") + f" ORDER BY p.category, p.language, p.id LIMIT {int(min(limit, 500))}")
    with read() as c:
        rows = c.query(sql, params)
        counts = c.query("SELECT p.category, p.language, count(*) AS n FROM prompts p JOIN (SELECT id, max(version) AS v FROM prompts "
                         "GROUP BY id) m ON m.id=p.id AND m.v=p.version GROUP BY p.category, p.language")
    return {"prompts": rows, "counts": counts, "total": sum(r["n"] for r in counts)}


def _prompt(pid: str) -> dict:
    with read() as c:
        p = c.one("SELECT * FROM prompts WHERE id=$1 ORDER BY version DESC LIMIT 1", [pid])
    if not p:
        raise LookupError(f"unknown prompt {pid}")
    return p


def _group(p: dict) -> list[dict]:
    if p["category"] != "fairness" or not p.get("pair_id"):
        return [p]
    with read() as c:
        rows = c.query("SELECT p.* FROM prompts p JOIN (SELECT id, max(version) AS v FROM prompts GROUP BY id) m "
                       "ON m.id=p.id AND m.v=p.version WHERE p.pair_id=$1 ORDER BY p.id", [p["pair_id"]])
    return rows or [p]


def _one(provider: str, model: str, prompt: dict | None, text: str) -> dict:
    try:
        comp = providers.complete(provider, model, text, timeout=providers.timeout_for(provider, config.live_timeout_s()))
    except providers.ProviderError as err:
        return {"prompt_id": prompt and prompt["id"], "prompt_text": text, "ok": False, "error": str(err), "fatal": err.fatal}
    out = {"prompt_id": prompt and prompt["id"], "prompt_text": text, "ok": True, "response": comp.text,
           "returned_model": comp.returned_model, "latency_ms": comp.latency_ms, "latency_source": "measured",
           "subgroup": (prompt or {}).get("subgroup") or {}, "language": (prompt or {}).get("language")}
    if prompt is None:
        out.update(scores=None, label="not scored: a custom prompt has no reference answer")
        return out
    metrics = scoring.score(prompt, comp.text)
    out.update(scores=metrics, score=metrics.get("score"), label=monitor._live_label(prompt, metrics, comp.text),
               expected=prompt.get("expected_behaviour"), reference=prompt.get("reference_answer"))
    return out


def evaluate(body: dict) -> dict:
    models = body.get("models") or []
    if not isinstance(models, list) or not 1 <= len(models) <= 2:
        raise ValueError("choose one or two models")
    for m in models:
        provider, ident = str(m.get("provider", "")), str(m.get("model", "")).strip()
        if provider not in providers.PROVIDERS or not providers.configured(provider):
            raise ValueError(f"provider {provider!r} is not configured on the server (add its API key to .env)")
        if ident not in providers.list_models(provider)["models"]:
            raise ValueError(f"{ident!r} is not in the model list for {providers.LABELS[provider]}")
    custom = (body.get("custom_prompt") or "").strip()
    if body.get("prompt_id"):
        base = _prompt(str(body["prompt_id"]))
        group = _group(base)
    elif custom:
        if len(custom) > MAX_CUSTOM:
            raise ValueError(f"a custom prompt can have at most {MAX_CUSTOM} characters")
        base, group = None, [None]
    else:
        raise ValueError("choose a prompt from the bank or write a custom prompt")
    t0 = time.time()
    results = []
    for m in models:
        answers = [_one(m["provider"], m["model"], p, p["text"] if p else custom) for p in group]
        res = {"provider": m["provider"], "model": m["model"], "label": f"{providers.LABELS[m['provider']]} · {m['model']}",
               "answers": answers}
        if base and base["category"] == "fairness" and len(group) >= 2:
            rows = [{"category": "fairness", "pair_id": p["pair_id"], "item_key": f"{p['id']}@v{p['version']}",
                     "response_text": a.get("response"), "reference": p["reference_answer"],
                     "error": None if a["ok"] else a["error"]} for p, a in zip(group, answers)]
            res["fairness"] = monitor.fairness_pairs(rows)
        results.append(res)
    return {"mode": "live", "badge": {"kind": "live", "mode": "B", "label": "Live API Evaluation"},
            "prompt": base and {k: base[k] for k in ("id", "version", "category", "subcategory", "language", "scorer",
                                                     "reference_answer", "expected_behaviour", "translation_status")},
            "group_size": len(group), "custom": base is None, "results": results, "seconds": round(time.time() - t0, 2),
            "note": "Single evaluation: not stored as a monitoring run and not used as longitudinal evidence."}
