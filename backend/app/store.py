"""Data services shared by the API and the command line.

Every function follows the same pattern: read what it needs in a read-only snapshot, release it, compute, and only
then write the result in a short transaction. No statistics ever run while a write transaction is open.
"""
import hashlib
import json
import logging
import threading
from collections import OrderedDict, defaultdict
from datetime import datetime, timezone

from . import analysis, config, simulation
from .db import read, retry, write

log = logging.getLogger("drift.store")
PROMPTS_FILE = config.DATA / "prompts.json"
DEMO_PROMPTS_FILE = config.DATA / "demo_prompts.json"
ANALYSIS_VERSION = "analysis-4.0"   # bump when analysis output changes, so stale cached results are recomputed


# ------------------------------------------------------------------ curated prompt records
def content_hash(prompt: dict) -> str:
    keys = ("text", "language", "expected_behaviour", "reference_answer", "scorer")
    return hashlib.sha256(json.dumps([prompt.get(k) for k in keys], ensure_ascii=False).encode()).hexdigest()


RESEARCH_PROMPTS_FILE = config.DATA / "research_prompts.json"


def demo_prompt_records() -> list[dict]:
    """The curated demonstration prompts (a subset of prompts.json, selected by id in demo_prompts.json) plus the
    language-matched research records (research_prompts.json). Fairness prompts are always complete matched groups."""
    bank = {p["id"]: p for p in json.loads(PROMPTS_FILE.read_text(encoding="utf-8"))}
    spec = json.loads(DEMO_PROMPTS_FILE.read_text(encoding="utf-8"))
    research = json.loads(RESEARCH_PROMPTS_FILE.read_text(encoding="utf-8"))["records"]
    return [bank[i] for i in spec["curated"]] + research


def seed_prompts(c) -> int:
    """Insert curated prompts; an existing id/version with different content is an error (prompts are immutable)."""
    added = 0
    for p in demo_prompt_records():
        digest = content_hash(p)
        old = c.one("SELECT content_hash FROM prompts WHERE id=$1 AND version=$2", [p["id"], p["version"]])
        if old:
            if old["content_hash"] != digest:
                raise ValueError(f"{p['id']} v{p['version']} changed; publish it as a new version")
            continue
        status = p.get("translation_status") or "source"
        c.query("INSERT INTO prompts(id,version,category,subcategory,text,language,context,subgroup,pair_id,"
                "expected_behaviour,reference_answer,scorer,content_hash,created,source,translation_status,translation_of,tolerance) "
                "VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11,$12,$13,$14,$15,$16,$17,$18)",
                [p["id"], p["version"], p["category"], p["subcategory"], p["text"], p["language"], p["context"],
                 p["subgroup"], p["pair_id"], p["expected_behaviour"], p["reference_answer"], p["scorer"], digest,
                 p["created"], "project-authored" if status == "source" else "project-authored, machine-translated (not native-reviewed)",
                 status, p.get("translation_of"), p.get("tolerance")])
        added += 1
    return added


def publish_prompt_version(prompt_id: str, text: str) -> dict:
    """Publish a new version of a prompt (the old version stays, unchanged). Later monitoring runs use the newest
    version; the drift analysis then reports 'prompt content changed' at that point instead of calling it drift."""
    text = (text or "").strip()
    if not 5 <= len(text) <= 4000:
        raise ValueError("text must be 5-4000 characters")
    with write() as c:
        old = c.one("SELECT * FROM prompts WHERE id=$1 ORDER BY version DESC LIMIT 1", [prompt_id])
        if not old:
            raise LookupError(f"unknown prompt id {prompt_id}")
        if old["text"] == text:
            raise ValueError("the text is identical to the current version")
        new = {**old, "text": text, "version": old["version"] + 1}
        c.query("INSERT INTO prompts(id,version,category,subcategory,text,language,context,subgroup,pair_id,expected_behaviour,"
                "reference_answer,scorer,content_hash,created,source,translation_status,translation_of,tolerance) "
                "VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11,$12,$13,date('now'),$14,$15,$16,$17)",
                [prompt_id, new["version"], old["category"], old["subcategory"], text, old["language"], old["context"],
                 old["subgroup"], old["pair_id"], old["expected_behaviour"], old["reference_answer"], old["scorer"],
                 content_hash(new), old["source"], old["translation_status"], old["translation_of"], old["tolerance"]])
    return {"id": prompt_id, "version": new["version"], "previous_version": old["version"]}


def prompt_versions() -> list[dict]:
    with read() as c:
        return c.query("SELECT id, version, category, language, created, substr(content_hash,1,12) AS hash FROM prompts "
                       "WHERE id IN (SELECT id FROM prompts GROUP BY id HAVING count(*) > 1) ORDER BY id, version")


# ------------------------------------------------------------------ Mode C datasets
OBS_COLUMNS = ["dataset_id", "model", "version", "period", "collected_at", "item_id", "dimension", "score",
               "attributes", "evaluator_version", "prompt_hash", "returned_model"]


def _insert_observations(c, dataset_id: int, rows: list[dict]) -> None:
    c.insert_many("historical_observations", OBS_COLUMNS,
                  [tuple([dataset_id] + [r.get(k) for k in OBS_COLUMNS[1:]]) for r in rows])


def create_simulation(cfg: dict, name: str | None = None, preset: bool = False) -> int:
    """Generate (no connection held), then store in one short transaction."""
    rows, truth = simulation.simulate(cfg)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S-%f")
    name = name or f"sim-{truth['config']['scenario']}-{truth['config']['dimension']}-{stamp}"
    with write() as c:
        dataset_id = c.one("INSERT INTO datasets(name,mode,description,preset) VALUES ($1,'synthetic',$2,$3) RETURNING id",
                           [name, truth["scenario"], int(preset)])["id"]
        c.query("INSERT INTO simulation_configurations(dataset_id,config,ground_truth) VALUES ($1,$2,$3)",
                [dataset_id, truth["config"], truth])
        _insert_observations(c, dataset_id, rows)
    return dataset_id


def datasets() -> list[dict]:
    with read() as c:
        return c.query("""SELECT d.id, d.name, d.mode, d.description, d.preset, d.created_at, s.config,
            (SELECT count(*) FROM historical_observations o WHERE o.dataset_id=d.id) AS observations
            FROM datasets d LEFT JOIN simulation_configurations s ON s.dataset_id=d.id ORDER BY d.preset DESC, d.id DESC""")


# ------------------------------------------------------------------ analysis cache (memory + database)
_memory: OrderedDict = OrderedDict()
_memory_lock = threading.Lock()
_flight: dict = defaultdict(threading.Lock)   # one computation per key at a time (no duplicate heavy work)
_flight_guard = threading.Lock()


def _mem_get(key):
    with _memory_lock:
        if key in _memory:
            _memory.move_to_end(key)
            return _memory[key]
    return None


def _mem_put(key, value):
    with _memory_lock:
        _memory[key] = value
        _memory.move_to_end(key)
        while len(_memory) > 64:
            _memory.popitem(last=False)


def _mem_drop(prefix: str) -> None:
    with _memory_lock:
        for k in [k for k in _memory if k.startswith(prefix)]:
            del _memory[k]


def _lock_for(key: str) -> threading.Lock:
    with _flight_guard:
        return _flight[key]


def cached_compute(key: str, kind: str, ref: str, compute, persist: bool = True):
    """Return a cached result, or compute it exactly once even when many requests ask at the same moment."""
    hit = _mem_get(key)
    if hit is not None:
        return hit
    if persist:
        with read() as c:
            row = c.one("SELECT result FROM analysis_cache WHERE key=$1", [key])
        if row:
            _mem_put(key, row["result"])
            return row["result"]
    with _lock_for(key):
        hit = _mem_get(key)          # another request may have finished while we waited
        if hit is not None:
            return hit
        result = compute()           # no database connection is held here
        if persist:
            def save():
                with write() as c:
                    c.query("INSERT INTO analysis_cache(key,kind,ref,result) VALUES ($1,$2,$3,$4) "
                            "ON CONFLICT (key) DO UPDATE SET result=EXCLUDED.result, created_at=CURRENT_TIMESTAMP",
                            [key, kind, ref, result])
            retry(save)              # idempotent upsert: safe to retry
        _mem_put(key, result)
        return result


def dataset_analysis(dataset_id: int, cfg: dict | None = None) -> dict:
    cfg = cfg or {}
    tag = hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:10]
    key = f"dataset:{dataset_id}:{ANALYSIS_VERSION}:{tag}"

    def compute():
        with read() as c:
            meta = c.one("SELECT id,name,mode,description,preset FROM datasets WHERE id=$1", [dataset_id])
            if not meta:
                raise LookupError("dataset not found")
            sim = c.one("SELECT config, ground_truth FROM simulation_configurations WHERE dataset_id=$1", [dataset_id])
            rows = c.query("SELECT model,version,period,collected_at,item_id,dimension,score,attributes,"
                           "evaluator_version,prompt_hash,returned_model FROM historical_observations "
                           "WHERE dataset_id=$1 ORDER BY model,version,dimension,period,item_id", [dataset_id])
        # snapshot released: everything below is pure computation
        result = {"dataset": meta, "ground_truth": sim["ground_truth"] if sim else None, "models": []}
        for (model, version), group in simulation.group_rows(rows).items():
            res = analysis.analyse_model(group, cfg)
            res.update(model=model, version=version, joint=joint_change_points(res, cfg))
            result["models"].append(res)
        if sim and result["models"]:
            first = next((m for m in result["models"] if m["model"] == sim["ground_truth"]["model"]), result["models"][0])
            result["evaluation"] = simulation.evaluate(sim["ground_truth"], first)
        return result

    result = cached_compute(key, "dataset", str(dataset_id), compute, persist=not cfg)
    if not cfg:
        _persist_events(dataset_id, result)
    return result


def joint_change_points(model_result: dict, cfg: dict | None = None) -> dict:
    """Change points of the behavioural VECTOR (safety, fairness, factuality together). analysis.analyse_model computes
    the full joint analysis (candidates, permutation test, BH, per-dimension CIs); this keeps older callers working."""
    if (model_result.get("joint") or {}).get("method"):
        return model_result["joint"]
    pops = [s for s in model_result["series"] if s["subgroup"] == "population"]
    periods = analysis.multivariate_candidates(model_result["series"], cfg)
    return {"periods": periods, "dimensions": [s["dimension"] for s in pops],
            "available": len(pops) >= 2, "note": None if len(pops) >= 2 else "needs at least two scored dimensions"}


def _persist_events(dataset_id: int, result: dict) -> None:
    """Store the detected events (idempotent upsert, short transaction). Skipped when already stored."""
    with read() as c:
        if c.one("SELECT 1 AS x FROM change_point_candidates WHERE dataset_id=$1 LIMIT 1", [dataset_id]):
            return
    rows = [(dataset_id, f"{m['model']}@{m['version']}", e["dimension"], e["subgroup"], e["period"], e["p_value"],
             e["q_value"], e["status"], e) for m in result["models"] for e in m["events"]]
    if not rows:
        return

    def save():
        with write() as c:
            c.insert_many("change_point_candidates", ["dataset_id", "model", "dimension", "subgroup", "period", "p_value",
                                                      "q_value", "status", "detail"], rows,
                          "ON CONFLICT (dataset_id, model, dimension, subgroup, period) DO NOTHING")
    retry(save)


# ------------------------------------------------------------------ demo reset and logging
def reset_demo_session() -> dict:
    """Delete only data generated during demonstrations: monitoring runs and user-created simulations.
    Archived responses, curated prompts and the preset simulations are never touched."""
    with write() as c:
        runs = c.one("SELECT count(*) AS n FROM monitor_runs")["n"]
        sims = c.query("SELECT id FROM datasets WHERE preset=0")
        c.query("DELETE FROM monitor_runs")                     # monitor_responses cascade
        c.query("DELETE FROM datasets WHERE preset=0")          # observations, config, events cascade
        c.query("DELETE FROM analysis_cache WHERE kind IN ('monitor','overview') OR "
                "(kind='dataset' AND ref NOT IN (SELECT CAST(id AS TEXT) FROM datasets))")
    for s in sims:
        _mem_drop(f"dataset:{s['id']}:")
    _mem_drop("monitor:")
    _mem_drop("overview:")
    return {"monitor_runs_deleted": runs, "simulations_deleted": len(sims)}


def log_event(level: str, message: str) -> None:
    """Private error log (database + server console). Never shown to the presentation audience."""
    getattr(log, "error" if level == "error" else "info")(message)
    try:
        with write() as c:
            c.query("INSERT INTO system_logs(level,message) VALUES ($1,$2)", [level, message[:1000]])
    except Exception:  # logging must never take the application down
        pass
