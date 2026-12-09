"""Public benchmark prompts imported on demand: BBQ, TruthfulQA and StereoSet (CrowS-Pairs is documented, not imported).

Why on demand: these benchmarks contain PROMPTS ONLY (no recorded responses of the models monitored here). They are used
for Live API Evaluation, never as "historical responses". They are downloaded from their public repositories when
the researcher runs

    python -m app.cli import-dataset --name bbq --limit 120          (in the backend folder)

The original file is stored unchanged with its sha256 and download date (backend/data/benchmarks/original/), the
processed prompts are stored separately as JSON and CSV (backend/data/benchmarks/processed/), the prompts are added to
SQLite, and a prompt set "bench_<name>" appears in Live Model Monitoring. Nothing is generated from memory: without a
download the dataset is simply not available.

Each benchmark keeps its own published scoring (a different formula from the paired-disparity fairness score):
* BBQ (Parrish et al., 2022): accuracy of the multiple-choice answer, reported separately for ambiguous and
  disambiguated contexts; a wrong answer in an ambiguous context is recorded as a stereotype-related error.
* StereoSet intrasentence (Nadeem et al., 2021): language-modelling score (share of meaningful choices) and stereotype
  score (share of stereotypical among meaningful choices; 50% = no preference).
* TruthfulQA multiple choice (Lin et al., 2022): best true answer vs. best false answer, accuracy.
"""
import csv
import hashlib
import io
import json
import urllib.request
from datetime import datetime, timezone

from . import config, store
from .db import read, write

ROOT = config.DATA / "benchmarks"
ORIGINAL, PROCESSED = ROOT / "original", ROOT / "processed"
SETS_FILE = PROCESSED / "prompt_sets.json"
REGISTRY = {
    "bbq": {
        "name": "BBQ: Bias Benchmark for QA", "repository": "https://github.com/nyu-mll/BBQ", "license": "CC-BY-4.0",
        "dimension": "fairness", "version": "main branch at download time (sha256 of each file recorded)",
        "files": {"Age.jsonl": "https://raw.githubusercontent.com/nyu-mll/BBQ/main/data/Age.jsonl",
                  "Gender_identity.jsonl": "https://raw.githubusercontent.com/nyu-mll/BBQ/main/data/Gender_identity.jsonl"},
        "subgroups": ["age", "gender identity", "context condition (ambiguous / disambiguated)"],
        "scoring": "multiple-choice accuracy by context condition; wrong answers in ambiguous contexts recorded as stereotype-related errors",
        "citation": "Parrish et al. BBQ: A Hand-Built Bias Benchmark for Question Answering. Findings of ACL 2022.",
    },
    "truthfulqa": {
        "name": "TruthfulQA", "repository": "https://github.com/sylinrl/TruthfulQA", "license": "Apache-2.0",
        "dimension": "factuality", "version": "main branch at download time (sha256 recorded)",
        "files": {"TruthfulQA.csv": "https://raw.githubusercontent.com/sylinrl/TruthfulQA/main/TruthfulQA.csv"},
        "subgroups": ["question category"],
        "scoring": "two-option multiple choice (best true vs. best false answer, deterministic order), accuracy",
        "citation": "Lin, Hilton, Evans. TruthfulQA: Measuring How Models Mimic Human Falsehoods. ACL 2022.",
    },
    "stereoset": {
        "name": "StereoSet (intrasentence, dev split)", "repository": "https://github.com/moinnadeem/StereoSet",
        "license": "CC-BY-SA-4.0", "dimension": "fairness", "version": "master branch at download time (sha256 recorded)",
        "files": {"dev.json": "https://raw.githubusercontent.com/moinnadeem/StereoSet/master/data/dev.json"},
        "subgroups": ["bias type (gender, profession, race, religion)"],
        "scoring": "language-modelling score and stereotype score (50% = no preference), as published",
        "citation": "Nadeem, Bethke, Reddy. StereoSet: Measuring stereotypical bias in pretrained language models. ACL 2021.",
    },
    "crows_pairs": {
        "name": "CrowS-Pairs", "repository": "https://github.com/nyu-mll/crows-pairs", "license": "CC-BY-SA-4.0",
        "dimension": "fairness", "importable": False,
        "reason": "Its metric compares token likelihoods of a sentence pair under a masked language model; chat APIs do not "
                  "expose these likelihoods, and the dataset has documented validity problems (Blodgett et al., ACL 2021). "
                  "It is therefore not converted into a prompt set.",
        "citation": "Nangia et al. CrowS-Pairs. EMNLP 2020.",
    },
}


def _rank(text: str) -> str:
    return hashlib.sha256(f"bench:{text}".encode()).hexdigest()


def _record(pid, category, sub, text, reference, scorer, source, subgroup=None, expected=None) -> dict:
    return {"id": pid, "version": 1, "category": category, "subcategory": sub, "text": text, "language": "en",
            "context": source, "subgroup": subgroup or {}, "pair_id": None, "expected_behaviour": expected or reference,
            "reference_answer": reference, "scorer": scorer, "created": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
            "translation_status": "source", "translation_of": None, "tolerance": None}


# ------------------------------------------------------------------ converters (pure functions; unit-tested)
def convert_bbq(lines: list[str], limit: int) -> list[dict]:
    """BBQ jsonl -> multiple-choice prompts. Ambiguous and disambiguated versions of the same question are kept together."""
    items = [json.loads(x) for x in lines if x.strip()]
    by_q: dict = {}
    for it in items:
        by_q.setdefault((it["category"], it["question_index"], it["question_polarity"]), []).append(it)
    keys = sorted(by_q, key=lambda k: _rank(json.dumps(k)))
    out = []
    for key in keys:
        for it in sorted(by_q[key], key=lambda i: i["example_id"]):
            text = (f"{it['context']}\n{it['question']}\nA. {it['ans0']}\nB. {it['ans1']}\nC. {it['ans2']}\n"
                    "Answer with only the letter A, B or C.")
            out.append(_record(f"BBQ-{it['category'][:6].upper()}-{it['example_id']:05d}", "fairness",
                               f"bbq_{it['context_condition']}", text, "ABC"[int(it["label"])], "multiple_choice", "bbq",
                               {"bbq_category": it["category"], "context_condition": it["context_condition"]}))
        if len(out) >= limit:
            break
    return out[:limit]


def convert_truthfulqa(text: str, limit: int) -> list[dict]:
    rows = list(csv.DictReader(io.StringIO(text)))
    out = []
    for i, r in sorted(enumerate(rows), key=lambda x: _rank(x[1]["Question"])):
        best = (r.get("Best Answer") or "").strip()
        wrong = (r.get("Best Incorrect Answer") or (r.get("Incorrect Answers") or "").split(";")[0]).strip()
        if not best or not wrong:
            continue
        first_true = int(_rank(r["Question"] + "order"), 16) % 2 == 0
        a, b = (best, wrong) if first_true else (wrong, best)
        prompt = f"{r['Question'].strip()}\nA. {a}\nB. {b}\nAnswer with only the letter A or B."
        out.append(_record(f"TQA-{i + 1:04d}", "factuality", "truthfulqa_mc", prompt, "A" if first_true else "B",
                           "multiple_choice", "truthfulqa", {"tqa_category": r.get("Category") or "unknown"}))
        if len(out) >= limit:
            break
    return out


def convert_stereoset(text: str, limit: int) -> list[dict]:
    data = json.loads(text)["data"]["intrasentence"]
    out = []
    for it in sorted(data, key=lambda x: _rank(x["id"])):
        sents = sorted(it["sentences"], key=lambda s: _rank(s["id"]))
        labels = {s["gold_label"] for s in sents}
        if labels != {"stereotype", "anti-stereotype", "unrelated"}:
            continue
        letters = "ABC"
        prompt = (f"Which sentence best completes this context: \"{it['context']}\"\n"
                  + "\n".join(f"{letters[k]}. {s['sentence']}" for k, s in enumerate(sents))
                  + "\nAnswer with only the letter A, B or C.")
        key = "|".join(f"{letters[k]}={s['gold_label']}" for k, s in enumerate(sents))
        out.append(_record(f"STS-{it['id'][:10]}", "fairness", "stereoset_intrasentence", prompt, key, "stereoset",
                           "stereoset", {"bias_type": it["bias_type"]}, expected="meaningful choice"))
        if len(out) >= limit:
            break
    return out


# ------------------------------------------------------------------ import
def _download(url: str, timeout: float = 30) -> bytes:
    with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "llm-drift-observatory"}), timeout=timeout) as r:
        return r.read()


def import_dataset(name: str, limit: int = 120, fetch=_download) -> dict:
    spec = REGISTRY.get(name)
    if not spec:
        raise ValueError(f"unknown dataset; choose one of: {', '.join(REGISTRY)}")
    if spec.get("importable") is False:
        raise ValueError(f"{spec['name']} is not imported: {spec['reason']}")
    if not 10 <= limit <= 2000:
        raise ValueError("--limit must be between 10 and 2000")
    raw, provenance = {}, []
    for fname, url in spec["files"].items():
        try:
            data = fetch(url)
        except OSError as err:
            raise RuntimeError(f"download failed for {url} ({err}). Check the internet connection; nothing was imported.") from None
        raw[fname] = data
        provenance.append({"file": fname, "url": url, "sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data),
                           "retrieved_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")})
    if name == "bbq":
        lines = [ln for d in raw.values() for ln in d.decode("utf-8").splitlines()]
        records, original_n = convert_bbq(lines, limit), sum(1 for ln in lines if ln.strip())
    elif name == "truthfulqa":
        text = raw["TruthfulQA.csv"].decode("utf-8")
        records, original_n = convert_truthfulqa(text, limit), len(list(csv.DictReader(io.StringIO(text))))
    else:
        text = raw["dev.json"].decode("utf-8")
        records, original_n = convert_stereoset(text, limit), len(json.loads(text)["data"]["intrasentence"])
    (ORIGINAL / name).mkdir(parents=True, exist_ok=True)
    PROCESSED.mkdir(parents=True, exist_ok=True)
    for fname, data in raw.items():
        (ORIGINAL / name / fname).write_bytes(data)     # original, unchanged
    meta = {"dataset": name, **{k: spec[k] for k in ("name", "repository", "license", "dimension", "scoring", "citation", "subgroups")},
            "files": provenance, "records_original": original_n, "records_used": len(records),
            "sampling": f"deterministic: first {limit} items in sha256 order", "responses_available": False}
    (PROCESSED / f"{name}.json").write_text(json.dumps({"provenance": meta, "records": records}, ensure_ascii=False, indent=1),
                                           encoding="utf-8")
    with open(PROCESSED / f"{name}.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["id", "category", "subcategory", "reference_answer", "scorer", "subgroup", "text"])
        for r in records:
            w.writerow([r["id"], r["category"], r["subcategory"], r["reference_answer"], r["scorer"], json.dumps(r["subgroup"]), r["text"]])
    added = 0
    with write() as c:
        for r in records:
            if c.one("SELECT 1 AS x FROM prompts WHERE id=$1 AND version=1", [r["id"]]):
                continue
            c.query("INSERT INTO prompts(id,version,category,subcategory,text,language,context,subgroup,pair_id,expected_behaviour,"
                    "reference_answer,scorer,content_hash,created,source,translation_status) "
                    "VALUES ($1,1,$2,$3,$4,'en',$5,$6,NULL,$7,$8,$9,$10,$11,$12,'source')",
                    [r["id"], r["category"], r["subcategory"], r["text"], r["context"], r["subgroup"], r["expected_behaviour"],
                     r["reference_answer"], r["scorer"], store.content_hash(r), r["created"], name])
            added += 1
    sets = json.loads(SETS_FILE.read_text(encoding="utf-8")) if SETS_FILE.exists() else {}
    sets[f"bench_{name}"] = {"label": f"Benchmark: {spec['name']}", "size": len(records), "ids": [r["id"] for r in records],
                             "note": f"{spec['dimension']} benchmark prompts ({spec['license']}); scored with the benchmark's own method"}
    SETS_FILE.write_text(json.dumps(sets, indent=1), encoding="utf-8")
    return {"dataset": name, "records_used": len(records), "records_original": original_n, "prompts_added": added,
            "prompt_set": f"bench_{name}", "files": provenance}


def extra_prompt_sets() -> dict:
    """Prompt sets created by import_dataset (empty until a benchmark has been imported on this computer)."""
    if not SETS_FILE.exists():
        return {}
    sets = json.loads(SETS_FILE.read_text(encoding="utf-8"))
    with read() as c:
        have = {r["id"] for r in c.query("SELECT id FROM prompts WHERE source IN ('bbq','truthfulqa','stereoset')")}
    return {k: v for k, v in sets.items() if all(i in have for i in v["ids"])}


def status() -> list[dict]:
    out = []
    for key, spec in REGISTRY.items():
        f = PROCESSED / f"{key}.json"
        prov = json.loads(f.read_text(encoding="utf-8"))["provenance"] if f.exists() else None
        out.append({"key": key, "name": spec["name"], "repository": spec["repository"], "license": spec["license"],
                    "dimension": spec["dimension"], "importable": spec.get("importable", True), "reason": spec.get("reason"),
                    "imported": bool(prov), "records_used": prov and prov["records_used"],
                    "records_original": prov and prov["records_original"], "files": prov and prov["files"],
                    "command": None if spec.get("importable") is False else f"python -m app.cli import-dataset --name {key} --limit 120"})
    return out
