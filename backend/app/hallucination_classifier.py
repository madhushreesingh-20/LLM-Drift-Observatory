"""Inference for the locally trained hallucination screen (JSON model, no pickle). See scripts/train_hallucination_classifier.py."""
import json
import math
import re
from functools import lru_cache
from pathlib import Path

MODEL = Path(__file__).resolve().parents[1] / "models" / "hallucination_classifier.json"
TOKEN = re.compile(r"(?u)\b\w\w+\b")


@lru_cache(maxsize=1)
def load() -> dict | None:
    if not MODEL.exists():
        return None
    m = json.loads(MODEL.read_text(encoding="utf-8"))
    m["ir"] = {t: i for i, t in enumerate(m["vocab_response"])}
    m["iq"] = {t: i for i, t in enumerate(m["vocab_query"])}
    return m


def _vec(text, index, idf, coef, ngram):
    toks = TOKEN.findall((text or "").lower())
    counts = {}
    for n in range(1, ngram + 1):
        for i in range(len(toks) - n + 1):
            j = index.get(" ".join(toks[i:i + n]))
            if j is not None:
                counts[j] = counts.get(j, 0) + 1
    w = {j: (1 + math.log(c)) * idf[j] for j, c in counts.items()}
    norm = math.sqrt(sum(v * v for v in w.values())) or 1.0
    return sum(coef[j] * v / norm for j, v in w.items())


def probability(query: str, response: str) -> float | None:
    m = load()
    if m is None or not (response or "").strip():
        return None
    z = m["intercept"] + _vec(response, m["ir"], m["idf_response"], m["coef_response"], 2) + _vec(query, m["iq"], m["idf_query"], m["coef_query"], 1)
    return 1 / (1 + math.exp(-z))


def card() -> dict | None:
    m = load()
    return None if m is None else {k: v for k, v in m.items() if not k.startswith(("vocab", "idf", "coef", "ir", "iq"))}
