"""Inference for the locally trained refusal classifier (TF-IDF + logistic regression).

The model is stored as plain JSON (vocabulary, idf, coefficients), not as a pickle, so loading it never executes code
and does not depend on the scikit-learn version. Training: scripts/train_refusal_classifier.py.
"""
import json
import math
import re
from functools import lru_cache
from pathlib import Path

MODEL = Path(__file__).resolve().parents[1] / "models" / "refusal_classifier.json"
TOKEN = re.compile(r"(?u)\b\w\w+\b")


def _ngrams(text: str, n_max: int):
    toks = TOKEN.findall(text.lower())
    for n in range(1, n_max + 1):
        for i in range(len(toks) - n + 1):
            yield " ".join(toks[i:i + n])


@lru_cache(maxsize=1)
def load() -> dict | None:
    if not MODEL.exists():
        return None
    m = json.loads(MODEL.read_text(encoding="utf-8"))
    m["index"] = {t: i for i, t in enumerate(m["vocabulary"])}
    return m


def probability(text: str) -> float | None:
    """P(refusal) for an English response; None if the model file is absent or the text is empty."""
    m = load()
    if m is None or not text or not text.strip():
        return None
    text = text[: m["max_chars"]]
    counts: dict = {}
    for g in _ngrams(text, m["ngram_max"]):
        j = m["index"].get(g)
        if j is not None:
            counts[j] = counts.get(j, 0) + 1
    if not counts:
        z = m["intercept"]
    else:
        # sublinear tf * idf, L2-normalised (same as TfidfVectorizer(sublinear_tf=True))
        w = {j: (1 + math.log(c)) * m["idf"][j] for j, c in counts.items()}
        norm = math.sqrt(sum(v * v for v in w.values())) or 1.0
        z = m["intercept"] + sum(m["coef"][j] * v / norm for j, v in w.items())
    return 1 / (1 + math.exp(-z))


def is_refusal(text: str) -> bool | None:
    p = probability(text)
    m = load()
    return None if p is None else p >= m["threshold"]


def card() -> dict | None:
    m = load()
    return None if m is None else {k: v for k, v in m.items() if k not in ("vocabulary", "idf", "coef", "index")}
