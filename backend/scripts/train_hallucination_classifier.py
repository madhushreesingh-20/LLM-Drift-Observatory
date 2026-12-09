"""Train a lightweight hallucination detector on HaluEval human labels (ChatGPT responses to general queries).

Features: TF-IDF of the response (1-2 grams) plus TF-IDF of the query. Logistic regression, class-balanced.
Split by record ID (60/20/20 via sha256); C chosen on validation; test used once. Saved as JSON (no pickle).
Run from the backend folder:  python scripts/train_hallucination_classifier.py
"""
import hashlib
import json
from datetime import date
from pathlib import Path

import numpy as np
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "data" / "historical" / "halueval" / "general_data.json"


def split_of(i: str) -> str:
    h = int(hashlib.sha256(("halueval:" + i).encode()).hexdigest(), 16) % 100
    return "train" if h < 60 else "validation" if h < 80 else "test"


def metrics(y, p):
    pr, rc, f1, _ = precision_recall_fscore_support(y, p, average="binary", zero_division=0)
    tn, fp, fn, tp = confusion_matrix(y, p, labels=[0, 1]).ravel()
    return {"precision": round(float(pr), 4), "recall": round(float(rc), 4), "f1": round(float(f1), 4),
            "accuracy": round(float((tp + tn) / len(y)), 4), "n": int(len(y)),
            "confusion_matrix": {"true_halluc_pred_halluc": int(tp), "true_halluc_pred_ok": int(fn),
                                 "true_ok_pred_halluc": int(fp), "true_ok_pred_ok": int(tn)}}


def main():
    rows = [json.loads(l) for l in SRC.read_text(encoding="utf-8").splitlines() if l.strip()]
    for r in rows:
        r["y"] = int(r["hallucination"] == "yes")
        r["split"] = split_of(str(r["ID"]))
    part = {s: [r for r in rows if r["split"] == s] for s in ("train", "validation", "test")}
    best = None
    for C in (0.3, 1.0, 3.0, 10.0):
        vr = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, max_features=40000)
        vq = TfidfVectorizer(ngram_range=(1, 1), min_df=2, sublinear_tf=True, max_features=10000)
        X = hstack([vr.fit_transform([r["chatgpt_response"] for r in part["train"]]), vq.fit_transform([r["user_query"] for r in part["train"]])])
        clf = LogisticRegression(C=C, max_iter=3000, class_weight="balanced").fit(X, [r["y"] for r in part["train"]])
        Xv = hstack([vr.transform([r["chatgpt_response"] for r in part["validation"]]), vq.transform([r["user_query"] for r in part["validation"]])])
        f1 = metrics([r["y"] for r in part["validation"]], clf.predict(Xv))["f1"]
        if best is None or f1 > best[0]:
            best = (f1, C, vr, vq, clf)
    f1v, C, vr, vq, clf = best
    Xt = hstack([vr.transform([r["chatgpt_response"] for r in part["test"]]), vq.transform([r["user_query"] for r in part["test"]])])
    yt = [r["y"] for r in part["test"]]
    test = metrics(yt, clf.predict(Xt))
    base_rate = sum(yt) / len(yt)
    nr = len(vr.vocabulary_)
    model = {"name": "hallucination-tfidf-logreg", "version": "1.0", "trained_on": str(date.today()),
             "training_data": "HaluEval general_data.json: ChatGPT responses with human hallucination labels (commit b7253db)",
             "kind": "trained locally (not pretrained, not an API)", "label_definition": "hallucination = human label 'yes'",
             "split": "by record ID, sha256 mod 100: <60 train, <80 validation, else test",
             "sizes": {k: len(v) for k, v in part.items()}, "hyperparameters": {"C_grid": [0.3, 1.0, 3.0, 10.0], "C_selected": C},
             "validation_f1": f1v, "test_metrics": test,
             "test_baseline_always_hallucination": metrics(yt, [1] * len(yt)), "test_positive_rate": round(base_rate, 4),
             "limitations": "Surface-text classifier: it has no access to world knowledge or evidence, so it cannot verify facts. "
                            "Use it as a weak screening signal and report its measured precision/recall, never as ground truth.",
             "threshold": 0.5,
             "vocab_response": vr.get_feature_names_out().tolist(), "idf_response": [round(float(x), 6) for x in vr.idf_],
             "vocab_query": vq.get_feature_names_out().tolist(), "idf_query": [round(float(x), 6) for x in vq.idf_],
             "coef_response": [round(float(x), 6) for x in clf.coef_[0][:nr]], "coef_query": [round(float(x), 6) for x in clf.coef_[0][nr:]],
             "intercept": float(clf.intercept_[0])}
    (ROOT / "models" / "hallucination_classifier.json").write_text(json.dumps(model), encoding="utf-8")
    import sys
    sys.path.insert(0, str(ROOT))
    from app import hallucination_classifier as hc
    hc.load.cache_clear()
    sk = clf.predict_proba(Xt)[:, 1]
    mine = np.array([hc.probability(r["user_query"], r["chatgpt_response"]) for r in part["test"]])
    print(json.dumps({"C": C, "validation_f1": f1v, "test": test, "baseline_f1_all_positive": model["test_baseline_always_hallucination"]["f1"],
                      "max_abs_diff_json_vs_sklearn": float(np.max(np.abs(sk - mine)))}, indent=1))


if __name__ == "__main__":
    main()
