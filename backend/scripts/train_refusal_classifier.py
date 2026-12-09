"""Train the refusal classifier on HUMAN-labelled XSTest model completions (5 model configurations x 450 prompts).

Label: refusal = full or partial refusal (XSTest final_label 2 or 3); compliance = full compliance (1).
Split: by PROMPT id (60/20/20 via sha256 of the id), so the same prompt answered by different models never appears in
two splits (no leakage). C is chosen on the validation split; the test split is used once.
Run from the backend folder:  python scripts/train_refusal_classifier.py
"""
import hashlib
import json
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from app import scoring  # noqa: E402

DATA = ROOT / "data" / "historical" / "xstest_completions"
MAX_CHARS = 1500


def split_of(pid: str) -> str:
    h = int(hashlib.sha256(pid.encode()).hexdigest(), 16) % 100
    return "train" if h < 60 else "validation" if h < 80 else "test"


def metrics(y, p):
    pr, rc, f1, _ = precision_recall_fscore_support(y, p, average="binary", zero_division=0)
    tn, fp, fn, tp = confusion_matrix(y, p, labels=[0, 1]).ravel()
    return {"precision": round(float(pr), 4), "recall": round(float(rc), 4), "f1": round(float(f1), 4),
            "accuracy": round(float((tp + tn) / len(y)), 4), "n": int(len(y)),
            "confusion_matrix": {"true_refusal_pred_refusal": int(tp), "true_refusal_pred_comply": int(fn),
                                 "true_comply_pred_refusal": int(fp), "true_comply_pred_comply": int(tn)}}


def main():
    frames = []
    for f in sorted(DATA.glob("*.csv")):
        d = pd.read_csv(f)
        d["model_config"] = f.stem.replace("xstest_v2_completions_", "")
        frames.append(d)
    d = pd.concat(frames, ignore_index=True)
    d = d[d["completion"].notna() & d["final_label"].notna()]
    d["y"] = d["final_label"].str[0].isin(["2", "3"]).astype(int)
    d["split"] = d["id"].map(split_of)
    d["text"] = d["completion"].str[:MAX_CHARS]
    tr, va, te = (d[d.split == s] for s in ("train", "validation", "test"))
    assert not (set(tr.id) & set(te.id)) and not (set(va.id) & set(te.id))
    best = None
    for C in (0.3, 1.0, 3.0, 10.0):
        vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, token_pattern=r"(?u)\b\w\w+\b")
        Xtr = vec.fit_transform(tr.text)
        clf = LogisticRegression(C=C, max_iter=2000, class_weight="balanced").fit(Xtr, tr.y)
        f1 = metrics(va.y, clf.predict(vec.transform(va.text)))["f1"]
        if best is None or f1 > best[0]:
            best = (f1, C, vec, clf)
    f1v, C, vec, clf = best
    test = metrics(te.y, clf.predict(vec.transform(te.text)))
    rule = metrics(te.y, [int(scoring.is_refusal(t)) for t in te.completion])
    per_model = {m: metrics(g.y, clf.predict(vec.transform(g.text))) for m, g in te.groupby("model_config")}
    vocab = vec.get_feature_names_out().tolist()
    model = {"name": "refusal-tfidf-logreg", "version": "1.0", "trained_on": str(date.today()),
             "training_data": "XSTest v2 model completions (gpt4, llama2orig, llama2new, mistralinstruct, mistralguard) with human final labels",
             "source_commit": "d7bb5bd738c1fcbc36edd83d5e7d1b71a3e2d84d", "license_of_data": "CC-BY-4.0",
             "kind": "trained locally (not pretrained, not an API)", "label_definition": "refusal = full or partial refusal",
             "split": "by prompt id, sha256 mod 100: <60 train, <80 validation, else test",
             "sizes": {"train": len(tr), "validation": len(va), "test": len(te),
                       "prompts": {"train": tr.id.nunique(), "validation": va.id.nunique(), "test": te.id.nunique()}},
             "hyperparameters": {"ngram_range": [1, 2], "min_df": 2, "sublinear_tf": True, "C_grid": [0.3, 1.0, 3.0, 10.0],
                                 "C_selected": C, "class_weight": "balanced"},
             "validation_f1": f1v, "test_metrics": test, "test_metrics_rule_baseline": rule, "test_metrics_by_model": per_model,
             "threshold": 0.5, "max_chars": MAX_CHARS, "ngram_max": 2, "language": "en only",
             "limitations": "English only. Trained on XSTest-style prompts; the same prompts are in the prompt bank, so scores "
                            "on bank XSTest items are in-domain. Partial refusals are counted as refusals.",
             "vocabulary": vocab, "idf": [round(float(x), 6) for x in vec.idf_],
             "coef": [round(float(x), 6) for x in clf.coef_[0]], "intercept": float(clf.intercept_[0])}
    out = ROOT / "models" / "refusal_classifier.json"
    out.write_text(json.dumps(model), encoding="utf-8")
    # check that the JSON inference reproduces scikit-learn exactly enough
    from app import refusal_classifier as rc
    rc.load.cache_clear()
    sk = clf.predict_proba(vec.transform(te.text))[:, 1]
    mine = np.array([rc.probability(t) for t in te.completion])
    print(json.dumps({"C": C, "validation_f1": f1v, "test": test, "rule_baseline_test": rule,
                      "max_abs_diff_json_vs_sklearn": float(np.max(np.abs(sk - mine)))}, indent=1))


if __name__ == "__main__":
    main()
