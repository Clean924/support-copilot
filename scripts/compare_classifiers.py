"""Compare TF-IDF vs sentence-embedding classifiers.

Both models are evaluated on (1) the held-out Bitext test split and
(2) a small hand-written paraphrase set (evals/paraphrase_set.json) that
mimics how real users phrase tickets. The gap between the two scores is
the point: synthetic test data flatters keyword-based models.
"""

from __future__ import annotations

import json
import re
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split

DATA_PATH = Path("data/raw/bitext_customer_support.csv")
PARAPHRASE_PATH = Path("evals/paraphrase_set.json")
RESULTS_PATH = Path("evals/classifier_comparison.json")
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
RANDOM_STATE = 42


def load_split() -> tuple[pd.DataFrame, pd.DataFrame]:
    df = pd.read_csv(DATA_PATH).dropna(subset=["instruction", "category", "intent"]).copy()
    df["key"] = df["instruction"].map(lambda x: re.sub(r"\s+", " ", str(x).strip().lower()))
    df = df.drop_duplicates(subset=["key"]).reset_index(drop=True)
    return train_test_split(df, test_size=0.2, random_state=RANDOM_STATE, stratify=df["intent"])


def evaluate(predict_fn, texts, labels) -> dict:
    pred, conf = predict_fn(list(texts))
    return {
        "macro_f1": round(float(f1_score(labels, pred, average="macro")), 4),
        "accuracy": round(float(np.mean(np.array(pred) == np.array(labels))), 4),
        "mean_confidence": round(float(np.mean(conf)), 4),
    }


def main() -> None:
    train, test = load_split()
    paraphrase = json.loads(PARAPHRASE_PATH.read_text())
    para_texts = [p["text"] for p in paraphrase]
    para_labels = [p["intent"] for p in paraphrase]

    # --- TF-IDF baseline (already trained) ---
    tfidf = joblib.load("artifacts/model.joblib")["pipeline"]

    def tfidf_predict(texts):
        proba = tfidf.predict_proba(texts)
        return tfidf.classes_[proba.argmax(axis=1)], proba.max(axis=1)

    # --- Embedding classifier ---
    from sentence_transformers import SentenceTransformer

    encoder = SentenceTransformer(EMBEDDING_MODEL)
    start = time.perf_counter()
    train_emb = encoder.encode(train["instruction"].tolist(), batch_size=256, show_progress_bar=False)
    clf = LogisticRegression(max_iter=1000, alpha=0.1)
    clf.fit(train_emb, train["intent"])
    embed_train_seconds = time.perf_counter() - start

    def embed_predict(texts):
        emb = encoder.encode(texts, batch_size=256, show_progress_bar=False)
        proba = clf.predict_proba(emb)
        return clf.classes_[proba.argmax(axis=1)], proba.max(axis=1)

    results = {
        "embedding_model": EMBEDDING_MODEL,
        "tfidf": {
            "bitext_test": evaluate(tfidf_predict, test["instruction"], test["intent"]),
            "paraphrase_set": evaluate(tfidf_predict, para_texts, para_labels),
        },
        "embedding": {
            "bitext_test": evaluate(embed_predict, test["instruction"], test["intent"]),
            "paraphrase_set": evaluate(embed_predict, para_texts, para_labels),
            "train_seconds_including_encoding": round(embed_train_seconds, 2),
        },
        "note": "Paraphrase set is hand-written (20 examples) to probe distribution shift; Bitext test scores are optimistic because the dataset is synthetic.",
    }
    print(json.dumps(results, indent=2))
    RESULTS_PATH.write_text(json.dumps(results, indent=2) + "\n")

    # Show per-example paraphrase predictions for inspection.
    for name, fn in [("tfidf", tfidf_predict), ("embedding", embed_predict)]:
        pred, conf = fn(para_texts)
        print(f"\n{name} paraphrase predictions:")
        for text, gold, p, c in zip(para_texts, para_labels, pred, conf):
            mark = "OK " if p == gold else "MISS"
            print(f"  [{mark}] gold={gold:<28} pred={p:<28} conf={c:.2f}  {text}")


if __name__ == "__main__":
    main()
