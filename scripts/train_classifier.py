"""Train the TF-IDF ticket-classifier baseline and record its metrics.

Pipeline: deduplicate -> stratified split -> TF-IDF + Logistic Regression
-> evaluate intent and category macro F1 on the held-out test set.
"""

from __future__ import annotations

import json
import re
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

DATA_PATH = Path("data/raw/bitext_customer_support.csv")
MODEL_PATH = Path("artifacts/model.joblib")
METRICS_PATH = Path("evals/tfidf_baseline.json")
RANDOM_STATE = 42


def normalise(text: str) -> str:
    return re.sub(r"\s+", " ", str(text).strip().lower())


def load_data() -> pd.DataFrame:
    if not DATA_PATH.exists():
        raise SystemExit("Dataset not found. Run: python scripts/download_data.py")
    df = pd.read_csv(DATA_PATH)
    df = df.dropna(subset=["instruction", "category", "intent"]).copy()
    df["key"] = df["instruction"].map(normalise)
    before = len(df)
    df = df.drop_duplicates(subset=["key"]).reset_index(drop=True)
    print(f"Rows: {before} -> {len(df)} after deduplication")
    return df


def main() -> None:
    df = load_data()
    train, test = train_test_split(
        df, test_size=0.2, random_state=RANDOM_STATE, stratify=df["intent"]
    )
    print(f"Train: {len(train)}  Test: {len(test)}")

    pipeline = Pipeline(
        [
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=2)),
            ("clf", LogisticRegression(max_iter=1000, alpha=0.1)),
        ]
    )

    start = time.perf_counter()
    pipeline.fit(train["instruction"], train["intent"])
    train_seconds = time.perf_counter() - start

    start = time.perf_counter()
    pred_intent = pipeline.predict(test["instruction"])
    latency_ms = (time.perf_counter() - start) / len(test) * 1000

    intent_to_category = (
        df.groupby("intent")["category"].agg(lambda s: s.mode().iat[0]).to_dict()
    )
    pred_category = [intent_to_category[i] for i in pred_intent]

    metrics = {
        "model": "tfidf+logistic_regression",
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "dataset_rows_after_dedup": int(len(df)),
        "train_rows": int(len(train)),
        "test_rows": int(len(test)),
        "intent_macro_f1": round(float(f1_score(test["intent"], pred_intent, average="macro")), 4),
        "category_macro_f1": round(float(f1_score(test["category"], pred_category, average="macro")), 4),
        "train_seconds": round(train_seconds, 2),
        "inference_ms_per_ticket": round(latency_ms, 3),
        "note": "Bitext is synthetic/template-generated; offline scores are optimistic vs real traffic.",
    }
    print(json.dumps(metrics, indent=2))
    print(classification_report(test["intent"], pred_intent, zero_division=0))

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"pipeline": pipeline, "intent_to_category": intent_to_category}, MODEL_PATH)
    METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    METRICS_PATH.write_text(json.dumps(metrics, indent=2) + "\n")
    print(f"Model saved to {MODEL_PATH}; metrics saved to {METRICS_PATH}")


if __name__ == "__main__":
    main()
