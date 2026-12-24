"""Time-split evaluation of completion prediction: train on older planner items, test on the newest 30%.

Run: python scripts/evaluate_completion.py
"""
import sys
from pathlib import Path

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from app.db import fetch_items  # noqa: E402
from app.services.ml_service import preprocess_text  # noqa: E402

MIN_ITEMS = 50


def main():
    items = sorted(fetch_items(), key=lambda i: (i["created_at"], i["id"]))
    if len(items) < MIN_ITEMS:
        print(f"Not enough history: {len(items)} items, need at least {MIN_ITEMS}.")
        return
    frame = pd.DataFrame([{"priority": {"low": 1, "medium": 2, "high": 3}[i["priority"]], "kind": i["item_kind"], "category": i["category"], "length": len(preprocess_text(i.get("raw_text") or i["title"]).split()), "label": int(bool(i["is_completed"]))} for i in items])
    features = pd.get_dummies(frame.drop(columns="label"), columns=["kind", "category"]).astype(float)
    cut = int(len(frame) * 0.7)
    train_y, test_y = frame.label[:cut], frame.label[cut:]
    if train_y.nunique() < 2:
        print("Older items need both completed and open examples.")
        return
    predicted = LogisticRegression(max_iter=1000, random_state=42).fit(features[:cut], train_y).predict(features[cut:])
    majority = [train_y.mode()[0]] * len(test_y)
    print(f"test items: {len(test_y)}")
    for name, metric in (("accuracy", accuracy_score), ("precision", precision_score), ("recall", recall_score), ("f1", f1_score)):
        kwargs = {} if name == "accuracy" else {"zero_division": 0}
        print(f"{name}: model {metric(test_y, predicted, **kwargs):.3f}  majority baseline {metric(test_y, majority, **kwargs):.3f}")


if __name__ == "__main__":
    main()
