from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

try:
    from textblob import TextBlob
except ImportError:  # Optional text sentiment display.
    TextBlob = None

INTENT_LABELS = {"study": "Focused Learning", "fitness": "Physical Training", "personal": "Personal Management", "social": "Social Time", "other": "General Activity"}
EMPTY_SENTIMENT = {"polarity": 0.0, "subjectivity": 0.0}
EMPTY_CLUSTERS = {"clusters": [], "centers": []}
EMPTY_RECOMMENDATION = {"recommendation": "Review your plan and add one concrete task", "reason": "A clear task is needed before the system can rank next actions."}
DATA_PATH = Path(__file__).resolve().parents[2] / "data" / "intents.csv"
CONFIDENCE_THRESHOLD = 0.35


def preprocess_text(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9\s]", " ", (text or "").lower())).strip()


@lru_cache(maxsize=1)
def _intent_pipeline() -> Pipeline:
    frame = pd.read_csv(DATA_PATH)
    pipeline = Pipeline([("tfidf", TfidfVectorizer(preprocessor=preprocess_text, ngram_range=(1, 2))), ("classifier", LogisticRegression(max_iter=1000, random_state=42))])
    pipeline.fit(frame["text"], frame["label"])
    return pipeline


def predict_intent(text: str) -> dict[str, Any]:
    cleaned = preprocess_text(text)
    if not cleaned:
        return {"intent": "other", "confidence": 0.0}
    pipeline = _intent_pipeline()
    probabilities = pipeline.predict_proba([cleaned])[0]
    index = int(np.argmax(probabilities))
    confidence = float(probabilities[index])
    label = str(pipeline.named_steps["classifier"].classes_[index])
    if confidence < CONFIDENCE_THRESHOLD:
        label = "other"
    return {"intent": label, "confidence": round(confidence, 2)}


def vectorize_text(text: str) -> list[float]:
    vector = _intent_pipeline().named_steps["tfidf"].transform([preprocess_text(text)]).toarray()[0]
    return [round(float(value), 6) for value in vector]


def get_sentiment(text: str) -> dict[str, float]:
    cleaned = preprocess_text(text)
    if not cleaned or TextBlob is None:
        return dict(EMPTY_SENTIMENT)
    sentiment = TextBlob(cleaned).sentiment
    return {"polarity": round(float(sentiment.polarity), 3), "subjectivity": round(float(sentiment.subjectivity), 3)}


def recommend_task(new_task: str | dict[str, Any], past_tasks: list[str] | list[dict[str, Any]]) -> dict[str, Any] | None:
    def text(task: Any) -> str:
        return task if isinstance(task, str) else f"{task.get('title', '')} {task.get('details', '')}".strip()
    candidates = [task for task in past_tasks if text(task).strip()]
    if not candidates:
        return None
    matrix = TfidfVectorizer(ngram_range=(1, 2)).fit_transform([text(new_task), *[text(task) for task in candidates]])
    scores = cosine_similarity(matrix[:1], matrix[1:]).flatten()
    index = int(np.argmax(scores))
    task = candidates[index]
    return {"task": task if isinstance(task, str) else task.get("title", ""), "similarity": round(float(scores[index]), 3)}


def cluster_productivity_days(timeline_points: list[dict[str, Any]]) -> dict[str, Any]:
    if not timeline_points:
        return dict(EMPTY_CLUSTERS)
    frame = pd.DataFrame([{key: point[key] for key in ("entered", "completed", "rate")} for point in timeline_points], dtype=float)
    distinct = frame.drop_duplicates()
    count = min(3, len(distinct))
    if count == 1:
        labels = np.zeros(len(frame), dtype=int)
        centers = distinct.to_numpy()
    else:
        scaler = StandardScaler()
        scaled = scaler.fit_transform(frame)
        model = KMeans(n_clusters=count, n_init=10, random_state=42)
        labels = model.fit_predict(scaled)
        centers = scaler.inverse_transform(model.cluster_centers_)
    means = {i: float(frame.loc[labels == i, "rate"].mean()) for i in set(labels)}
    if len(means) == 1:
        average_rate = next(iter(means.values()))
        names = {next(iter(means)): "low" if average_rate < 40 else "high" if average_rate >= 70 else "medium"}
    else:
        names = {cluster: ("low" if rank == 0 else "high" if rank == len(means) - 1 else "medium") for rank, cluster in enumerate(sorted(means, key=means.get))}
    clustered = [{**point, "cluster": names[int(label)]} for point, label in zip(timeline_points, labels)]
    center_rows = [{"entered": round(float(row[0]), 2), "completed": round(float(row[1]), 2), "rate": round(float(row[2]), 2), "cluster": names[i]} for i, row in enumerate(centers)]
    return {"clusters": clustered, "centers": center_rows}


def _priority_score(priority: str) -> int:
    return {"low": 1, "medium": 2, "high": 3}.get(priority, 2)


def predict_completion_probability(items: list[dict[str, Any]], *, minimum_rows: int = 8) -> dict[str, Any]:
    if not items:
        return {"probabilities": {}, "method": "fallback"}
    frame = pd.DataFrame([{"id": item["id"], "priority": _priority_score(item["priority"]), "kind": item["item_kind"], "category": item["category"], "length": len(preprocess_text(item.get("raw_text") or item["title"]).split()), "label": int(bool(item["is_completed"]))} for item in items])
    use_model = len(frame) >= minimum_rows and frame.label.nunique() == 2 and int(frame.label.value_counts().min()) >= 2
    if use_model:
        features = pd.get_dummies(frame.drop(columns=["id", "label"]), columns=["kind", "category"]).astype(float)
        model = LogisticRegression(max_iter=1000, random_state=42)
        model.fit(features, frame.label)
        values = model.predict_proba(features)[:, list(model.classes_).index(1)]
        method = "model"
    else:
        values = [min(0.95, 0.15 + row.priority * 0.18 + min(row.length, 20) * 0.01) for row in frame.itertuples()]
        method = "fallback"
    return {"probabilities": {str(i): round(float(value), 2) for i, value in zip(frame.id, values)}, "method": method}


def get_suggestions(user_data: dict[str, Any]) -> list[str]:
    tasks = user_data.get("tasks", [])
    suggestions = [f"Begin with '{tasks[0]['title']}' before switching contexts"] if tasks else []
    if user_data.get("stats", {}).get("completion_rate", 0) < 50:
        suggestions.append("Shrink today to two must-finish tasks")
    return suggestions[:4] or ["Keep your next step small and specific"]


def generate_insights(user_data: dict[str, Any]) -> dict[str, Any]:
    rate = user_data.get("stats", {}).get("completion_rate", 0)
    return {"summary": f"Primary focus is {user_data.get('primary_category', 'other')} with {rate}% recent completion.", "problems": ["Recent completion rate is low"] if rate < 50 else [], "improvements": ["Reduce task load and finish one task fully before starting another"] if rate < 50 else ["Protect the routine that is already working"]}


def recommend_next_action(user_data: dict[str, Any]) -> dict[str, str]:
    tasks = sorted(user_data.get("tasks", []), key=lambda t: _priority_score(t.get("priority", "medium")), reverse=True)
    if not tasks:
        return dict(EMPTY_RECOMMENDATION)
    return {"recommendation": f"Work on '{tasks[0]['title']}' next", "reason": "It has the highest current priority."}
