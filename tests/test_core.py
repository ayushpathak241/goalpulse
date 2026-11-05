import json

import numpy as np
import pytest

from app import db
from app.services import ml_service
from app.services.analysis import score_deviation, score_drift, score_stability
from app.server import _validate_payload


def test_intent_labels_and_confidence_fallback(monkeypatch):
    result = ml_service.predict_intent("revise calculus chapter before exam")
    assert result["intent"] == "study"
    assert 0 <= result["confidence"] <= 1

    class LowConfidence:
        named_steps = {"classifier": type("Classifier", (), {"classes_": np.array(["study", "other"])})()}
        def predict_proba(self, _):
            return np.array([[0.55, 0.45]])

    monkeypatch.setattr(ml_service, "_intent_pipeline", lambda: LowConfidence())
    monkeypatch.setattr(ml_service, "CONFIDENCE_THRESHOLD", 0.6)
    assert ml_service.predict_intent("ambiguous words")["intent"] == "other"


def test_kmeans_empty_single_distinct_and_scaled():
    assert ml_service.cluster_productivity_days([]) == {"clusters": [], "centers": []}
    same = [{"label": "Mon", "entered": 0, "completed": 0, "rate": 0}] * 2
    assert {d["cluster"] for d in ml_service.cluster_productivity_days(same)["clusters"]} == {"low"}
    excellent = [{"label": "Sun", "entered": 2, "completed": 2, "rate": 100}] * 2
    assert ml_service.cluster_productivity_days(excellent)["clusters"][0]["cluster"] == "high"
    varied = [{"label": str(i), "entered": i + 1, "completed": i, "rate": i * 25} for i in range(4)]
    result = ml_service.cluster_productivity_days(varied)
    assert len(result["clusters"]) == 4
    assert all(day["cluster"] in {"low", "medium", "high"} for day in result["clusters"])


def test_completion_predictor_fallback_and_model():
    small = [{"id": 1, "priority": "high", "item_kind": "TASK", "category": "study", "raw_text": "read book", "title": "read book", "is_completed": False}]
    assert ml_service.predict_completion_probability(small)["method"] == "fallback"
    history = []
    for index in range(10):
        history.append({**small[0], "id": index, "is_completed": index % 2 == 0, "priority": "high" if index % 2 else "low"})
    result = ml_service.predict_completion_probability(history)
    assert result["method"] == "model"
    assert len(result["probabilities"]) == 10


def test_scoring_known_inputs_and_empty():
    assert score_stability([0, 50, 100]) == 50
    assert score_drift(3, 4) == 25
    assert score_drift(0, 0) == 0
    assert score_deviation([90, 65]) == 78
    assert score_stability([]) == score_deviation([]) == 0


def test_database_crud_on_temporary_file(tmp_path, monkeypatch):
    monkeypatch.setattr(db, "DB_PATH", tmp_path / "test.sqlite")
    db.ensure_database()
    payload = {"item_kind": "TASK", "title": "Read", "details": "", "raw_text": "Read", "intent_label": "Focused Learning", "category": "study", "confidence": 0.8, "embedding": [], "priority": "medium", "is_flagged": False, "is_completed": False, "scheduled_date": "2026-01-01", "scheduled_time": None, "repeat_frequency": "none", "completed_at": None, "created_at": "2026-01-01T09:00:00"}
    item_id = db.insert_item(payload)
    assert db.item_exists(item_id)
    assert db.fetch_items()[0]["title"] == "Read"
    assert db.update_item(item_id, {"priority": "high"})
    assert db.fetch_items()[0]["priority"] == "high"
    assert db.weekly_intent_counts("2026-01-01", "2026-01-07") == [{"category": "study", "count": 1}]
    assert db.delete_item(item_id)
    assert not db.item_exists(item_id)


@pytest.mark.parametrize("payload,message", [
    ({"item_kind": "TASK"}, "title"),
    ({"title": "x", "item_kind": "TASK", "priority": "urgent"}, "priority"),
    ({"title": "x", "item_kind": "EVENT", "scheduled_date": "2026-02-30", "scheduled_time": "10:00"}, "scheduled_date"),
    ({"title": "x", "item_kind": "TASK", "details": "a" * 1001}, "details"),
    ({"title": "x", "item_kind": "TASK", "surprise": 1}, "unsupported"),
])
def test_post_validation_errors(payload, message):
    with pytest.raises(ValueError, match=message):
        _validate_payload(payload)


@pytest.mark.parametrize("kind", ["TASK", "HABIT"])
def test_post_accepts_empty_hidden_schedule_fields(kind):
    payload = {"title": "Finish assignment", "item_kind": kind, "scheduled_date": "", "scheduled_time": ""}
    cleaned = _validate_payload(payload)
    assert "scheduled_date" not in cleaned
    assert "scheduled_time" not in cleaned


def test_event_still_requires_date_and_time():
    with pytest.raises(ValueError, match="scheduled_date and scheduled_time"):
        _validate_payload({"title": "Team meeting", "item_kind": "EVENT", "scheduled_date": "", "scheduled_time": ""})


def test_patch_validation_errors():
    with pytest.raises(ValueError, match="boolean"):
        _validate_payload({"is_completed": "yes"}, patch=True)
    with pytest.raises(ValueError, match="priority"):
        _validate_payload({"priority": "urgent"}, patch=True)


