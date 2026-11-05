import unittest
from datetime import date, timedelta

from app.services.analysis import analyze_timeline
from app.services.intent import extract_intent
from app.services.planner import occurs_on


def make_item(
    item_id,
    item_kind,
    title,
    details,
    created_at,
    *,
    priority="medium",
    is_completed=False,
    scheduled_date=None,
    scheduled_time=None,
    repeat_frequency="none",
    completed_at=None,
):
    raw_text = f"{title}. {details}".strip(". ").strip()
    intent = extract_intent(raw_text or title)
    return {
        "id": item_id,
        "item_kind": item_kind,
        "title": title,
        "details": details,
        "raw_text": raw_text or title,
        "intent_label": intent["intent_label"],
        "category": intent["category"],
        "confidence": intent["confidence"],
        "embedding": intent["embedding"],
        "priority": priority,
        "is_flagged": False,
        "is_completed": is_completed,
        "scheduled_date": scheduled_date,
        "scheduled_time": scheduled_time,
        "repeat_frequency": repeat_frequency,
        "completed_at": completed_at,
        "created_at": created_at,
    }


class AnalysisTests(unittest.TestCase):
    def test_high_priority_open_task_becomes_active_focus(self):
        today = date.today()
        items = [
            make_item(
                1,
                "TASK",
                "Study algorithms",
                "Finish graph revision",
                f"{today.isoformat()}T08:00:00+05:30",
                priority="high",
                scheduled_date=today.isoformat(),
            ),
            make_item(
                2,
                "EVENT",
                "Movie night",
                "Watch a movie with friends",
                f"{(today + timedelta(days=1)).isoformat()}T20:00:00+05:30",
                priority="low",
                scheduled_date=(today + timedelta(days=1)).isoformat(),
                scheduled_time="20:00",
            ),
        ]

        analysis = analyze_timeline(items)

        self.assertEqual(analysis["summary"]["stated_goal"], "Study algorithms")
        self.assertEqual(analysis["summary"]["primary_category"], "study")

    def test_deviation_alert_is_generated_from_logged_item(self):
        today = date.today()
        items = [
            make_item(
                1,
                "TASK",
                "OS exam preparation",
                "Revise process scheduling",
                f"{today.isoformat()}T09:00:00+05:30",
                priority="high",
                scheduled_date=today.isoformat(),
            ),
            make_item(
                2,
                "EVENT",
                "Movie outing",
                "Watch a late night show",
                f"{today.isoformat()}T19:00:00+05:30",
                priority="high",
                scheduled_date=today.isoformat(),
                scheduled_time="19:00",
            ),
        ]

        analysis = analyze_timeline(items)

        self.assertEqual(len(analysis["alerts"]), 1)
        self.assertEqual(analysis["alerts"][0]["timestamp"], f"{today.isoformat()}T19:00:00+05:30")
        self.assertGreater(analysis["scores"]["deviation"], 0)

    def test_stability_uses_weekly_completion_ratio(self):
        today = date.today()
        items = [
            make_item(1, "TASK", "Task A", "Alpha", f"{(today-timedelta(days=2)).isoformat()}T09:00:00+05:30", priority="medium", scheduled_date=(today-timedelta(days=2)).isoformat(), is_completed=True, completed_at=f"{(today-timedelta(days=2)).isoformat()}T18:00:00+05:30"),
            make_item(2, "TASK", "Task B", "Beta", f"{(today-timedelta(days=1)).isoformat()}T09:00:00+05:30", priority="medium", scheduled_date=(today-timedelta(days=1)).isoformat(), is_completed=False),
            make_item(3, "TASK", "Task C", "Gamma", f"{today.isoformat()}T09:00:00+05:30", priority="medium", scheduled_date=today.isoformat(), is_completed=True, completed_at=f"{today.isoformat()}T20:00:00+05:30"),
        ]

        analysis = analyze_timeline(items)

        self.assertGreater(analysis["scores"]["stability"], 0)
        self.assertLessEqual(analysis["scores"]["stability"], 100)

    def test_daily_habit_occurs_on_future_day(self):
        habit = make_item(
            3,
            "HABIT",
            "Morning workout",
            "Strength training",
            "2026-04-25T07:00:00+05:30",
            repeat_frequency="daily",
            scheduled_date="2026-04-25",
        )

        self.assertTrue(occurs_on(habit, date(2026, 4, 28)))

    def test_empty_timeline_is_safe(self):
        analysis = analyze_timeline([])
        self.assertEqual(analysis["scores"]["stability"], 0)
        self.assertEqual(analysis["summary"]["entry_count"], 0)


if __name__ == "__main__":
    unittest.main()
