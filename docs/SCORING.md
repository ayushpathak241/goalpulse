# Scoring rules

Stability and drift use the most recent seven calendar days, based on each task's scheduled date (or creation date when no date is stored). Deviation considers the logged timeline because alerts describe logged conflicts against the current focus. Empty input yields zero scores and no alerts.

## Stability

For each day with one or more tasks, calculate `daily completion rate = completed tasks / entered tasks * 100`. Stability is the arithmetic mean of those daily rates, rounded to the nearest integer. Days with no tasks are excluded. With no task-bearing days, stability is `0`.

## Drift

Select the primary category from recent activity using the weighted activity rule in `app/services/analysis.py::_primary_category`. For the week, let `N` be all items and `A` be items in that category. Drift is `round((1 - A / N) * 100)`. If no items exist, drift is `0`. When the primary category is `other`, drift is defined as `0`.

## Deviation

The analyzer emits a conflict alert when an item's category conflicts with the open focus category, or when a high-impact item differs from the primary category. High severity contributes `90`; medium severity contributes `65`. Deviation is the rounded arithmetic mean of alert severity values. With no alerts, deviation is `0`.

These are transparent planning indicators. They do not diagnose attention or productivity conditions.
