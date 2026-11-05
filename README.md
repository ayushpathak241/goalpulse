# GoalPulse

GoalPulse is a daily planning dashboard that classifies task intent, tracks completion, estimates completion probability, groups daily performance patterns, and reports focus drift and conflicts. It uses a small Python built-in HTTP server, SQLite, scikit-learn, and a vanilla JavaScript dashboard.

## What it does

- Classifies task text into `study`, `fitness`, `personal`, `social`, or `other` with a TF-IDF unigram/bigram and Logistic Regression pipeline. The 250-row labelled dataset in `data/intents.csv` is **synthetic**, for demonstration and evaluation only. Predictions below 0.35 confidence are returned as `other`.
- Clusters daily task completion with scaled K-Means. Cluster names are ordered by mean completion rate; fewer distinct days result in fewer clusters.
- Estimates task completion with Logistic Regression after at least eight history rows and at least two examples of each outcome; otherwise a transparent rule-based estimate is used. API analysis reports `prediction_method` as `model` or `fallback`.
- Computes stability, drift, and deviation scores and conflict alerts. See [docs/SCORING.md](docs/SCORING.md).
- Stores planner items in SQLite and serves a JSON REST API plus a static dashboard.
- Compares six classifiers and plots a PCA view of intent features.

## Stack

Python 3.9 or newer, scikit-learn, Pandas, NumPy, TextBlob, SQLite, Python's built-in HTTP server, HTML/CSS, vanilla JavaScript, pytest, and Docker. Matplotlib is used by `scripts/plot_intents.py` to save the PCA visualization.

## Architecture

```text
Browser (HTML/CSS + vanilla JS)
        | JSON fetch
        v
Python built-in HTTP server (app/server.py)
        |                         |
        v                         v
SQLite (app/db.py)       Analysis and ML services
                                  |-- TF-IDF + Logistic Regression
                                  |-- scaled K-Means
                                  |-- completion model / rule fallback
                                  |-- focus scores and conflict alerts

Offline evaluation: data/intents.csv -> scripts/evaluate.py -> reports/*.json
Visualization:      data/intents.csv -> scripts/plot_intents.py -> reports/intent_pca.png
```

## Run locally

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python run.py
```

Open <http://127.0.0.1:5000>. On an empty planner, use **Load demo data** to populate a clearly labelled sample timeline. The app creates `instance/goalpulse.db` on first start. Run `pytest -q`, `python scripts/evaluate.py`, or `python scripts/plot_intents.py` from the project root.

## Run with Docker

```bash
docker build -t goalpulse .
docker run --rm -p 5000:5000 -v goalpulse-data:/app/instance goalpulse
```

The image uses a slim Python base, runs as a non-root user, and checks `/api/dashboard` for health.

## REST API

All API responses use `{ "ok": boolean, "data": object|null, "error": string|null }`. Invalid request bodies and fields return HTTP 400 with a JSON error; unknown IDs return 404.

| Method | Path | Purpose |
|---|---|---|
| GET | `/api/items` | List planner items |
| GET | `/api/dashboard` | Items, planner summary, scores, clusters, alerts, and completion estimates |
| POST | `/api/items` | Create a task, habit, or event |
| PATCH | `/api/items/{id}` | Change `is_completed` and/or `priority` |
| DELETE | `/api/items/{id}` | Delete an item |
| POST | `/api/seed` | Add a sample timeline when the planner is empty |

Examples:

```bash
curl http://127.0.0.1:5000/api/dashboard
curl -X POST http://127.0.0.1:5000/api/items -H 'Content-Type: application/json' \\
  -d '{"item_kind":"TASK","title":"Revise database notes","details":"Review indexes","priority":"high"}'
curl -X POST http://127.0.0.1:5000/api/items -H 'Content-Type: application/json' \\
  -d '{"item_kind":"EVENT","title":"Project meeting","scheduled_date":"2026-11-06","scheduled_time":"14:30"}'
curl -X PATCH http://127.0.0.1:5000/api/items/1 -H 'Content-Type: application/json' \\
  -d '{"is_completed":true,"priority":"medium"}'
curl -X DELETE http://127.0.0.1:5000/api/items/1
```

The parameterized `weekly_intent_counts(start_date, end_date)` query in `app/db.py` groups scheduled items by intent category with SQL `GROUP BY` over a date interval.

## Intent evaluation

Run `python scripts/evaluate.py` to reproduce the stratified 80/20 holdout and five-fold training-set cross-validation. The script prints accuracy, macro-F1, class precision/recall/F1, and the confusion matrix, and writes `reports/metrics.json` and `reports/model_comparison.json`.

**Measured results (seed 42, 50-row holdout):** Logistic Regression achieved **1.0000 accuracy and macro-F1**; the majority baseline achieved **0.2000 accuracy and 0.0667 macro-F1**. Logistic Regression precision, recall, and F1 were each 1.00 for all five classes on this holdout. Its confusion matrix has 10 correct predictions per class and zero off-diagonal errors (labels: fitness, other, personal, social, study).

| Model | Holdout accuracy | Holdout macro-F1 | 5-fold CV accuracy | 5-fold CV macro-F1 |
|---|---:|---:|---:|---:|
| Logistic Regression | 1.0000 | 1.0000 | 0.9150 | 0.9115 |
| Multinomial Naive Bayes | 1.0000 | 1.0000 | 0.9000 | 0.8971 |
| Linear SVM | 1.0000 | 1.0000 | 0.9500 | 0.9465 |
| KNN | 0.8200 | 0.8269 | 0.6400 | 0.6324 |
| Decision Tree | 0.7600 | 0.7631 | 0.6050 | 0.6091 |
| Random Forest | 0.8400 | 0.8394 | 0.7550 | 0.7592 |

Logistic Regression remains the production model because the holdout results tie for the best observed scores and the app needs class probabilities for its confidence threshold; Linear SVM's higher cross-validation score is evidence to revisit with a representative dataset. The perfect holdout score is a sign of how separable these templated synthetic examples are, not evidence of real-world intent accuracy.

## Limitations and future work

- The intent examples are synthetic and templated; real language may be less predictable.
- Completion estimates train on the same stored history they score, so they are descriptive and can overfit; do not treat them as calibrated forecasts.
- The rule-based fallback is a simple heuristic, not a trained model.
- PCA is a lossy two-dimensional view, not a measure of classifier quality.
- There is no authentication or multi-user isolation; run only in a trusted local environment.
- Future work: collect consented real examples, evaluate on a time-separated dataset, calibrate completion probabilities, and add user authentication.

See [docs/INTERVIEW_NOTES.md](docs/INTERVIEW_NOTES.md) for an exact-code walkthrough and interview practice.
