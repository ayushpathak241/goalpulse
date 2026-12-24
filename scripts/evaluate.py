"""Reproducible intent model comparison and Logistic Regression evaluation."""
import json
import re
from pathlib import Path

import pandas as pd
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import GroupKFold, StratifiedKFold, cross_val_predict, cross_validate, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).resolve().parents[1]
SEED = 42
# The synthetic rows are 75 core phrases wrapped in filler words; strip the wrappers to group them.
PREFIX = r"^(today i need to|remember to|make time to|before bedtime,|my plan is to|i want to|this afternoon,|please help me|i should|add a task to)\s+"
SUFFIX = r"\s+(today|on my own|tomorrow morning|before lunch|with a clear plan|for an hour|after work|and track progress|before friday|this evening)$"
REAL = ROOT / "data" / "real_tasks.csv"


def core_phrase(text):
    return re.sub(SUFFIX, "", re.sub(PREFIX, "", text.lower()))


def scores(y_true, y_pred):
    return {"n": len(y_true), "accuracy": round(float(accuracy_score(y_true, y_pred)), 4), "macro_f1": round(float(f1_score(y_true, y_pred, average="macro")), 4)}


def model_pipeline(model):
    return Pipeline([("tfidf", TfidfVectorizer(ngram_range=(1, 2))), ("classifier", model)])


def main():
    data = pd.read_csv(ROOT / "data" / "intents.csv")
    x_train, x_test, y_train, y_test = train_test_split(data.text, data.label, test_size=0.2, random_state=SEED, stratify=data.label)
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=SEED),
        "Multinomial Naive Bayes": MultinomialNB(),
        "Linear SVM": LinearSVC(random_state=SEED),
        "KNN": KNeighborsClassifier(n_neighbors=5),
        "Decision Tree": DecisionTreeClassifier(random_state=SEED),
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=SEED),
    }
    comparison = {}
    print("Model comparison (same 80/20 stratified holdout; 5-fold CV on training split)")
    print(f"{'Model':<25} {'Accuracy':>10} {'Macro-F1':>10} {'CV accuracy':>12} {'CV macro-F1':>12}")
    for name, estimator in models.items():
        pipeline = model_pipeline(estimator)
        cv = cross_validate(pipeline, x_train, y_train, cv=folds, scoring={"accuracy": "accuracy", "macro_f1": "f1_macro"})
        pipeline.fit(x_train, y_train)
        predicted = pipeline.predict(x_test)
        result = {"accuracy": round(float(accuracy_score(y_test, predicted)), 4), "macro_f1": round(float(f1_score(y_test, predicted, average="macro")), 4), "cv_accuracy_mean": round(float(cv["test_accuracy"].mean()), 4), "cv_macro_f1_mean": round(float(cv["test_macro_f1"].mean()), 4)}
        comparison[name] = result
        print(f"{name:<25} {result['accuracy']:>10.4f} {result['macro_f1']:>10.4f} {result['cv_accuracy_mean']:>12.4f} {result['cv_macro_f1_mean']:>12.4f}")
    baseline = model_pipeline(DummyClassifier(strategy="most_frequent"))
    baseline.fit(x_train, y_train)
    baseline_pred = baseline.predict(x_test)
    prod = model_pipeline(models["Logistic Regression"])
    prod.fit(x_train, y_train)
    predictions = prod.predict(x_test)
    labels = sorted(data.label.unique())
    groups = data.text.map(core_phrase)
    held_out = cross_val_predict(model_pipeline(models["Logistic Regression"]), data.text, data.label, cv=GroupKFold(5), groups=groups)
    report = {
        "phrase_held_out": {"unique_phrases": int(groups.nunique()), **scores(data.label, held_out)},
        "dataset": {"rows": len(data), "class_counts": data.label.value_counts().sort_index().to_dict(), "synthetic": True},
        "split": {"test_size": 0.2, "random_state": SEED, "stratified": True, "cv_folds": 5},
        "logistic_regression": {"accuracy": round(float(accuracy_score(y_test, predictions)), 4), "per_class": classification_report(y_test, predictions, labels=labels, output_dict=True, zero_division=0), "confusion_matrix": confusion_matrix(y_test, predictions, labels=labels).tolist(), "labels": labels},
        "majority_baseline": {"accuracy": round(float(accuracy_score(y_test, baseline_pred)), 4), "macro_f1": round(float(f1_score(y_test, baseline_pred, average="macro")), 4)},
    }
    if REAL.exists():
        real = pd.read_csv(REAL).dropna()
        if len(real):
            everything = model_pipeline(models["Logistic Regression"]).fit(data.text, data.label)
            report["real_tasks"] = scores(real.label, everything.predict(real.text))
    for key in ("phrase_held_out", "real_tasks"):
        if key in report:
            print(f"{key}: {report[key]}")
    (ROOT / "reports").mkdir(exist_ok=True)
    (ROOT / "reports" / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    (ROOT / "reports" / "model_comparison.json").write_text(json.dumps(comparison, indent=2) + "\n")
    print("\nLogistic Regression evaluation")
    print(classification_report(y_test, predictions, labels=labels, zero_division=0))
    print("Confusion matrix (labels=" + ", ".join(labels) + "):")
    print(confusion_matrix(y_test, predictions, labels=labels))
    print(f"Majority baseline accuracy: {report['majority_baseline']['accuracy']:.4f}; macro-F1: {report['majority_baseline']['macro_f1']:.4f}")
    print("Saved reports/metrics.json and reports/model_comparison.json")


if __name__ == "__main__":
    main()
