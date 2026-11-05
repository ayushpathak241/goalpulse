"""Project intent TF-IDF vectors into two dimensions for a visual check."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache" / "matplotlib"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.feature_extraction.text import TfidfVectorizer

def main():
    frame = pd.read_csv(ROOT / "data" / "intents.csv")
    vectors = TfidfVectorizer(ngram_range=(1, 2)).fit_transform(frame.text).toarray()
    pca = PCA(n_components=2, random_state=42)
    coordinates = pca.fit_transform(vectors)
    variance = pca.explained_variance_ratio_
    print("PCA explained variance ratio:", [round(float(value), 4) for value in variance])
    fig, axis = plt.subplots(figsize=(9, 6))
    for label in sorted(frame.label.unique()):
        selected = frame.label == label
        axis.scatter(coordinates[selected, 0], coordinates[selected, 1], label=label, alpha=0.75, s=24)
    axis.set(title="Synthetic task intents (TF-IDF projected with PCA)", xlabel="Principal component 1", ylabel="Principal component 2")
    axis.legend(title="Intent")
    fig.tight_layout()
    (ROOT / "reports").mkdir(exist_ok=True)
    fig.savefig(ROOT / "reports" / "intent_pca.png", dpi=150)
    print("Saved reports/intent_pca.png")


if __name__ == "__main__":
    main()
