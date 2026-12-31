"""Objective 2: Sentiment classification benchmark on the IMDB movie reviews dataset."""

import json
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from textblob import TextBlob

HTML_TAG_RE = re.compile(r"<[^>]+>")
NON_ALPHA_RE = re.compile(r"[^a-zA-Z\s]")


def clean_text(text: str) -> str:
    text = HTML_TAG_RE.sub(" ", str(text))
    text = NON_ALPHA_RE.sub(" ", text).lower()
    return re.sub(r"\s+", " ", text).strip()


def evaluate_model(name: str, y_true, y_pred) -> dict:
    acc = accuracy_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred, pos_label=1)
    cm = confusion_matrix(y_true, y_pred)
    report = classification_report(y_true, y_pred, target_names=["negative", "positive"], output_dict=True)
    print(f"\n=== {name} ===")
    print(f"Accuracy: {acc:.4f} | F1 (positive): {f1:.4f}")
    return {
        "model": name,
        "accuracy": round(float(acc), 4),
        "f1_score": round(float(f1), 4),
        "precision": round(float(report["positive"]["precision"]), 4),
        "recall": round(float(report["positive"]["recall"]), 4),
        "confusion_matrix": cm.tolist(),
    }


def main():
    base = Path(__file__).parent
    csv_path = base / "dataset_raw"
    plots_dir = base / "plots"
    results_dir = base / "results"
    plots_dir.mkdir(exist_ok=True)
    results_dir.mkdir(exist_ok=True)

    df = pd.read_csv(csv_path)
    print(f"Loaded dataset: {len(df)} rows | classes: {df['sentiment'].value_counts().to_dict()}")

    # Save a lightweight 200-row sample CSV inside repo for quick inspection
    sample_dir = base / "data"
    sample_dir.mkdir(exist_ok=True)
    df.head(200).to_csv(sample_dir / "imdb_sample_200.csv", index=False)

    # Use 20,000 stratified reviews for fast reproducible benchmarking across all 4 approaches
    df_work, _ = train_test_split(df, train_size=20000, stratify=df["sentiment"], random_state=42)
    df_work = df_work.copy()
    df_work["clean_review"] = df_work["review"].map(clean_text)
    df_work["label"] = (df_work["sentiment"] == "positive").astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        df_work["clean_review"],
        df_work["label"],
        test_size=0.2,
        stratify=df_work["label"],
        random_state=42,
    )

    # 1. TextBlob rule-based baseline
    tb_preds = [1 if TextBlob(text).sentiment.polarity >= 0 else 0 for text in X_test]
    metrics = [evaluate_model("TextBlob (Lexicon)", y_test, tb_preds)]

    # TF-IDF Vectorization for classical ML models
    vectorizer = TfidfVectorizer(max_features=20000, ngram_range=(1, 2), stop_words="english")
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    # 2. Multinomial Naive Bayes
    nb = MultinomialNB(alpha=0.5)
    nb.fit(X_train_vec, y_train)
    nb_preds = nb.predict(X_test_vec)
    metrics.append(evaluate_model("Multinomial Naive Bayes", y_test, nb_preds))

    # 3. Linear SVM
    svm = LinearSVC(C=0.5, random_state=42)
    svm.fit(X_train_vec, y_train)
    svm_preds = svm.predict(X_test_vec)
    metrics.append(evaluate_model("Linear SVM", y_test, svm_preds))

    # 4. Random Forest
    rf = RandomForestClassifier(n_estimators=120, max_depth=35, n_jobs=-1, random_state=42)
    rf.fit(X_train_vec, y_train)
    rf_preds = rf.predict(X_test_vec)
    metrics.append(evaluate_model("Random Forest", y_test, rf_preds))

    (results_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    # Plot 1: Accuracy & F1 comparison bar chart
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, ax = plt.subplots(figsize=(9, 4.8), dpi=140)
    names = [m["model"] for m in metrics]
    accs = [m["accuracy"] * 100 for m in metrics]
    f1s = [m["f1_score"] * 100 for m in metrics]
    x = np.arange(len(names))
    w = 0.36
    b1 = ax.bar(x - w / 2, accs, w, label="Accuracy (%)", color="#1d4ed8")
    b2 = ax.bar(x + w / 2, f1s, w, label="F1 Score (%)", color="#0f766e")
    ax.set_ylim(50, 100)
    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=10)
    ax.set_ylabel("Score (%)")
    ax.set_title("IMDB Sentiment Classification — Model Comparison (n=20,000, 80/20 split)")
    ax.legend()
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(f"{h:.1f}%", (bar.get_x() + bar.get_width() / 2, h + 0.6), ha="center", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(plots_dir / "model_comparison.png")
    plt.close(fig)

    # Plot 2: 2x2 confusion matrices
    fig, axes = plt.subplots(2, 2, figsize=(9.5, 8), dpi=140)
    for ax, m in zip(axes.flat, metrics):
        sns.heatmap(
            np.array(m["confusion_matrix"]),
            annot=True,
            fmt="d",
            cmap="Blues",
            cbar=False,
            xticklabels=["Neg", "Pos"],
            yticklabels=["Neg", "Pos"],
            ax=ax,
        )
        ax.set_title(f"{m['model']} (Acc {m['accuracy']*100:.1f}%)")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
    fig.tight_layout()
    fig.savefig(plots_dir / "confusion_matrices.png")
    plt.close(fig)
    print("\nSaved metrics and plots successfully.")


if __name__ == "__main__":
    main()
