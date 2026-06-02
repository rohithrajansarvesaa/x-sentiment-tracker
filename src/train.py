import argparse
import os
from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split

from src.preprocess import batch_clean


def load_sentiment140(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, header=None, encoding="latin-1")
    # Sentiment140 format: target, id, date, query, user, text
    if df.shape[1] >= 6:
        df = df[[0, 5]]
        df.columns = ["target", "text"]
    else:
        df.columns = ["target", "text"]
    return df


def normalize_target(target_series):
    # Sentiment140: 0=neg,2=neutral,4=pos
    return target_series.replace({0: "negative", 2: "neutral", 4: "positive"})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="CSV input (sentiment140-like)")
    parser.add_argument("--output", required=True, help="Directory to save model and vectorizer")
    args = parser.parse_args()

    outdir = Path(args.output)
    outdir.mkdir(parents=True, exist_ok=True)

    df = load_sentiment140(args.input)
    df = df.dropna(subset=["text"])  # keep all rows, we'll sample if needed

    # If the file is large, sample up to max_samples while preserving class balance when possible.
    max_samples = 200000
    if len(df) > max_samples:
        print(f"Dataset has {len(df)} rows — sampling {max_samples} rows for training")
        if df["target"].nunique() >= 2:
            # stratified sampling by original target values
            df, _ = train_test_split(df, train_size=max_samples, stratify=df["target"], random_state=42)
        else:
            # single target value in the file; sample without stratify
            df = df.sample(n=max_samples, random_state=42)

    df["sentiment"] = normalize_target(df["target"])

    # Report class distribution and guard against single-class training data
    print("Target value counts (original):")
    print(df["target"].value_counts())
    print("Mapped sentiment counts:")
    print(df["sentiment"].value_counts())
    if df["sentiment"].nunique() < 2:
        raise ValueError(
            "Training data contains fewer than 2 sentiment classes after normalization; please provide a dataset with multiple classes."
        )
    df["clean_text"] = batch_clean(df["text"].astype(str).tolist())

    X = df["clean_text"].tolist()
    y = df["sentiment"].tolist()

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.15, random_state=42, stratify=y)

    vec = TfidfVectorizer(max_features=20000, ngram_range=(1, 2))
    X_train_t = vec.fit_transform(X_train)
    X_test_t = vec.transform(X_test)

    clf = LogisticRegression(max_iter=1000)
    clf.fit(X_train_t, y_train)

    preds = clf.predict(X_test_t)
    print(classification_report(y_test, preds))

    joblib.dump(vec, outdir / "vectorizer.joblib")
    joblib.dump(clf, outdir / "model.joblib")
    print(f"Saved vectorizer and model to {outdir}")


if __name__ == "__main__":
    main()
