import os
from pathlib import Path

import joblib
import pandas as pd
import plotly.express as px

from src.preprocess import batch_clean
from src.predict import aggregate_sentiment


def main():
    root = Path(__file__).resolve().parents[1]
    models_dir = root / "models"
    data_path = root / "data" / "sentiment140.csv"
    out_dir = models_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading data from {data_path}")
    df = pd.read_csv(data_path, header=None, encoding="latin-1")
    # handle Sentiment140 standard format
    if df.shape[1] >= 6:
        df = df[[0, 5]]
        df.columns = ["target", "text"]
    else:
        df.columns = ["target", "text"]

    sample_n = min(5000, len(df))
    print(f"Sampling {sample_n} rows for quick test")
    df = df.sample(n=sample_n, random_state=42).reset_index(drop=True)

    # create synthetic timestamps spanning the last X hours
    # Use minute frequency for synthetic timestamps ('min' is accepted across pandas versions)
    df["timestamp"] = pd.date_range(end=pd.Timestamp.now(), periods=len(df), freq="min")

    print("Preprocessing texts...")
    df["clean_text"] = batch_clean(df["text"].astype(str).tolist())

    print("Loading model and vectorizer...")
    vec = joblib.load(models_dir / "vectorizer.joblib")
    clf = joblib.load(models_dir / "model.joblib")

    X = vec.transform(df["clean_text"].tolist())
    df["sentiment"] = clf.predict(X)

    print("Saving sample predictions to models/predictions_sample.csv")
    df.to_csv(out_dir / "predictions_sample.csv", index=False)

    print("Aggregating sentiment by hour and creating plot...")
    # use lowercase freq to be compatible across pandas versions
    percent = aggregate_sentiment(df, "timestamp", freq="h")
    id_col = percent.columns[0]
    melt = percent.melt(id_vars=[id_col], var_name="sentiment", value_name="percent")
    fig = px.line(melt, x=id_col, y="percent", color="sentiment", title="Sentiment over time (sample)")
    html_out = out_dir / "sentiment_sample_plot.html"
    fig.write_html(html_out)

    print(f"Wrote plot to {html_out} and predictions to {out_dir / 'predictions_sample.csv'}")


if __name__ == "__main__":
    main()
