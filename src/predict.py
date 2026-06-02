from datetime import datetime
from typing import Optional

import joblib
import pandas as pd


def load_model(model_path: str, vec_path: str):
    model = joblib.load(model_path)
    vec = joblib.load(vec_path)
    return model, vec


def predict_dataframe(df: pd.DataFrame, model, vec, text_col: str = "text") -> pd.DataFrame:
    df = df.copy()
    df["clean_text"] = df[text_col].astype(str)
    X = vec.transform(df["clean_text"].tolist())
    df["sentiment"] = model.predict(X)
    return df


def aggregate_sentiment(df: pd.DataFrame, time_col: str, freq: str = "H") -> pd.DataFrame:
    d = df.copy()
    d[time_col] = pd.to_datetime(d[time_col])
    d = d.set_index(time_col)
    counts = d.groupby(pd.Grouper(freq=freq))["sentiment"].value_counts().unstack(fill_value=0)
    percent = counts.divide(counts.sum(axis=1), axis=0)
    percent = percent.reset_index()
    return percent
