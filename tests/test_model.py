"""Инварианты ранжирования и сверка сохранённой модели со снимком test."""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from mlproject import data as data_mod
from mlproject.metrics import compute_all
from mlproject.train import predict

pytestmark = pytest.mark.model


def test_probabilities_are_valid(smoke_model, splits, cfg):
    X, _ = data_mod.xy(splits["test"], cfg)
    proba = smoke_model.predict_proba(X)
    assert proba.shape == (len(X), 2)
    assert np.all((proba >= 0) & (proba <= 1))
    assert np.allclose(proba.sum(axis=1), 1)


def test_smoke_model_beats_dummy(smoke_model, splits, cfg):
    X, y = data_mod.xy(splits["test"], cfg)
    pred, proba = predict(smoke_model, X, cfg)
    score = compute_all(cfg["task"]["type"], y, pred, proba)[cfg["metric"]["primary"]]
    # AP константы равна частоте подписок именно в рассматриваемом периоде.
    assert score > y.mean(), f"AP бустинга {score:.3f}, AP константы {y.mean():.3f}"


def test_prediction_ignores_id(smoke_model, splits, cfg):
    X, _ = data_mod.xy(splits["test"].head(50), cfg)
    shuffled = X.copy()
    id_col = cfg["data"]["id_column"]
    shuffled[id_col] = shuffled[id_col].sample(frac=1, random_state=0).to_numpy()
    np.testing.assert_allclose(smoke_model.predict_proba(X), smoke_model.predict_proba(shuffled))


def test_deployed_model_matches_snapshot(model_path, sample_df, cfg):
    root = Path(cfg["_root"])
    model = joblib.load(model_path)
    snapshot = pd.read_parquet(root / "reports/predictions_test.parquet")
    subset = sample_df.merge(snapshot, on="row_id", validate="one_to_one")
    assert len(subset) >= 200
    columns = cfg["features"]["numeric"] + cfg["features"]["categorical"]
    predictions, probabilities = predict(model, subset[columns], cfg)
    np.testing.assert_allclose(probabilities[:, 1], subset["calibrated__proba__1"], atol=1e-8)
    np.testing.assert_array_equal(predictions, subset["calibrated__pred"])


def test_sample_future_window_beats_constant(model_path, sample_df, cfg):
    model = joblib.load(model_path)
    summary = json.loads((Path(cfg["_root"]) / "reports/split_summary.json").read_text())
    first, last = summary["row_ranges"]["test"]
    future = sample_df[sample_df.row_id.between(first, last)]
    X, y = data_mod.xy(future, cfg)
    labels, probabilities = predict(model, X, cfg)
    ap = compute_all("binary", y, labels, probabilities)["pr_auc"]
    assert ap >= cfg["metric"]["threshold"]
    assert ap > y.mean()


def test_no_duration_or_label_inference(model_path, sample_df):
    model = joblib.load(model_path)
    X = sample_df.iloc[:80].drop(columns=["row_id", "y"])
    other = X.assign(duration=2500, y=1, row_id=100000)
    np.testing.assert_allclose(model.predict_proba(X), model.predict_proba(other))
