from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from functools import partial

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from freight_rate.data import FEATURES, TARGET, features_with_day
from freight_rate.model import FreightRateModel, boosted_trees, label_inlier_mask

# Each fold trains on everything before the cutoff and tests on the following
# two months, mirroring the Nov-Dec horizon of the final validation set.
BACKTEST_CUTOFFS = ("2025-05-01", "2025-07-01", "2025-09-01")
HORIZON = pd.DateOffset(months=2)

Predictor = Callable[[pd.DataFrame, pd.DataFrame], np.ndarray]


def regression_metrics(actual: np.ndarray, predicted: np.ndarray, clean: np.ndarray) -> dict[str, float]:
    """Metrics on all rows, plus on the `clean` rows whose label is not grossly corrupted."""
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    clean = np.asarray(clean, dtype=bool)
    error = np.abs(predicted - actual)
    pct_error = error / actual
    return {
        "rows": int(len(actual)),
        "mae": float(error.mean()),
        "rmse": float(np.sqrt(np.mean(error**2))),
        "mape_pct": float(100 * pct_error.mean()),
        "clean_rows_pct": float(100 * clean.mean()),
        "clean_mae": float(error[clean].mean()),
        "clean_rmse": float(np.sqrt(np.mean(error[clean] ** 2))),
        "clean_mape_pct": float(100 * pct_error[clean].mean()),
    }


def fit_predict(model_factory: Callable[[], FreightRateModel]) -> Predictor:
    return lambda train, test: model_factory().fit(train).predict(test)


def equipment_rate_per_mile_baseline(train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
    rate_per_mile = (train[TARGET] / train["distance"]).groupby(train["equipment"]).median()
    fallback = float((train[TARGET] / train["distance"]).median())
    return test["distance"].to_numpy() * test["equipment"].map(rate_per_mile).fillna(fallback).to_numpy()


def ridge_log_linear(train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
    """Linear model on log rate with the same label cleaning and a linear time trend."""
    numeric = [feature for feature in FEATURES if feature != "equipment"] + ["log_distance", "day"]

    def design(frame: pd.DataFrame) -> pd.DataFrame:
        return features_with_day(frame).assign(log_distance=np.log(frame["distance"].to_numpy()))

    clean_train = train[label_inlier_mask(train)]
    model = make_pipeline(
        ColumnTransformer(
            [
                ("equipment", OneHotEncoder(handle_unknown="ignore"), ["equipment"]),
                ("numeric", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numeric),
            ]
        ),
        Ridge(alpha=1.0),
    )
    model.fit(design(clean_train), np.log(clean_train[TARGET].to_numpy()))
    return np.exp(model.predict(design(test)))


def trees_with_date_feature(train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
    """The same trees and label cleaning, with the date as an ordinary tree feature."""
    defaults = FreightRateModel()
    clean_train = train[label_inlier_mask(train)]
    trees = boosted_trees("squared_error", defaults.max_iter, defaults.learning_rate, defaults.random_state)
    trees.fit(features_with_day(clean_train), np.log(clean_train[TARGET].to_numpy()))
    return np.exp(trees.predict(features_with_day(test)))


def default_candidates(model_factory: Callable[[], FreightRateModel] = FreightRateModel) -> dict[str, Predictor]:
    return {
        "freight_rate_model": fit_predict(model_factory),
        "equipment_rpm_baseline": equipment_rate_per_mile_baseline,
    }


MODEL_COMPARISON: dict[str, Predictor] = {
    "equipment_rpm_baseline": equipment_rate_per_mile_baseline,
    "ridge_log_linear": ridge_log_linear,
    "trees_with_date_feature": trees_with_date_feature,
    "trees_no_cleaning_no_time_level": fit_predict(
        partial(FreightRateModel, filter_corrupted_labels=False, use_time_level=False)
    ),
    "trees_no_time_level": fit_predict(partial(FreightRateModel, use_time_level=False)),
    "trees_time_level_flat": fit_predict(partial(FreightRateModel, use_trend=False, use_quarter_shape=False)),
    "trees_time_level_trend": fit_predict(partial(FreightRateModel, use_quarter_shape=False)),
    "freight_rate_model": fit_predict(FreightRateModel),
}


def backtest(
    frame: pd.DataFrame,
    candidates: Mapping[str, Predictor] | None = None,
    cutoffs: Sequence[str] = BACKTEST_CUTOFFS,
) -> pd.DataFrame:
    """Forward-chaining backtest.

    Corrupted test labels are flagged once per fold by an independent detector
    fitted on the test window, so every candidate is scored on the same clean rows
    and no candidate can exclude rows just because it predicted them badly.
    """
    candidates = default_candidates() if candidates is None else candidates
    rows = []
    for cutoff in map(pd.Timestamp, cutoffs):
        train = frame[frame["date"] < cutoff]
        test = frame[(frame["date"] >= cutoff) & (frame["date"] < cutoff + HORIZON)]
        if train.empty or test.empty:
            raise ValueError(f"backtest fold at {cutoff.date()} has no train or test rows")
        fold = f"{train['date'].min():%b}-{train['date'].max():%b} -> {test['date'].min():%b}-{test['date'].max():%b}"
        clean = label_inlier_mask(test)
        for name, predictor in candidates.items():
            metrics = regression_metrics(test[TARGET], predictor(train, test), clean)
            rows.append({"fold": fold, "model": name, **metrics})
    return pd.DataFrame(rows)
