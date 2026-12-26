from functools import partial

import numpy as np
import pandas as pd
import pytest

from freight_rate import evaluation
from freight_rate.data import TARGET, clean
from freight_rate.evaluation import (
    MODEL_COMPARISON,
    backtest,
    default_candidates,
    equipment_rate_per_mile_baseline,
    regression_metrics,
    ridge_log_linear,
    trees_with_date_feature,
)
from freight_rate.model import FreightRateModel, label_inlier_mask


def fast_model():
    return FreightRateModel(max_iter=60, learning_rate=0.2)


@pytest.fixture(autouse=True)
def fast_detectors(monkeypatch):
    monkeypatch.setattr(evaluation, "label_inlier_mask", partial(label_inlier_mask, max_iter=60, learning_rate=0.2))
    monkeypatch.setattr(evaluation, "FreightRateModel", fast_model)


def test_regression_metrics_reports_all_and_clean_rows():
    metrics = regression_metrics(
        np.array([100.0, 200.0, 1000.0]), np.array([110.0, 190.0, 200.0]), np.array([True, True, False])
    )

    assert metrics["rows"] == 3
    assert metrics["mae"] == pytest.approx((10 + 10 + 800) / 3)
    assert metrics["rmse"] == pytest.approx(np.sqrt((100 + 100 + 640_000) / 3))
    assert metrics["mape_pct"] == pytest.approx(100 * (0.1 + 0.05 + 0.8) / 3)
    assert metrics["clean_rows_pct"] == pytest.approx(200 / 3)
    assert metrics["clean_mae"] == pytest.approx(10)
    assert metrics["clean_rmse"] == pytest.approx(10)
    assert metrics["clean_mape_pct"] == pytest.approx(7.5)


def test_equipment_rate_per_mile_baseline():
    train = pd.DataFrame(
        {"distance": [100.0, 100.0, 200.0], "equipment": ["Dry Van", "Dry Van", "Reefer"], "posted_rate": [200.0, 220.0, 600.0]}
    )
    test = pd.DataFrame({"distance": [50.0, 10.0, 10.0], "equipment": ["Dry Van", "Reefer", "Flatbed"]})

    assert equipment_rate_per_mile_baseline(train, test).tolist() == pytest.approx([105.0, 30.0, 22.0])


def test_backtest_trains_only_on_the_past(synthetic_loads, monkeypatch):
    frame = clean(synthetic_loads[0])
    seen_train_ends = []
    original_fit = FreightRateModel.fit

    def recording_fit(self, train):
        seen_train_ends.append(train["date"].max())
        return original_fit(self, train)

    monkeypatch.setattr(FreightRateModel, "fit", recording_fit)
    metrics = backtest(frame, default_candidates(fast_model), cutoffs=["2025-07-01", "2025-09-01"])

    assert seen_train_ends == [pd.Timestamp("2025-06-30"), pd.Timestamp("2025-08-31")]
    assert metrics["fold"].unique().tolist() == ["Jan-Jun -> Jul-Aug", "Jan-Aug -> Sep-Oct"]
    assert set(metrics["model"]) == {"freight_rate_model", "equipment_rpm_baseline"}
    by_model = metrics.groupby("model")["clean_mape_pct"].mean()
    assert by_model["freight_rate_model"] < by_model["equipment_rpm_baseline"]


def test_backtest_scores_every_candidate_on_the_same_independent_clean_rows(synthetic_loads):
    frame = clean(synthetic_loads[0])
    candidates = {
        "freight_rate_model": default_candidates(fast_model)["freight_rate_model"],
        "terrible": lambda train, test: np.ones(len(test)),
    }
    metrics = backtest(frame, candidates, cutoffs=["2025-09-01"])

    clean_pct = metrics.set_index("model")["clean_rows_pct"]
    assert clean_pct["terrible"] == clean_pct["freight_rate_model"]
    assert 96 < clean_pct["freight_rate_model"] < 100, "about 2% of synthetic labels are corrupted"
    assert metrics.set_index("model").loc["terrible", "clean_mape_pct"] > 99


@pytest.mark.parametrize("predictor", [ridge_log_linear, trees_with_date_feature])
def test_alternative_models_beat_the_baseline(synthetic_loads, predictor):
    frame, corrupted = synthetic_loads
    frame = clean(frame)
    past = (frame["date"] < "2025-09-01").to_numpy()
    train, test, test_clean = frame[past], frame[~past], ~corrupted[~past]

    predicted = predictor(train, test)
    baseline = equipment_rate_per_mile_baseline(train, test)

    assert np.isfinite(predicted).all() and (predicted > 0).all()
    model_mape = regression_metrics(test[TARGET], predicted, test_clean)["clean_mape_pct"]
    baseline_mape = regression_metrics(test[TARGET], baseline, test_clean)["clean_mape_pct"]
    assert model_mape < baseline_mape


def test_model_comparison_covers_alternatives_and_ablations():
    assert list(MODEL_COMPARISON) == [
        "equipment_rpm_baseline",
        "ridge_log_linear",
        "trees_with_date_feature",
        "trees_no_cleaning_no_time_level",
        "trees_no_time_level",
        "trees_time_level_flat",
        "trees_time_level_trend",
        "freight_rate_model",
    ]


def test_backtest_rejects_empty_fold(synthetic_loads):
    with pytest.raises(ValueError, match="no train or test rows"):
        backtest(clean(synthetic_loads[0]), cutoffs=["2026-06-01"])
