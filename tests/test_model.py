import numpy as np
import pandas as pd
import pytest

from freight_rate.data import TARGET, clean, day_index
from freight_rate.model import FreightRateModel, days_into_quarter, label_inlier_mask, label_log_ratio


def small_model(**overrides):
    return FreightRateModel(**{"max_iter": 200, "learning_rate": 0.1, **overrides})


@pytest.fixture(scope="module")
def split(synthetic_loads):
    frame, corrupted = synthetic_loads
    frame = clean(frame)
    past = (frame["date"] < "2025-09-01").to_numpy()
    return frame[past], corrupted[past], frame[~past], corrupted[~past]


@pytest.fixture(scope="module")
def fitted(split):
    train, *_ = split
    return small_model().fit(train)


def test_inlier_mask_flags_injected_corrupted_rates(split):
    train, corrupted, *_ = split
    inliers = label_inlier_mask(train, max_iter=100, learning_rate=0.1)

    assert (~inliers[corrupted]).mean() >= 0.95
    assert (~inliers[~corrupted]).mean() <= 0.01


def test_label_log_ratio_separates_corrupted_rates(split):
    train, corrupted, *_ = split
    log_ratio = label_log_ratio(train, max_iter=100, learning_rate=0.1)

    assert np.median(np.abs(log_ratio[corrupted])) > np.log(2)
    assert np.median(np.abs(log_ratio[~corrupted])) < 0.03


def test_days_into_quarter():
    days = day_index(pd.Series(["2025-01-01", "2025-03-31", "2025-04-01", "2025-12-31"]))
    assert days_into_quarter(days).tolist() == [0.0, 89.0, 0.0, 91.0]


def test_ablation_switches(split):
    train, *_ = split
    subset = train.sample(1500, random_state=2)

    unfiltered = small_model(max_iter=50, filter_corrupted_labels=False).fit(subset)
    assert unfiltered.n_outliers_ == 0

    no_level = small_model(max_iter=50, use_time_level=False).fit(subset)
    assert (no_level.level_ == 0).all() and no_level.trend_per_day_ == 0.0
    assert np.all(no_level.time_level(np.array([no_level.level_.index[-1] + 30])) == 0.0)

    flat = small_model(max_iter=50, use_trend=False, use_quarter_shape=False).fit(subset)
    assert flat.trend_per_day_ == 0.0 and (flat.quarter_shape_ == 0).all()
    future = flat.level_.index[-1] + np.array([1, 40])
    assert flat.time_level(future) == pytest.approx([flat.recent_level_] * 2)


def test_level_keeps_quarter_start_step_sharp(split):
    train, *_ = split
    frame = train[train["date"] < "2025-07-01"].copy()
    new_quarter = (frame["date"] >= "2025-04-01").to_numpy()
    frame.loc[new_quarter, TARGET] *= 1.1

    level = small_model(max_iter=100).fit(frame).level_
    quarter_end, quarter_start = day_index(pd.Series(["2025-03-31", "2025-04-01"]))

    assert level.loc[quarter_start] - level.loc[quarter_end] > 0.8 * np.log(1.1)


def test_forecast_adds_trend_and_quarter_shape(fitted):
    last = fitted.level_.index[-1]
    future = np.array([last + 1, last + 45])
    positions = days_into_quarter(future).astype(int)

    expected = (
        fitted.recent_level_
        + fitted.trend_per_day_ * (future - fitted.level_anchor_day_)
        + fitted.quarter_shape_.loc[positions].to_numpy()
        - fitted.recent_quarter_shape_
    )
    assert fitted.time_level(future) == pytest.approx(expected)
    assert list(fitted.quarter_shape_.index) == list(range(92))
    assert fitted.quarter_shape_.notna().all()


def test_fit_excludes_corrupted_rates(fitted, split):
    _, corrupted, *_ = split
    assert abs(fitted.n_outliers_ - corrupted.sum()) <= 0.2 * corrupted.sum()


def test_predicts_future_rates_accurately(fitted, split):
    *_, test, test_corrupted = split
    actual = test[TARGET].to_numpy()[~test_corrupted]
    predicted = fitted.predict(test)[~test_corrupted]

    assert np.isfinite(predicted).all() and (predicted > 0).all()
    assert np.mean(np.abs(predicted - actual) / actual) < 0.04


def test_time_level_follows_fit_in_sample(fitted):
    first, last = fitted.level_.index[0], fitted.level_.index[-1]

    assert fitted.time_level(np.array([first, last])) == pytest.approx(fitted.level_.iloc[[0, -1]].to_numpy())
    assert fitted.time_level(np.array([first - 10]))[0] == pytest.approx(fitted.level_.iloc[0])

    assert fitted.trend_per_day_ > 0, "synthetic rates trend upward"


def test_predict_handles_missing_values_and_unknown_equipment(fitted, split):
    *_, test, _ = split
    rows = test.head(3).copy()
    rows["weight"] = np.nan
    rows["market_index"] = np.nan
    rows["equipment"] = "Box Truck"

    predicted = fitted.predict(rows)
    assert np.isfinite(predicted).all() and (predicted > 0).all()


def test_fit_is_deterministic(split):
    train, _, test, _ = split
    subset = train.sample(1500, random_state=1)
    first = small_model(max_iter=50).fit(subset).predict(test.head(50))
    second = small_model(max_iter=50).fit(subset).predict(test.head(50))
    np.testing.assert_array_equal(first, second)


def test_predict_does_not_mutate_input(fitted, split):
    *_, test, _ = split
    rows = test.head(20)
    before = rows.copy()
    fitted.predict(rows)
    pd.testing.assert_frame_equal(rows, before)
