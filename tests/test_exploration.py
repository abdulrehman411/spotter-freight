import numpy as np
import pandas as pd
import pytest

from freight_rate.data import clean
from freight_rate.exploration import (
    corrupted_label_bands,
    daily_level,
    data_quality_report,
    dataset_overview,
    distance_floor_summary,
    holiday_effects,
    market_index_structure,
    quarter_boundary_steps,
    rate_per_mile_by_distance,
    straight_line_miles,
)
from freight_rate.model import FreightRateModel


@pytest.fixture(scope="module")
def raw(synthetic_loads):
    frame = synthetic_loads[0].copy()
    frame.loc[0, "weight"] = -30_000
    frame.loc[1, "weight"] = np.nan
    frame.loc[2, "weight"] = 47_500
    frame.loc[3, "market_index"] = np.nan
    frame.loc[4, "distance"] = 70.0
    return frame


def test_dataset_overview(raw):
    overview = dataset_overview(raw, raw.drop(columns="posted_rate"))

    assert overview.loc["loads", "labeled"] == len(raw)
    assert overview.loc["first date", "validation"] == "2025-01-01"
    assert overview.loc["cities", "labeled"] == 5
    assert sum(overview.loc[f"{e} loads", "labeled"] for e in ["Dry Van", "Flatbed", "Reefer"]) == len(raw)


def test_data_quality_report_counts_each_issue(raw):
    unseen = raw.head(10).assign(pickup="Zulu")
    report = data_quality_report(raw, unseen)

    assert report["labeled"].to_dict() == {
        "negative weight": 1,
        "missing weight": 1,
        "weight at the 47,500 lb cap": 1,
        "missing market_index": 1,
        "distance at the 70-mile floor": 1,
        "cities not in labeled data": 0,
    }
    assert report.loc["cities not in labeled data", "validation"] == 1


def test_straight_line_miles_matches_known_distance():
    frame = pd.DataFrame({"pickup_lat": [0.0], "pickup_lon": [0.0], "delivery_lat": [0.0], "delivery_lon": [1.0]})
    assert straight_line_miles(frame)[0] == pytest.approx(69.09, abs=0.05)


def test_distance_floor_summary(raw):
    summary = distance_floor_summary(raw)
    assert summary["rows_at_floor"] == 1
    assert summary["max_distance_to_straight_line"] >= summary["median_distance_to_straight_line"]


def test_market_index_structure_separates_daily_level_from_noise(raw):
    structure = market_index_structure(raw)

    assert structure["within_day_std"] < structure["across_day_std"]
    assert set(structure["weekday_mean"].index) == {"Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"}
    assert len(structure["monthly_mean"]) == 10


def test_rate_per_mile_by_distance_returns_banded_medians(synthetic_loads):
    by_distance = rate_per_mile_by_distance(clean(synthetic_loads[0]))
    assert len(by_distance) > 1 and (by_distance > 0).all()


def test_corrupted_label_bands():
    log_ratio = np.log(np.array([0.2, 0.3, 0.98, 1.0, 1.02, 3.0, 5.0, 0.55]))
    bands = corrupted_label_bands(log_ratio)

    assert bands["low_band"] == 3 and bands["high_band"] == 2
    assert bands["low_band_range"] == pytest.approx((0.2, 0.55))
    assert bands["high_band_range"] == pytest.approx((3.0, 5.0))
    assert bands["rows_between_0.5x_and_0.7x"] == 1
    assert bands["rows_between_1.25x_and_2x"] == 0


@pytest.fixture(scope="module")
def level(synthetic_loads):
    frame = clean(synthetic_loads[0])
    return daily_level(frame, FreightRateModel(max_iter=100, learning_rate=0.1).fit(frame))


def test_daily_level_combines_residual_and_smoothed_level(level):
    assert {"residual", "smoothed_level", "raw_level"} <= set(level.columns)
    assert level["raw_level"].to_numpy() == pytest.approx((level["residual"] + level["smoothed_level"]).to_numpy())
    assert abs(level["residual"].mean()) < 0.01


def test_holiday_effects_and_quarter_steps(level):
    holidays = holiday_effects(level, {"Test Day": "2025-07-04", "Outside": "2026-07-04"})
    assert holidays["holiday"].tolist() == ["Test Day"]
    assert holidays.loc[0, "residual_pct"] == pytest.approx(100 * level.loc["2025-07-04", "residual"])

    steps = quarter_boundary_steps(level)
    assert steps["quarter_start"].tolist() == ["2025-04-01", "2025-07-01", "2025-10-01"]
    assert steps["step_pct"].to_numpy() == pytest.approx(
        (steps["first_days_after_pct"] - steps["last_days_before_pct"]).to_numpy()
    )
