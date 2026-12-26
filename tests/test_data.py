import numpy as np
import pandas as pd
import pytest

from freight_rate.data import (
    FEATURES,
    build_lane_loads,
    city_coordinates,
    clean,
    daily_market_context,
    day_index,
    feature_matrix,
    load_loads,
)


def raw_rows():
    return pd.DataFrame(
        {
            "load_id": ["A", "B", "C", "D"],
            "pickup": ["Alpha", "Bravo", "Alpha", "Bravo"],
            "delivery": ["Bravo", "Alpha", "Bravo", "Alpha"],
            "pickup_lat": [35.0, 40.0, 35.0, 40.0],
            "pickup_lon": [-90.0, -80.0, -90.0, -80.0],
            "delivery_lat": [40.0, 35.0, 40.0, 35.0],
            "delivery_lon": [-80.0, -90.0, -80.0, -90.0],
            "distance": [700.0, 700.0, 700.0, 700.0],
            "equipment": ["Dry Van", "Reefer", "Flatbed", "Dry Van"],
            "weight": [-30_000.0, 20_000.0, np.nan, 47_500.0],
            "date": ["2025-01-01", "2025-01-01", "2025-01-01", "2025-01-02"],
            "market_index": [1.0, 1.2, np.nan, np.nan],
            "quote_signal": [2.0, 2.2, 2.4, 1.8],
            "posted_rate": [1500.0, 1700.0, 1600.0, 1550.0],
        }
    )


def test_clean_repairs_weight_sign_and_fills_market_index_from_same_day():
    raw = raw_rows()
    cleaned = clean(raw)

    assert cleaned["weight"].tolist()[:2] == [30_000.0, 20_000.0]
    assert np.isnan(cleaned.loc[2, "weight"])
    assert cleaned.loc[3, "weight"] == 47_500.0
    assert cleaned.loc[2, "market_index"] == pytest.approx(1.1)
    assert np.isnan(cleaned.loc[3, "market_index"])
    assert pd.api.types.is_datetime64_any_dtype(cleaned["date"])
    assert raw.loc[0, "weight"] == -30_000.0, "input frame must not be mutated"


def test_feature_matrix_uses_fixed_equipment_categories():
    features = feature_matrix(clean(raw_rows()).assign(equipment=["Reefer", "Dry Van", "Box Truck", "Flatbed"]))

    assert list(features.columns) == FEATURES
    assert list(features["equipment"].cat.categories) == ["Dry Van", "Flatbed", "Reefer"]
    assert features["equipment"].cat.codes.tolist() == [2, 0, -1, 1]


def test_day_index_counts_calendar_days():
    days = day_index(pd.Series(["2025-01-01", "2025-01-02", "2025-03-01"]))
    assert (days - days[0]).tolist() == [0, 1, 59]


def test_city_coordinates_and_daily_market_context():
    cleaned = clean(raw_rows())

    coordinates = city_coordinates(cleaned, cleaned)
    assert coordinates.loc["Alpha"].tolist() == [35.0, -90.0]
    assert coordinates.loc["Bravo"].tolist() == [40.0, -80.0]

    context = daily_market_context(cleaned)
    assert context.loc[pd.Timestamp("2025-01-01"), "market_index"] == pytest.approx(1.1)
    assert context.loc[pd.Timestamp("2025-01-02"), "quote_signal"] == pytest.approx(1.8)


def lanes(**overrides):
    row = {"pickup": "Alpha", "delivery": "Bravo", "distance": 700, "equipment": "Dry Van", "weight": 32_000}
    row.update(overrides)
    return pd.DataFrame([{**row, "date": "2025-01-01"}, {**row, "date": "2025-01-02"}]).assign(
        predicted_rate=np.nan
    )


def test_build_lane_loads_adds_coordinates_and_same_day_market_signals():
    cleaned = clean(raw_rows())
    loads = build_lane_loads(lanes(), city_coordinates(cleaned), daily_market_context(cleaned))

    assert loads[["pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon"]].iloc[0].tolist() == [
        35.0,
        -90.0,
        40.0,
        -80.0,
    ]
    assert loads["market_index"].iloc[0] == pytest.approx(1.1)
    assert loads["quote_signal"].tolist() == pytest.approx([2.2, 1.8])
    assert set(FEATURES) <= set(loads.columns)


def test_build_lane_loads_rejects_unknown_city_and_date():
    cleaned = clean(raw_rows())
    coordinates, context = city_coordinates(cleaned), daily_market_context(cleaned)

    with pytest.raises(ValueError, match="delivery cities"):
        build_lane_loads(lanes(delivery="Nowhere"), coordinates, context)
    with pytest.raises(ValueError, match="2025-01-02"):
        build_lane_loads(lanes(), coordinates, context.iloc[:1])


def test_load_loads_validates_inputs(tmp_path):
    path = tmp_path / "loads.csv"

    raw_rows().to_csv(path, index=False)
    assert len(load_loads(path, "loads", with_target=True)) == 4

    raw_rows().drop(columns="quote_signal").to_csv(path, index=False)
    with pytest.raises(ValueError, match="quote_signal"):
        load_loads(path, "loads")

    raw_rows().assign(load_id=["A", "A", "B", "C"]).to_csv(path, index=False)
    with pytest.raises(ValueError, match="duplicate load_id"):
        load_loads(path, "loads")

    raw_rows().assign(posted_rate=[1.0, 0.0, 2.0, np.nan]).to_csv(path, index=False)
    with pytest.raises(ValueError, match="non-positive posted_rate"):
        load_loads(path, "loads", with_target=True)
