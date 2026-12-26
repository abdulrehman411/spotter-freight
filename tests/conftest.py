from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from freight_rate.data import EQUIPMENT_TYPES

CITIES = {
    "Alpha": (35.0, -90.0),
    "Bravo": (40.0, -80.0),
    "Charlie": (30.0, -100.0),
    "Delta": (44.0, -120.0),
    "Echo": (33.0, -84.0),
}
RATE_PER_MILE = {"Dry Van": 2.0, "Flatbed": 2.3, "Reefer": 2.5}
TREND_PER_DAY = 0.0001


def make_loads(n: int = 4000, start: str = "2025-01-01", end: str = "2025-10-31", seed: int = 0):
    """Loads with a known rate structure plus injected corrupted rates.

    Returns the frame and a boolean mask of the rows whose rate was corrupted.
    """
    rng = np.random.default_rng(seed)
    dates = pd.date_range(start, end, freq="D")
    names = list(CITIES)
    pickup = rng.choice(names, n)
    delivery = np.array([rng.choice([c for c in names if c != p]) for p in pickup])
    pickup_lat, pickup_lon = np.array([CITIES[c] for c in pickup]).T
    delivery_lat, delivery_lon = np.array([CITIES[c] for c in delivery]).T
    distance = np.round(np.hypot(pickup_lat - delivery_lat, pickup_lon - delivery_lon) * 60, 1)
    equipment = rng.choice(EQUIPMENT_TYPES, n)
    weight = np.round(rng.uniform(10_000, 45_000, n))
    date = rng.choice(dates, n)
    day = (pd.DatetimeIndex(date) - dates[0]).days.to_numpy()
    daily_market = 1 + 0.2 * np.sin(np.arange(len(dates)) / 15)
    market_index = daily_market[day] + rng.normal(0, 0.01, n)
    quote_signal = rng.normal(2.0, 0.2, n)

    rate = (
        distance
        * pd.Series(equipment).map(RATE_PER_MILE).to_numpy()
        * market_index**0.5
        * (1 + weight / 200_000)
        * np.exp(TREND_PER_DAY * day + rng.normal(0, 0.02, n))
    )
    corrupted = np.zeros(n, dtype=bool)
    corrupted_rows = rng.choice(n, size=n // 50, replace=False)
    corrupted[corrupted_rows] = True
    half = len(corrupted_rows) // 2
    rate[corrupted_rows[:half]] *= 0.25
    rate[corrupted_rows[half:]] *= 4.0

    frame = pd.DataFrame(
        {
            "load_id": [f"TR-{i:06d}" for i in range(1, n + 1)],
            "pickup": pickup,
            "delivery": delivery,
            "pickup_lat": pickup_lat,
            "pickup_lon": pickup_lon,
            "delivery_lat": delivery_lat,
            "delivery_lon": delivery_lon,
            "distance": distance,
            "equipment": equipment,
            "weight": weight,
            "date": pd.DatetimeIndex(date).strftime("%Y-%m-%d"),
            "market_index": np.round(market_index, 5),
            "quote_signal": np.round(quote_signal, 5),
            "posted_rate": np.round(rate, 2),
        }
    )
    return frame, corrupted


@pytest.fixture(scope="session")
def synthetic_loads():
    return make_loads()
