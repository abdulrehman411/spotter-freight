from __future__ import annotations

import numpy as np
import pandas as pd

from freight_rate.data import EQUIPMENT_TYPES, TARGET
from freight_rate.model import OUTLIER_LOG_RATIO, FreightRateModel

US_HOLIDAYS_2025 = {
    "New Year's Day": "2025-01-01",
    "Martin Luther King Jr. Day": "2025-01-20",
    "Presidents' Day": "2025-02-17",
    "Memorial Day": "2025-05-26",
    "Juneteenth": "2025-06-19",
    "Independence Day": "2025-07-04",
    "Labor Day": "2025-09-01",
    "Columbus Day": "2025-10-13",
}
EARTH_RADIUS_MILES = 3958.8
WEIGHT_CAP = 47_500
DISTANCE_FLOOR = 70.0


def cities(frame: pd.DataFrame) -> set[str]:
    return set(frame["pickup"]) | set(frame["delivery"])


def dataset_overview(labeled: pd.DataFrame, validation: pd.DataFrame) -> pd.DataFrame:
    def describe(frame: pd.DataFrame) -> dict[str, object]:
        equipment = frame["equipment"].value_counts()
        return {
            "loads": len(frame),
            "first date": str(frame["date"].min())[:10],
            "last date": str(frame["date"].max())[:10],
            "cities": len(cities(frame)),
            **{f"{name} loads": int(equipment.get(name, 0)) for name in EQUIPMENT_TYPES},
            "distance range (mi)": f"{frame['distance'].min():g}-{frame['distance'].max():g}",
            "mean market_index": round(float(frame["market_index"].mean()), 3),
        }

    return pd.DataFrame({"labeled": describe(labeled), "validation": describe(validation)})


def data_quality_report(labeled: pd.DataFrame, validation: pd.DataFrame) -> pd.DataFrame:
    """Counts of each data-quality issue in the raw (uncleaned) files."""
    known_cities = cities(labeled)

    def count(frame: pd.DataFrame) -> dict[str, int]:
        return {
            "negative weight": int((frame["weight"] < 0).sum()),
            "missing weight": int(frame["weight"].isna().sum()),
            f"weight at the {WEIGHT_CAP:,} lb cap": int((frame["weight"].abs() == WEIGHT_CAP).sum()),
            "missing market_index": int(frame["market_index"].isna().sum()),
            f"distance at the {DISTANCE_FLOOR:g}-mile floor": int((frame["distance"] == DISTANCE_FLOOR).sum()),
            "cities not in labeled data": len(cities(frame) - known_cities),
        }

    return pd.DataFrame({"labeled": count(labeled), "validation": count(validation)})


def straight_line_miles(frame: pd.DataFrame) -> np.ndarray:
    lat1, lon1, lat2, lon2 = (
        np.radians(frame[column].to_numpy(dtype=float))
        for column in ("pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon")
    )
    h = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * EARTH_RADIUS_MILES * np.arcsin(np.sqrt(h))


def distance_floor_summary(labeled: pd.DataFrame) -> dict[str, float]:
    """Do short lanes follow the stated (floored) distance or the straight-line one?"""
    ratio = labeled["distance"].to_numpy() / straight_line_miles(labeled)
    at_floor = labeled[labeled["distance"] == DISTANCE_FLOOR]
    typical = labeled[(ratio > 1.1) & (ratio < 1.3) & labeled["distance"].between(60, 80)]
    return {
        "median_distance_to_straight_line": float(np.median(ratio)),
        "max_distance_to_straight_line": float(ratio.max()),
        "rows_at_floor": len(at_floor),
        "median_rate_at_floor": float(at_floor[TARGET].median()),
        "median_rate_normal_60_80_mile_lanes": float(typical[TARGET].median()),
    }


def market_index_structure(frame: pd.DataFrame) -> dict[str, object]:
    daily = frame.groupby("date")["market_index"]
    dates = pd.to_datetime(frame["date"])
    return {
        "within_day_std": float(daily.std().median()),
        "across_day_std": float(daily.mean().std()),
        "weekday_mean": frame["market_index"].groupby(dates.dt.day_name().str[:3]).mean(),
        "monthly_mean": frame["market_index"].groupby(dates.dt.strftime("%Y-%m")).mean(),
    }


def rate_per_mile_by_distance(frame: pd.DataFrame) -> pd.Series:
    bins = [0, 250, 500, 1000, 1500, 2000, 2500, 4000]
    rate_per_mile = frame[TARGET] / frame["distance"]
    return rate_per_mile.groupby(pd.cut(frame["distance"], bins), observed=True).median()


def corrupted_label_bands(log_ratio: np.ndarray) -> dict[str, float]:
    ratio = np.exp(log_ratio)
    core = ratio[np.abs(log_ratio) < OUTLIER_LOG_RATIO]
    low = ratio[log_ratio <= -OUTLIER_LOG_RATIO]
    high = ratio[log_ratio >= OUTLIER_LOG_RATIO]
    return {
        "low_band": len(low),
        "high_band": len(high),
        "low_band_range": (float(low.min()), float(low.max())) if len(low) else None,
        "high_band_range": (float(high.min()), float(high.max())) if len(high) else None,
        "rows_between_0.5x_and_0.7x": int(((ratio >= 0.5) & (ratio < 0.7)).sum()),
        "rows_between_1.25x_and_2x": int(((ratio > 1.25) & (ratio <= 2.0)).sum()),
        "core_p1": float(np.percentile(core, 1)),
        "core_p99": float(np.percentile(core, 99)),
    }


def daily_level(frame: pd.DataFrame, model: FreightRateModel) -> pd.DataFrame:
    """Per-day mean log residual of a fitted model, before and after its smoothed level.

    `raw_level` is the unsmoothed rate level the load features do not explain;
    `residual` is what is left after the model's 7-day smoothed level, where a
    one-day event such as a holiday would show up.
    """
    log_residual = np.log(frame[TARGET].to_numpy() / model.predict(frame))
    clean = np.abs(log_residual) < OUTLIER_LOG_RATIO
    dates = pd.to_datetime(frame["date"]).to_numpy()[clean]
    residual = pd.Series(log_residual[clean]).groupby(dates).mean()
    smoothed = pd.Series(model.level_.to_numpy(), index=pd.to_datetime(model.level_.index.to_numpy(), unit="D"))
    return pd.DataFrame({"residual": residual, "smoothed_level": smoothed.reindex(residual.index)}).assign(
        raw_level=lambda d: d["residual"] + d["smoothed_level"]
    )


def holiday_effects(level: pd.DataFrame, holidays: dict[str, str] = US_HOLIDAYS_2025) -> pd.DataFrame:
    spread = level["residual"].std()
    rows = []
    for name, day in holidays.items():
        timestamp = pd.Timestamp(day)
        if timestamp in level.index:
            value = level.loc[timestamp, "residual"]
            rows.append({"holiday": name, "date": day, "residual_pct": 100 * value, "z_score": value / spread})
    return pd.DataFrame(rows)


def quarter_boundary_steps(level: pd.DataFrame, window_days: int = 3) -> pd.DataFrame:
    """Change in the raw daily level across each quarter boundary inside the data."""
    rows = []
    for start in pd.date_range(level.index.min() + pd.Timedelta(days=1), level.index.max(), freq="QS"):
        before = level.loc[start - pd.Timedelta(days=window_days) : start - pd.Timedelta(days=1), "raw_level"]
        after = level.loc[start : start + pd.Timedelta(days=window_days - 1), "raw_level"]
        rows.append(
            {
                "quarter_start": str(start.date()),
                "last_days_before_pct": 100 * before.mean(),
                "first_days_after_pct": 100 * after.mean(),
                "step_pct": 100 * (after.mean() - before.mean()),
            }
        )
    return pd.DataFrame(rows)
