from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

TARGET = "posted_rate"
EQUIPMENT_TYPES = ["Dry Van", "Flatbed", "Reefer"]
FEATURES = [
    "distance",
    "equipment",
    "weight",
    "market_index",
    "quote_signal",
    "pickup_lat",
    "pickup_lon",
    "delivery_lat",
    "delivery_lon",
]
RAW_COLUMNS = [
    "pickup",
    "delivery",
    "pickup_lat",
    "pickup_lon",
    "delivery_lat",
    "delivery_lon",
    "distance",
    "equipment",
    "weight",
    "date",
    "market_index",
    "quote_signal",
]
MARKET_CONTEXT = ["market_index", "quote_signal"]


def require_columns(frame: pd.DataFrame, columns: list[str], label: str) -> None:
    missing = [column for column in columns if column not in frame.columns]
    if missing:
        raise ValueError(f"{label} is missing required columns: {missing}")


def load_loads(path: str | Path, label: str, with_target: bool = False) -> pd.DataFrame:
    frame = pd.read_csv(path)
    require_columns(frame, ["load_id", *RAW_COLUMNS, *([TARGET] if with_target else [])], label)
    if frame["load_id"].isna().any() or frame["load_id"].duplicated().any():
        raise ValueError(f"{label} contains missing or duplicate load_id values")
    if with_target and not (pd.to_numeric(frame[TARGET], errors="coerce") > 0).all():
        raise ValueError(f"{label} contains missing or non-positive {TARGET} values")
    return clean(frame)


def clean(frame: pd.DataFrame) -> pd.DataFrame:
    """Repair the data-quality issues found during exploration.

    Negative weights are sign-flipped entries of otherwise plausible weights, and
    market_index is a daily market level (within-day spread is ~15% of the
    across-day spread), so gaps are filled with the same day's median.
    Remaining missing values are left for the model's native NaN handling.
    """
    result = frame.copy()
    result["date"] = pd.to_datetime(result["date"])
    result["weight"] = result["weight"].abs()
    daily_median = result.groupby("date")["market_index"].transform("median")
    result["market_index"] = result["market_index"].fillna(daily_median)
    return result


def feature_matrix(frame: pd.DataFrame) -> pd.DataFrame:
    features = frame[FEATURES].copy()
    features["equipment"] = pd.Categorical(features["equipment"], categories=EQUIPMENT_TYPES)
    return features


def day_index(dates: pd.Series) -> np.ndarray:
    return pd.to_datetime(dates).to_numpy().astype("datetime64[D]").astype(np.int64)


def features_with_day(frame: pd.DataFrame) -> pd.DataFrame:
    return feature_matrix(frame).assign(day=day_index(frame["date"]))


def city_coordinates(*frames: pd.DataFrame) -> pd.DataFrame:
    stops = []
    for frame in frames:
        for stop in ("pickup", "delivery"):
            stops.append(
                frame[[stop, f"{stop}_lat", f"{stop}_lon"]].set_axis(["city", "lat", "lon"], axis=1)
            )
    return pd.concat(stops).groupby("city")[["lat", "lon"]].median()


def daily_market_context(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.groupby("date")[MARKET_CONTEXT].median()


def build_lane_loads(
    lanes: pd.DataFrame, coordinates: pd.DataFrame, market_context: pd.DataFrame
) -> pd.DataFrame:
    """Turn rows that only carry lane, load and date details into model-ready loads.

    Coordinates come from the cities seen in the load data and the market
    signals from the same day's observed loads, so the prediction for a date
    reflects that day's market conditions.
    """
    require_columns(lanes, ["pickup", "delivery", "distance", "equipment", "weight", "date"], "lane rows")
    result = lanes.copy()
    result["date"] = pd.to_datetime(result["date"])
    for stop in ("pickup", "delivery"):
        unknown = sorted(set(result[stop]) - set(coordinates.index))
        if unknown:
            raise ValueError(f"no coordinates available for {stop} cities: {unknown}")
        result[f"{stop}_lat"] = result[stop].map(coordinates["lat"])
        result[f"{stop}_lon"] = result[stop].map(coordinates["lon"])

    missing_dates = sorted(set(result["date"]) - set(market_context.index))
    if missing_dates:
        raise ValueError(f"no market context available for dates: {[str(d.date()) for d in missing_dates]}")
    for column in MARKET_CONTEXT:
        result[column] = result["date"].map(market_context[column])
    return clean(result)
