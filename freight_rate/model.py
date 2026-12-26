from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import KFold, cross_val_predict

from freight_rate.data import TARGET, day_index, feature_matrix, features_with_day

# Corrupted posted rates sit at 0.15-0.5x or 2-6x of a fair rate with no rows
# between 0.5x-0.7x or 1.25x-2x, so a 1.6x band separates them cleanly.
OUTLIER_LOG_RATIO = math.log(1.6)


def boosted_trees(loss: str, max_iter: int, learning_rate: float, random_state: int) -> HistGradientBoostingRegressor:
    return HistGradientBoostingRegressor(
        loss=loss,
        max_iter=max_iter,
        learning_rate=learning_rate,
        categorical_features="from_dtype",
        early_stopping=False,
        random_state=random_state,
    )


def label_log_ratio(
    frame: pd.DataFrame, max_iter: int = 500, learning_rate: float = 0.05, random_state: int = 0
) -> np.ndarray:
    """log(posted rate / out-of-fold prediction of a robust absolute-error model).

    The detector sees every load feature plus the date, so a large ratio means the
    label disagrees with comparable loads in the same market, not that the market moved.
    """
    features = features_with_day(frame)
    target = np.log(frame[TARGET].to_numpy(dtype=float))
    folds = KFold(n_splits=5, shuffle=True, random_state=random_state)
    detector = boosted_trees("absolute_error", max_iter, learning_rate, random_state)
    return target - cross_val_predict(detector, features, target, cv=folds)


def label_inlier_mask(frame: pd.DataFrame, **detector_params) -> np.ndarray:
    return np.abs(label_log_ratio(frame, **detector_params)) < OUTLIER_LOG_RATIO


def days_into_quarter(days: np.ndarray) -> np.ndarray:
    dates = pd.to_datetime(np.asarray(days), unit="D")
    return (dates - dates.to_period("Q").start_time).days.to_numpy(dtype=float)


@dataclass
class FreightRateModel:
    """Gradient-boosted trees on log rate plus an additive daily market level.

    log(rate) = trees(load features) + level(date)

    The level captures the drift in rates that the load features do not explain:
    a long-run upward trend plus a repeating within-quarter shape (a surge into
    each quarter end and a drop when the next quarter starts). Keeping it out of
    the trees prevents them from confusing time with market_index, and lets it be
    forecast explicitly for future dates as

        recent level + trend + (quarter shape at that date - quarter shape of the recent window)

    The use_* switches exist for ablations.
    """

    max_iter: int = 1000
    learning_rate: float = 0.05
    backfit_iterations: int = 3
    smoothing_days: int = 7
    level_window_days: int = 30
    random_state: int = 0
    filter_corrupted_labels: bool = True
    use_time_level: bool = True
    use_trend: bool = True
    use_quarter_shape: bool = True

    def fit(self, frame: pd.DataFrame) -> FreightRateModel:
        if self.filter_corrupted_labels:
            inliers = label_inlier_mask(
                frame,
                max_iter=max(self.max_iter // 2, 1),
                learning_rate=self.learning_rate,
                random_state=self.random_state,
            )
        else:
            inliers = np.ones(len(frame), dtype=bool)
        self.n_outliers_ = int((~inliers).sum())
        features = feature_matrix(frame)[inliers]
        target = np.log(frame[TARGET].to_numpy(dtype=float))[inliers]
        days = day_index(frame["date"])[inliers]

        calendar = np.arange(days.min(), days.max() + 1)
        quarters = pd.to_datetime(calendar, unit="D").to_period("Q").to_numpy()
        level = pd.Series(0.0, index=calendar)
        for _ in range(self.backfit_iterations if self.use_time_level else 1):
            self.regressor_ = boosted_trees("squared_error", self.max_iter, self.learning_rate, self.random_state).fit(
                features, target - level.loc[days].to_numpy()
            )
            if self.use_time_level:
                residual = pd.Series(target - self.regressor_.predict(features)).groupby(days).mean()
                daily = residual.reindex(calendar).interpolate(limit_direction="both")
                # Rates step at quarter starts; smoothing across a boundary would blur
                # the step into the last days of the previous quarter.
                level = daily.groupby(quarters).transform(
                    lambda part: part.rolling(self.smoothing_days, center=True, min_periods=1).mean()
                )

        recent = level.iloc[-self.level_window_days :]
        slope, intercept = np.polyfit(calendar, level.to_numpy(), 1)
        positions = days_into_quarter(calendar).astype(int)
        shape = pd.Series(0.0, index=range(92))
        if self.use_quarter_shape:
            detrended = pd.Series(level.to_numpy() - (intercept + slope * calendar)).groupby(positions).mean()
            shape = detrended.reindex(shape.index).interpolate(limit_direction="both")

        self.level_ = level
        self.recent_level_ = float(recent.mean())
        self.level_anchor_day_ = float(recent.index.to_numpy().mean())
        self.trend_per_day_ = float(slope) if self.use_trend else 0.0
        self.quarter_shape_ = shape
        self.recent_quarter_shape_ = float(shape.loc[positions[-self.level_window_days :]].mean())
        return self

    def time_level(self, days: np.ndarray) -> np.ndarray:
        first, last = self.level_.index[0], self.level_.index[-1]
        fitted = self.level_.reindex(np.clip(days, first, last)).to_numpy()
        quarter_shape = self.quarter_shape_.loc[days_into_quarter(days).astype(int)].to_numpy()
        forecast = (
            self.recent_level_
            + self.trend_per_day_ * (days - self.level_anchor_day_)
            + quarter_shape
            - self.recent_quarter_shape_
        )
        return np.where(days > last, forecast, fitted)

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        log_rate = self.regressor_.predict(feature_matrix(frame)) + self.time_level(day_index(frame["date"]))
        return np.exp(log_rate)
