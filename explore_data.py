from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from freight_rate.data import TARGET, day_index, load_loads
from freight_rate.exploration import (
    US_HOLIDAYS_2025,
    corrupted_label_bands,
    daily_level,
    data_quality_report,
    dataset_overview,
    distance_floor_summary,
    holiday_effects,
    market_index_structure,
    quarter_boundary_steps,
    rate_per_mile_by_distance,
)
from freight_rate.model import OUTLIER_LOG_RATIO, FreightRateModel, label_log_ratio

TEAL, ORANGE, GREY = "#064A56", "#D9822B", "#9DAFB3"
WEEKDAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]


def style(axis: plt.Axes, title: str) -> None:
    axis.set_title(title, loc="left", fontweight="bold", fontsize=10)
    axis.spines[["top", "right"]].set_visible(False)


def plot_rate_per_mile(labeled: pd.DataFrame, clean: np.ndarray, by_distance: pd.Series, path: Path) -> None:
    rows = labeled[clean]
    figure, axis = plt.subplots(figsize=(7.2, 3.0), dpi=180)
    axis.hexbin(rows["distance"], rows[TARGET] / rows["distance"], gridsize=70, bins="log", cmap="GnBu", mincnt=1)
    centers = [interval.mid for interval in by_distance.index]
    axis.plot(centers, by_distance.to_numpy(), color=ORANGE, marker="o", lw=2, label="median by distance band")
    axis.set_ylim(1.4, 4.0)
    axis.set_xlabel("distance (miles)")
    axis.set_ylabel("rate per mile ($)")
    axis.legend(frameon=False)
    style(axis, "Rate per mile falls with distance (uncorrupted labeled loads)")
    figure.tight_layout()
    figure.savefig(path)
    plt.close(figure)


def plot_market_index(labeled: pd.DataFrame, validation: pd.DataFrame, weekday: pd.Series, path: Path) -> None:
    daily = pd.concat([labeled, validation]).groupby("date")["market_index"].median()
    figure, (left, right) = plt.subplots(1, 2, figsize=(7.2, 2.8), dpi=180, gridspec_kw={"width_ratios": [3, 1]})
    left.plot(daily.index, daily.to_numpy(), color=TEAL, lw=0.9)
    left.axvspan(validation["date"].min(), validation["date"].max(), color=ORANGE, alpha=0.15, label="validation period")
    left.set_ylabel("daily median market_index")
    left.legend(frameon=False, loc="upper right", fontsize=8)
    left.tick_params(axis="x", labelrotation=30)
    style(left, "market_index is a daily market level")
    right.bar(WEEKDAYS, weekday.reindex(WEEKDAYS).to_numpy(), color=TEAL)
    right.set_ylim(weekday.min() * 0.95, weekday.max() * 1.02)
    right.tick_params(axis="x", labelsize=7, labelrotation=45)
    style(right, "Weekly cycle")
    figure.tight_layout()
    figure.savefig(path)
    plt.close(figure)


def plot_corrupted_labels(log_ratio: np.ndarray, path: Path) -> None:
    figure, axis = plt.subplots(figsize=(7.2, 2.8), dpi=180)
    axis.hist(log_ratio / np.log(10), bins=160, color=TEAL)
    axis.set_yscale("log")
    ticks = [0.15, 0.25, 0.5, 1 / 1.6, 1, 1.6, 2, 4, 6]
    axis.set_xticks(np.log10(ticks), [f"{tick:.2g}x" for tick in ticks])
    for bound in (-OUTLIER_LOG_RATIO, OUTLIER_LOG_RATIO):
        axis.axvline(bound / np.log(10), color=ORANGE, ls="--", lw=1)
    axis.set_xlabel("posted rate / robust out-of-fold prediction (log scale)")
    axis.set_ylabel("loads")
    style(axis, "Corrupted rates form two separate bands outside the 1.6x lines")
    figure.tight_layout()
    figure.savefig(path)
    plt.close(figure)


def plot_time_level(level: pd.DataFrame, model: FreightRateModel, path: Path) -> None:
    future = pd.date_range(level.index.max() + pd.Timedelta(days=1), "2025-12-31")
    forecast = model.time_level(day_index(pd.Series(future)))
    figure, axis = plt.subplots(figsize=(7.2, 3.0), dpi=180)
    axis.scatter(level.index, 100 * level["raw_level"], s=5, color=GREY, label="daily level (unsmoothed)")
    axis.plot(level.index, 100 * level["smoothed_level"], color=TEAL, lw=1.6, label="fitted level (7-day)")
    axis.plot(future, 100 * forecast, color=ORANGE, lw=1.8, ls="--", label="Nov-Dec forecast")
    for i, start in enumerate(pd.date_range("2025-04-01", "2025-10-01", freq="QS")):
        axis.axvline(start, color=GREY, lw=0.8, ls=":", label="quarter start" if i == 0 else None)
    for i, day in enumerate(US_HOLIDAYS_2025.values()):
        axis.axvline(pd.Timestamp(day), color=ORANGE, lw=0.6, alpha=0.5, label="US holiday" if i == 0 else None)
    axis.axhline(0, color=GREY, lw=0.6)
    axis.set_ylabel("rate level vs load features (%)")
    axis.legend(frameon=False, fontsize=7, loc="upper left")
    style(axis, "Upward drift with a surge into each quarter end")
    figure.tight_layout()
    figure.savefig(path)
    plt.close(figure)


def block(title: str, body: object) -> str:
    return f"## {title}\n\n```text\n{body}\n```\n"


def key_values(values: dict[str, object]) -> str:
    def fmt(value: object) -> str:
        if isinstance(value, float):
            return f"{value:,.3f}"
        if isinstance(value, tuple):
            return " to ".join(fmt(item) for item in value)
        return str(value)

    return "\n".join(f"{key}: {fmt(value)}" for key, value in values.items())


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Reproduce the data exploration findings and figures.")
    parser.add_argument("--train", type=Path, default=Path("train-test.csv"))
    parser.add_argument("--validation", type=Path, default=Path("validation.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("reports"))
    args = parser.parse_args(argv)

    raw_labeled, raw_validation = pd.read_csv(args.train), pd.read_csv(args.validation)
    labeled = load_loads(args.train, "training data", with_target=True)
    validation = load_loads(args.validation, "validation data")

    log_ratio = label_log_ratio(labeled)
    clean = np.abs(log_ratio) < OUTLIER_LOG_RATIO
    bands = corrupted_label_bands(log_ratio)
    market = market_index_structure(raw_labeled)
    by_distance = rate_per_mile_by_distance(labeled[clean])
    model = FreightRateModel().fit(labeled)
    level = daily_level(labeled, model)
    holidays = holiday_effects(level)
    quarters = quarter_boundary_steps(level)
    largest_days = (100 * level["residual"]).sort_values(key=np.abs, ascending=False).head(5).round(2)

    sections = [
        block("Dataset overview", dataset_overview(raw_labeled, raw_validation).to_string()),
        block("Data-quality issues (raw files)", data_quality_report(raw_labeled, raw_validation).to_string()),
        block("Corrupted posted_rate labels", key_values(bands)),
        block("Distance floor", key_values(distance_floor_summary(raw_labeled))),
        block(
            "market_index structure",
            f"within-day std (median): {market['within_day_std']:.4f}\n"
            f"across-day std: {market['across_day_std']:.4f}\n\n"
            f"weekday mean:\n{market['weekday_mean'].reindex(WEEKDAYS).round(3).to_string()}\n\n"
            f"monthly mean:\n{market['monthly_mean'].round(3).to_string()}",
        ),
        block(
            "Rate per mile by distance (uncorrupted labels)",
            f"{by_distance.round(3).to_string()}\n\ncorrelation(rate per mile, distance): "
            f"{np.corrcoef(labeled[clean][TARGET] / labeled[clean]['distance'], labeled[clean]['distance'])[0, 1]:.3f}",
        ),
        block(
            "Time level",
            f"trend: {100 * 30 * model.trend_per_day_:.3f}% per 30 days\n"
            f"std of daily residual after the smoothed level: {100 * level['residual'].std():.3f}%\n\n"
            f"largest daily residuals (%):\n{largest_days.to_string()}",
        ),
        block("US holidays (daily residual after the smoothed level)", holidays.round(3).to_string(index=False)),
        block("Quarter boundaries (raw daily level, 3 days either side)", quarters.round(2).to_string(index=False)),
    ]

    figures = args.output_dir / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    plot_rate_per_mile(labeled, clean, by_distance, figures / "rate_per_mile.png")
    plot_market_index(labeled, validation, market["weekday_mean"], figures / "market_index.png")
    plot_corrupted_labels(log_ratio, figures / "corrupted_labels.png")
    plot_time_level(level, model, figures / "time_level.png")

    summary = "# Exploration summary\n\nGenerated by `python explore_data.py`.\n\n" + "\n".join(sections)
    (args.output_dir / "exploration_summary.md").write_text(summary)
    print(summary)
    print(f"Saved figures to {figures} and the summary to {args.output_dir / 'exploration_summary.md'}")


if __name__ == "__main__":
    main()
