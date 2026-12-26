from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from freight_rate.data import load_loads
from freight_rate.evaluation import MODEL_COMPARISON, backtest


def summarize(metrics: pd.DataFrame, value: str = "clean_mape_pct") -> pd.DataFrame:
    table = metrics.pivot(index="model", columns="fold", values=value)
    table = table.loc[metrics["model"].unique(), metrics["fold"].unique()]
    return table.assign(mean=table.mean(axis=1))


def plot_summary(summary: pd.DataFrame, path: Path) -> None:
    ordered = summary["mean"].sort_values()
    colors = ["#064A56" if name == "freight_rate_model" else "#9DAFB3" for name in ordered.index]
    figure, axis = plt.subplots(figsize=(7.2, 3.2), dpi=180)
    bars = axis.barh(ordered.index, ordered.to_numpy(), color=colors)
    axis.bar_label(bars, fmt="%.2f%%", padding=3, fontsize=8)
    axis.invert_yaxis()
    axis.set_xlabel("mean MAPE on uncorrupted rows across the three forward folds (%)")
    axis.set_title("Model comparison (forward-chaining backtest)", loc="left", fontweight="bold", fontsize=10)
    axis.spines[["top", "right"]].set_visible(False)
    figure.tight_layout()
    figure.savefig(path)
    plt.close(figure)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Backtest the final model against alternatives and ablations.")
    parser.add_argument("--train", type=Path, default=Path("train-test.csv"))
    parser.add_argument("--output", type=Path, default=Path("reports/model_comparison.csv"))
    parser.add_argument("--figure", type=Path, default=Path("reports/figures/model_comparison.png"))
    args = parser.parse_args(argv)

    metrics = backtest(load_loads(args.train, "training data", with_target=True), MODEL_COMPARISON)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(args.output, index=False)
    summary = summarize(metrics)
    args.figure.parent.mkdir(parents=True, exist_ok=True)
    plot_summary(summary, args.figure)

    print("MAPE on uncorrupted rows (%), by forward fold:")
    print(summary.round(2).to_string())
    print(f"Wrote {args.output} and {args.figure}")


if __name__ == "__main__":
    main()
