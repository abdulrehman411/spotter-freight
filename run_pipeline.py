from __future__ import annotations

import argparse
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd

from freight_rate.data import build_lane_loads, city_coordinates, daily_market_context, load_loads, require_columns
from freight_rate.evaluation import backtest, default_candidates
from freight_rate.model import FreightRateModel

DECEMBER_COLUMNS = ["pickup", "delivery", "distance", "equipment", "weight", "date", "predicted_rate"]


def fill_template(template: pd.DataFrame, load_ids: pd.Series, predicted: np.ndarray) -> pd.DataFrame:
    require_columns(template, ["load_id", "predicted_rate"], "prediction template")
    by_load_id = pd.Series(np.round(predicted, 2), index=load_ids.to_numpy())
    result = template[["load_id"]].copy()
    result["predicted_rate"] = result["load_id"].map(by_load_id)
    if result["predicted_rate"].isna().any():
        raise ValueError("prediction template contains load_id values with no prediction")
    return result


def fill_december(december: pd.DataFrame, predicted: np.ndarray) -> pd.DataFrame:
    result = december.copy()
    result["predicted_rate"] = np.round(predicted, 2)
    return result


def run(
    train_path: Path,
    validation_path: Path,
    template_path: Path,
    december_path: Path,
    predictions_output: Path,
    december_output: Path,
    metrics_output: Path | None = None,
    model_factory: Callable[[], FreightRateModel] = FreightRateModel,
) -> FreightRateModel:
    train = load_loads(train_path, "training data", with_target=True)
    validation = load_loads(validation_path, "validation data")
    template = pd.read_csv(template_path)
    december = pd.read_csv(december_path)
    if list(december.columns) != DECEMBER_COLUMNS:
        raise ValueError(f"December inputs must have exactly these columns: {DECEMBER_COLUMNS}")

    if metrics_output is not None:
        metrics = backtest(train, default_candidates(model_factory))
        metrics_output.parent.mkdir(parents=True, exist_ok=True)
        metrics.to_csv(metrics_output, index=False)
        print("Time-based backtest (train on all earlier months, test on the next two):")
        print(metrics.round(3).to_string(index=False))

    model = model_factory().fit(train)
    print(f"Trained on {len(train):,} loads; excluded {model.n_outliers_:,} corrupted rates.")

    predictions = fill_template(template, validation["load_id"], model.predict(validation))
    predictions_output.parent.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(predictions_output, index=False)
    print(f"Wrote {len(predictions):,} predictions to {predictions_output}")

    december_loads = build_lane_loads(
        december, city_coordinates(train, validation), daily_market_context(validation)
    )
    december_output.parent.mkdir(parents=True, exist_ok=True)
    fill_december(december, model.predict(december_loads)).to_csv(december_output, index=False)
    print(f"Wrote {len(december):,} December predictions to {december_output}")
    return model


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Train the freight rate model and write all predictions.")
    parser.add_argument("--train", type=Path, default=Path("train-test.csv"))
    parser.add_argument("--validation", type=Path, default=Path("validation.csv"))
    parser.add_argument("--template", type=Path, default=Path("validation-predictions-template.csv"))
    parser.add_argument("--december", type=Path, default=Path("december-chart-inputs.csv"))
    parser.add_argument("--predictions-output", type=Path, default=Path("validation_predictions.csv"))
    parser.add_argument(
        "--december-output",
        type=Path,
        help="Where to write the completed December file (defaults to filling --december in place)",
    )
    parser.add_argument("--metrics-output", type=Path, default=Path("reports/backtest_metrics.csv"))
    parser.add_argument("--skip-backtest", action="store_true", help="Only fit the final model and predict")
    args = parser.parse_args(argv)

    run(
        train_path=args.train,
        validation_path=args.validation,
        template_path=args.template,
        december_path=args.december,
        predictions_output=args.predictions_output,
        december_output=args.december_output or args.december,
        metrics_output=None if args.skip_backtest else args.metrics_output,
    )


if __name__ == "__main__":
    main()
