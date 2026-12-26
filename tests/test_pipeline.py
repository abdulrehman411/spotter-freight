from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import run_pipeline
import score
from freight_rate.model import FreightRateModel

ROOT = Path(__file__).resolve().parents[1]
REAL_INPUTS = {
    "train_path": ROOT / "train-test.csv",
    "validation_path": ROOT / "validation.csv",
    "template_path": ROOT / "validation-predictions-template.csv",
    "december_path": ROOT / "december-chart-inputs.csv",
}


def test_fill_template_maps_predictions_by_load_id():
    template = pd.DataFrame({"load_id": ["TE-2", "TE-1"], "predicted_rate": [np.nan, np.nan]})
    filled = run_pipeline.fill_template(template, pd.Series(["TE-1", "TE-2"]), np.array([100.123, 200.456]))

    assert filled.to_dict("list") == {"load_id": ["TE-2", "TE-1"], "predicted_rate": [200.46, 100.12]}


def test_fill_template_rejects_ids_without_prediction():
    template = pd.DataFrame({"load_id": ["TE-1", "TE-3"], "predicted_rate": [np.nan, np.nan]})
    with pytest.raises(ValueError, match="no prediction"):
        run_pipeline.fill_template(template, pd.Series(["TE-1", "TE-2"]), np.array([1.0, 2.0]))


def test_fill_december_only_sets_predicted_rate():
    december = pd.read_csv(REAL_INPUTS["december_path"])
    filled = run_pipeline.fill_december(december, np.arange(1, 32) + 0.004)

    assert list(filled.columns) == run_pipeline.DECEMBER_COLUMNS
    pd.testing.assert_frame_equal(filled.drop(columns="predicted_rate"), december.drop(columns="predicted_rate"))
    assert filled["predicted_rate"].tolist() == [float(i) for i in range(1, 32)]


def test_main_defaults_fill_december_in_place(monkeypatch):
    captured = {}
    monkeypatch.setattr(run_pipeline, "run", lambda **kwargs: captured.update(kwargs))

    run_pipeline.main([])
    assert captured["december_output"] == captured["december_path"] == Path("december-chart-inputs.csv")
    assert captured["predictions_output"] == Path("validation_predictions.csv")
    assert captured["metrics_output"] == Path("reports/backtest_metrics.csv")

    run_pipeline.main(["--skip-backtest", "--december-output", "out.csv"])
    assert captured["december_output"] == Path("out.csv")
    assert captured["metrics_output"] is None


@pytest.mark.skipif(not all(p.is_file() for p in REAL_INPUTS.values()), reason="assessment data not present")
def test_pipeline_outputs_pass_official_scorer_checks(tmp_path):
    december_before = REAL_INPUTS["december_path"].read_bytes()
    predictions_path = tmp_path / "validation_predictions.csv"
    december_path = tmp_path / "december.csv"

    run_pipeline.run(
        **REAL_INPUTS,
        predictions_output=predictions_path,
        december_output=december_path,
        model_factory=lambda: FreightRateModel(max_iter=60, learning_rate=0.2),
    )

    predictions = pd.read_csv(predictions_path)
    score.validate_predictions(predictions)
    template = pd.read_csv(REAL_INPUTS["template_path"])
    assert predictions["load_id"].tolist() == template["load_id"].tolist()

    december = score.validate_december(pd.read_csv(december_path))
    assert december["predicted_rate"].between(300, 3000).all()
    assert december["predicted_rate"].nunique() > 1, "only the date changes, so predictions must vary by day"
    assert REAL_INPUTS["december_path"].read_bytes() == december_before, "source file must stay untouched"


def test_run_rejects_malformed_december_inputs(tmp_path, synthetic_loads):
    frame, _ = synthetic_loads
    train_path, validation_path = tmp_path / "train.csv", tmp_path / "validation.csv"
    template_path, december_path = tmp_path / "template.csv", tmp_path / "december.csv"
    frame.to_csv(train_path, index=False)
    frame.drop(columns="posted_rate").to_csv(validation_path, index=False)
    frame[["load_id"]].assign(predicted_rate=np.nan).to_csv(template_path, index=False)
    pd.DataFrame({"pickup": ["Alpha"], "date": ["2025-01-01"]}).to_csv(december_path, index=False)

    with pytest.raises(ValueError, match="December inputs must have exactly these columns"):
        run_pipeline.run(
            train_path, validation_path, template_path, december_path, tmp_path / "p.csv", tmp_path / "d.csv"
        )
