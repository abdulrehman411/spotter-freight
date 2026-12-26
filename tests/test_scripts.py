from functools import partial

import pandas as pd

import compare_models
import explore_data
from freight_rate.model import FreightRateModel, label_log_ratio


def fake_metrics():
    rows = []
    for fold in ["A", "B"]:
        for model, mape in [("equipment_rpm_baseline", 8.0), ("freight_rate_model", 2.0)]:
            rows.append({"fold": fold, "model": model, "clean_mape_pct": mape + (fold == "B")})
    return pd.DataFrame(rows)


def test_summarize_keeps_candidate_and_fold_order():
    summary = compare_models.summarize(fake_metrics())

    assert summary.index.tolist() == ["equipment_rpm_baseline", "freight_rate_model"]
    assert summary.columns.tolist() == ["A", "B", "mean"]
    assert summary.loc["freight_rate_model", "mean"] == 2.5


def test_compare_models_main_writes_metrics_and_figure(tmp_path, monkeypatch, synthetic_loads):
    train_path = tmp_path / "train.csv"
    synthetic_loads[0].to_csv(train_path, index=False)
    monkeypatch.setattr(compare_models, "backtest", lambda frame, candidates: fake_metrics())

    compare_models.main(
        ["--train", str(train_path), "--output", str(tmp_path / "m.csv"), "--figure", str(tmp_path / "f.png")]
    )
    assert pd.read_csv(tmp_path / "m.csv").shape == (4, 3)
    assert (tmp_path / "f.png").stat().st_size > 0


def test_explore_data_main_writes_summary_and_figures(tmp_path, monkeypatch, synthetic_loads):
    monkeypatch.setattr(explore_data, "FreightRateModel", partial(FreightRateModel, max_iter=60, learning_rate=0.2))
    monkeypatch.setattr(explore_data, "label_log_ratio", partial(label_log_ratio, max_iter=60, learning_rate=0.2))
    frame = synthetic_loads[0]
    train_path, validation_path = tmp_path / "train.csv", tmp_path / "validation.csv"
    frame[frame["date"] < "2025-09-01"].to_csv(train_path, index=False)
    frame[frame["date"] >= "2025-09-01"].drop(columns="posted_rate").to_csv(validation_path, index=False)

    explore_data.main(["--train", str(train_path), "--validation", str(validation_path), "--output-dir", str(tmp_path)])

    summary = (tmp_path / "exploration_summary.md").read_text()
    for heading in ["Data-quality issues", "Corrupted posted_rate labels", "US holidays", "Quarter boundaries"]:
        assert heading in summary
    for name in ["rate_per_mile", "market_index", "corrupted_labels", "time_level"]:
        assert (tmp_path / "figures" / f"{name}.png").stat().st_size > 0
