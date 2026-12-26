# Freight Rate Prediction Challenge

> **Result:** on a forward-in-time backtest, the model's error on uncorrupted labels is **1.7-2.6% MAPE**
> (mean 2.02%), against 8.3% for an equipment rate-per-mile baseline, and the lowest mean error of the
> eight candidates scored on the same rows. Details: [Solution](#solution) ·
> [report (PDF)](reports/freight_rate_model_report.pdf) · [December chart](scorer_results/candidate_december.png)

![Model comparison](reports/figures/model_comparison.png)

See `Freight_Rate_ML_Assessment.pdf` for the assessment instructions.

## What to do

1. Train and validate your model using `data/train_test.csv`.
2. Predict every load in `data/validation.csv`. Each load has a unique `load_id`.
3. Fill the matching `predicted_rate` values in `data/validation_predictions_template.csv` and save it as `validation_predictions.csv`.
4. Predict every row in `data/december_chart_inputs.csv` by filling its `predicted_rate` column.
5. Install the scorer requirements and run:

```bash
python -m pip install -r requirements.txt
python score.py --predictions validation_predictions.csv --december-predictions data/december_chart_inputs.csv
```

The scorer validates both files and creates `scorer_results/candidate_december.png`.

## Submit

- GitHub repository containing your code, dependencies, and run instructions
- `validation_predictions.csv`
- PDF or DOCX report containing your validation, data split approach and `candidate_december.png`
- 2-3 minute Loom link

## Solution

### Run

The data files live in the repository root (`train-test.csv`, `validation.csv`,
`validation-predictions-template.csv`, `december-chart-inputs.csv`); every path can be overridden
with the flags shown by `python run_pipeline.py --help`.

```bash
python -m venv .venv && source .venv/bin/activate
python -m pip install -r requirements.txt
python run_pipeline.py            # backtest, final fit, writes both prediction files (~3-4 min)
python score.py --predictions validation_predictions.csv --december-predictions december-chart-inputs.csv
python -m pytest                  # unit + end-to-end tests
python explore_data.py            # optional: reproduces the exploration findings and figures (~1 min)
python compare_models.py          # optional: backtests the model against alternatives and ablations (~11 min)
```

`run_pipeline.py` writes `validation_predictions.csv`, fills `predicted_rate` in
`december-chart-inputs.csv` in place, and saves the backtest metrics to `reports/backtest_metrics.csv`.
Use `--skip-backtest` to only fit the final model and predict.

`explore_data.py` writes [`reports/exploration_summary.md`](reports/exploration_summary.md) and the
figures in `reports/figures/`; `compare_models.py` writes
[`reports/model_comparison.csv`](reports/model_comparison.csv) and `reports/figures/model_comparison.png`.

The full write-up is in [`reports/freight_rate_model_report.pdf`](reports/freight_rate_model_report.pdf)
(editable copy: [`reports/freight_rate_model_report.docx`](reports/freight_rate_model_report.docx)).

### End-to-end pipeline

```mermaid
flowchart LR
    subgraph Inputs
        T["train-test.csv<br/>48,000 labeled loads<br/>Jan-Oct 2025"]
        V["validation.csv<br/>12,000 loads<br/>Nov-Dec 2025"]
        P["validation-predictions-template.csv"]
        D["december-chart-inputs.csv<br/>31 fixed-lane rows"]
    end

    T --> C1["Clean<br/>fix weight sign<br/>fill market_index by day"]
    V --> C2["Clean"]
    C1 --> B["Forward-chaining backtest<br/>3 folds"]
    B --> M1["reports/backtest_metrics.csv"]
    C1 --> F["Final fit on all labeled loads"]
    F --> PV["Predict validation loads"]
    C2 --> PV
    P --> PV
    PV --> O1["validation_predictions.csv"]

    C1 --> L["Build December loads<br/>city coordinates +<br/>same-day market signals"]
    C2 --> L
    D --> L
    L --> PD["Predict December rows"]
    F --> PD
    PD --> O2["december-chart-inputs.csv<br/>predicted_rate filled"]

    O1 --> S["score.py"]
    O2 --> S
    S --> O3["scorer_results/candidate_december.png"]
```

### Code structure

```mermaid
flowchart TD
    RP["run_pipeline.py<br/>predictions + backtest"] --> DA["freight_rate/data.py<br/>load, validate, clean, features"]
    RP --> MO["freight_rate/model.py<br/>FreightRateModel, label detector"]
    RP --> EV["freight_rate/evaluation.py<br/>metrics, baselines, backtest"]
    CM["compare_models.py<br/>alternatives + ablations"] --> EV
    ED["explore_data.py<br/>findings + figures"] --> EX["freight_rate/exploration.py<br/>data analysis"]
    EX --> MO
    EV --> MO
    MO --> DA
    EV --> DA
    EX --> DA
    TS["tests/<br/>45 pytest tests"] -.-> RP
    TS -.-> CM
    TS -.-> ED
    TS -.-> SC["score.py<br/>official validators"]
```

### Data quality

| Issue | Labeled / validation rows | Handling |
|---|---|---|
| Corrupted `posted_rate` (0.17-0.46x or 2.2-5.2x a fair rate, empty gaps around both bands) | 677 of 48,000 (~1.4%) | Detected with out-of-fold predictions of a robust (absolute-error) model and excluded from training |
| Negative `weight` | 292 / 145 | Sign errors: absolute value |
| Missing `weight` | 300 / 165 | Left to the model's native missing-value handling |
| Missing `market_index` | 374 / 249 | Filled with the same day's median (the index is a daily market level) |
| `weight` capped at 47,500 lb | 1,204 / 301 | Kept: rate per mile matches the 40-47k lb band |
| `distance` at the 70-mile floor | 48 / 21 | Kept: median rate $213 vs $212 for genuine 60-80 mile lanes, so rates follow the stated distance |
| Cities never seen in training | 8 cities | Stop coordinates are used as features instead of city names |

### Exploration findings

Every number below is reproduced by `python explore_data.py`
(full output: [`reports/exploration_summary.md`](reports/exploration_summary.md)).

**Corrupted labels are a separate population, not a tail.** Against a robust out-of-fold prediction,
337 rates sit at 0.17-0.46x and 340 at 2.2-5.2x, with zero loads between 0.5-0.7x or 1.25-2x, while
98% of clean loads are within 0.95-1.05x. Any symmetric threshold between 1.43x and 2x flags the same
677 rows; 1.6x sits inside both gaps.

![Corrupted labels](reports/figures/corrupted_labels.png)

**Rates are distance-driven with a strong fixed cost.** Rate per mile falls from $2.74 on lanes under
250 miles to $1.87 above 2,500 miles (correlation -0.70), which is why the model works on log rate with
raw distance as a feature rather than predicting rate per mile.

![Rate per mile by distance](reports/figures/rate_per_mile.png)

**`market_index` is a daily market level.** Its spread within a day (std 0.025) is small next to its
spread across days (0.167); it has a weekly cycle peaking on Thursday and a seasonal swing (monthly mean
0.93 in January, 1.30 in May, 0.89 in September). This justifies filling missing values with the
same-day median and taking December chart inputs from same-day validation loads.

![market_index structure](reports/figures/market_index.png)

**After the load features, rates still drift with time, with a surge into each quarter end.** The daily
level left unexplained by the load features rises 0.49% per 30 days, climbs through each quarter and
drops 2-3% when the next quarter starts (-3.3% on Apr 1, -2.7% on Jul 1, -2.1% on Oct 1). After
the smoothed level, the remaining daily noise is only 0.16%.

**US holidays show no effect.** On the eight holidays in the labeled period the daily residual is
between -0.25% (July 4) and +0.09% (Memorial Day), all within 1.6 standard deviations of an ordinary day.
Thanksgiving and Christmas are not in the labeled data, so the model has no evidence of a holiday effect
in December and does not invent one.

![Time level](reports/figures/time_level.png)

### Model

`log(rate) = gradient-boosted trees(load features) + level(date)`

The trees use distance, equipment, weight, market index, quote signal and stop coordinates. The daily
level captures what the load features do not explain: the long-run upward drift and the repeating
within-quarter shape. Keeping it outside the trees stops them from confusing time with `market_index`,
and lets the level be forecast explicitly for November-December:

`future level = recent 30-day level + trend x days ahead + (quarter shape at that date - quarter shape of the recent 30 days)`

The quarter shape is the detrended level averaged by day-of-quarter over the training quarters. The
level is smoothed within each quarter only, so the step at a quarter start is not blurred into the last
days of the previous quarter.

```mermaid
flowchart TD
    A["Cleaned labeled loads"] --> B["Robust detector<br/>absolute-error trees, 5-fold out-of-fold predictions"]
    B --> C{"posted rate within 1.6x<br/>of the out-of-fold prediction?"}
    C -- "no, about 1.4%" --> X["Excluded as corrupted label"]
    C -- yes --> D["Inlier loads"]
    D --> E["Fit trees on log rate minus level of the date"]
    E --> G["level = mean residual per day,<br/>7-day smoothed within each quarter"]
    G -- "repeat 3 times (backfitting)" --> E
    G --> H["Future dates: mean level of the last 30 days<br/>+ long-run linear trend<br/>+ average within-quarter shape"]
    E --> I["Prediction = exp(trees + level)"]
    H --> I
```

### Validation and data split

The validation set (Nov-Dec) is strictly later than the labeled data (Jan-Oct), so a random split would
leak future market information. The backtest uses an expanding window: train on all months before a
cutoff and test on the next two months, the same horizon as the final prediction set. Corrupted-label
filtering, the daily level and the trend are fitted only inside each training window.

```mermaid
gantt
    title Forward-chaining backtest: train on the past, test on the next two months
    dateFormat YYYY-MM-DD
    axisFormat %b
    section Fold 1
    Train            :done, f1t, 2025-01-01, 2025-05-01
    Test             :crit, f1v, 2025-05-01, 2025-07-01
    section Fold 2
    Train            :done, f2t, 2025-01-01, 2025-07-01
    Test             :crit, f2v, 2025-07-01, 2025-09-01
    section Fold 3
    Train            :done, f3t, 2025-01-01, 2025-09-01
    Test             :crit, f3v, 2025-09-01, 2025-11-01
    section Final
    Train on all labeled data :done, ft, 2025-01-01, 2025-11-01
    Predict validation.csv    :active, fv, 2025-11-01, 2026-01-01
```

About 1.4% of every test period also carries corrupted labels, which no model can or should predict
and which dominate MAE and MAPE on all rows. Metrics are therefore reported twice: on all rows, and on
the "clean" rows of each test period. Clean rows are flagged once per fold by the same robust,
out-of-fold detector used for training (run on the test period alone), independently of any candidate
model, so every model is scored on exactly the same rows. Against an equipment rate-per-mile baseline:

| Test period | Model MAPE (clean rows) | Baseline MAPE (clean rows) | Model MAE (clean rows) | Baseline MAE (clean rows) | Model MAPE (all rows) |
|---|---|---|---|---|---|
| Jan-Apr → May-Jun | 1.73% | 8.94% | $43 | $154 | 4.00% |
| Jan-Jun → Jul-Aug | 2.60% | 7.96% | $57 | $172 | 4.83% |
| Jan-Aug → Sep-Oct | 1.72% | 8.09% | $40 | $175 | 4.23% |

### Model comparison

`compare_models.py` runs alternatives and ablations through the same backtest and the same clean rows
(MAPE on clean rows, %):

| Candidate | May-Jun | Jul-Aug | Sep-Oct | Mean |
|---|---|---|---|---|
| Equipment rate-per-mile baseline | 8.94 | 7.96 | 8.09 | 8.33 |
| Ridge on log rate (linear, with date) | 2.07 | 3.86 | 2.32 | 2.75 |
| Trees with the date as a feature | 3.09 | 3.97 | 2.30 | 3.12 |
| Trees, no label cleaning, no time level | 4.71 | 3.95 | 4.33 | 4.33 |
| Trees, no time level | 2.01 | 3.00 | 3.48 | 2.83 |
| Trees + time level held flat | 2.20 | 2.58 | 2.35 | 2.38 |
| Trees + time level with trend | 1.98 | 2.57 | 1.98 | 2.18 |
| **Final: trees + time level with trend and quarter shape** | **1.73** | 2.60 | **1.72** | **2.02** |

Each step is justified by the backtest:

- **Label cleaning** removes the largest error source: 4.33% to 2.83%.
- **A separate time level** beats both giving the trees the date (they cannot extrapolate past the last
  training day) and leaving time out.
- **The trend and the quarter shape** each improve the forecast on average. On Jul-Aug the three
  time-level variants are within 0.03 points of each other, so the gain comes from the other two periods.

### December chart

The chart rows only carry lane, load and date, so the missing model inputs are filled from observed data:

```mermaid
flowchart LR
    R["december-chart-inputs.csv<br/>pickup, delivery, distance,<br/>equipment, weight, date"] --> J["Join"]
    CC["City coordinates<br/>from train + validation stops"] --> J
    MC["Daily median market_index and quote_signal<br/>from validation.csv loads on that date"] --> J
    J --> M["Final model"] --> O["predicted_rate for each day"]
```

![December 2025 predicted load rate](scorer_results/candidate_december.png)

The weekly wave comes from the daily `market_index` (peaking on Thursdays); the climb through the
month is the forecast level rising into the quarter end, as it did in March, June and September.

### Limitations

- The labeled data covers January-October only, so the December forecast extrapolates the trend and
  the quarter shape learned from three quarters. Day 91 of a quarter (Dec 31) has been seen only once
  (Sep 30), so the last day of the forecast rests on a single example.
- Thanksgiving and Christmas never appear in the labeled data. The eight holidays that do show no
  effect, but a December holiday effect cannot be ruled out.
- The clean-row metrics depend on the corrupted-label detector. The separation is very wide (empty gaps
  around both bands), and all-row metrics are reported alongside.

The weekly wave comes from the daily `market_index` (peaking on Thursdays); the climb through the
month is the forecast level rising into the quarter end, as it did in March, June and September.

### Limitations

- The labeled data covers January-October only, so the December forecast extrapolates the trend and
  the quarter shape learned from three quarters. Day 91 of a quarter (Dec 31) has been seen only once
  (Sep 30), so the last day of the forecast rests on a single example.
- Thanksgiving and Christmas never appear in the labeled data. The eight holidays that do show no
  effect, but a December holiday effect cannot be ruled out.
- The clean-row metrics depend on the corrupted-label detector. The separation is very wide (empty gaps
  around both bands), and all-row metrics are reported alongside.