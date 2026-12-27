# Retail Demand Forecasting

Predict seven days of **recorded retail sales volume** to support short-term operational planning. This case study compares a weekly seasonal baseline with regularized regression and gradient boosting using chronological, rolling-origin evaluation on real transactions.

**Python · pandas · scikit-learn · time-series backtesting · unit tests**

## Results

The validation-selected gradient-boosting model achieved **21.99% WAPE**, compared with **24.20%** for the seasonal-naïve benchmark: a **9.1% relative reduction in weighted absolute error** on the 42-day holdout.

![Actual sales and seven-day predictions, with model comparison](reports/holdout.png)

| Model | Validation WAPE | Holdout WAPE | Holdout MAE (units/day) | Holdout RMSE (units/day) |
|---|---:|---:|---:|---:|
| Gradient boosting (selected) | 31.77% | 21.99% | 5,448 | 7,466 |
| Ridge regression | 33.18% | 24.10% | 5,970 | 7,461 |
| Seasonal naïve | 35.56% | 24.20% | 5,996 | 7,858 |

WAPE = sum of absolute errors / sum of absolute actuals. It is not an accuracy score; large-volume days contribute more. Ridge marginally wins on RMSE, while gradient boosting was selected using WAPE on validation only. Results depend strongly on this dataset and period.

## 1. Business question

How many units are likely to be sold each day over the next seven days, given only data available at the forecast origin? The target is positive recorded units across all markets, not individual SKU demand, revenue, lost sales, or an inventory reorder recommendation.

## 2. Data

Source: Chen, D. (2015). *Online Retail* [Dataset]. UCI Machine Learning Repository. [DOI: 10.24432/C5BW33](https://doi.org/10.24432/C5BW33). License: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

- 541,909 raw transaction lines; 530,104 eligible positive sales lines after filter.
- Exclude cancellation invoices, nonpositive quantities/prices, and invalid timestamps.
- Aggregate across all eligible invoices, including sales without customer IDs.
- Fill absent calendar days with zero **recorded** sales; there are 69 such days.
- Exclude first and last observed calendar dates because they may be incomplete.
- Retain 372 complete calendar days from December 2, 2010 to December 8, 2011. Repeated invoice lines are not deduplicated without line-level identity evidence.

## 3. Leakage-safe methodology

```mermaid
flowchart LR
    A[Transactions] --> B[Clean and aggregate daily units]
    B --> C[Expanding historical window]
    C --> D[lag and rolling features]
    D --> E[Fit candidate model]
    E --> F[Recursive 7-day forecast]
    F --> G[WAPE and MAE]
```

- Features: lag 1/7/14/28, historical rolling 7/28-day means, 7-day standard deviation and day-of-week indicators. No realized sales from the day being predicted enter the features.
- Baseline: repeat the preceding week's sales for each weekday.
- Ridge with standardized features; histogram gradient boosting with regularization.
- 56-day validation: September 2–October 27, 2011 (eight weekly forecast origins).
- 42-day holdout: October 28–December 8, 2011 (six weekly origins). Refit every seven days on all data available at the origin, as an operational retraining simulation; actuals within the forecast block are never used.
- Select the model by validation WAPE; do not tune on the holdout.
- An illustrative next-week band uses the validation 90th percentile of absolute daily residuals (14,363 units). It covered 39/42 holdout days (92.9%). It is a descriptive error band, not a calibrated predictive interval or guaranteed coverage.

## 4. Reproduce

Use Python 3.12 (tested). Download the source ZIP from [UCI Online Retail](https://archive.ics.uci.edu/dataset/352/online-retail), extract `Online Retail.xlsx`, and put it in a local `data/` folder. Raw data is intentionally excluded from this repository.

```bash
python -m venv .venv
# macOS/Linux: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python src/forecast.py --data "data/Online Retail.xlsx" --out reports
python -m unittest discover -s tests -v
```

The script also accepts a CSV with the original column names. Committed reports were reproduced directly from the official workbook using the tested package versions.

## 5. Repository map

```text
src/forecast.py           Cleaning, features, walk-forward evaluation and reporting
tests/test_forecast.py    Lag, baseline, training alignment and metric tests
reports/                Actual metrics, predictions, example forecast and figure
.github/workflows/ci.yml  Test workflow for GitHub Actions
```

## 6. Limitations and next steps

- One historical year is not representative of current retail operations; Christmas season and wholesale orders can distort the results.
- Missing calendar dates may be closures or unrecorded transactions; fulfilled sales are not a measure of unmet demand.
- The data does not include inventory, stockouts, prices approved for future periods, promotions or business costs, so no inventory cost savings are claimed.
- Estimate SKU-level or hierarchical forecasts with more historical data, use probabilistic forecasts with proper calibration, and compare with modern forecasting packages.
- Add a model-serving endpoint or dashboard only once there is a genuine operational use case.

The results are historical and for portfolio demonstration, not a production deployment.

## Project provenance

This portfolio case study was developed with AI assistance. The data, calculations, benchmark results and tests are reproducible from the cited public dataset and accompanying code. No professional or commercial deployment is claimed.
