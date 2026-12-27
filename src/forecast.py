"""Walk-forward, seven-day retail volume forecasting with no within-week look-ahead."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HORIZON = 7
LAGS = (1, 7, 14, 28)
MODELS = ("seasonal_naive", "ridge", "hist_gradient_boosting")


def daily_sales(raw: pd.DataFrame) -> tuple[pd.Series, dict]:
    required = {"InvoiceNo", "InvoiceDate", "Quantity", "UnitPrice"}
    if not required <= set(raw):
        raise ValueError(f"Missing columns: {required - set(raw)}")
    data = raw.copy()
    data["InvoiceDate"] = pd.to_datetime(data["InvoiceDate"], errors="coerce")
    data["Quantity"] = pd.to_numeric(data["Quantity"], errors="coerce")
    data["UnitPrice"] = pd.to_numeric(data["UnitPrice"], errors="coerce")
    valid = (data.InvoiceDate.notna() & data.InvoiceNo.notna() &
             ~data.InvoiceNo.astype(str).str.upper().str.startswith("C") &
             data.Quantity.gt(0) & data.UnitPrice.gt(0))
    sales = data.loc[valid]
    if sales.empty:
        raise ValueError("No valid positive sales lines")
    by_day = sales.groupby(sales.InvoiceDate.dt.normalize()).Quantity.sum()
    # Missing dates are treated as zero recorded sales, not zero latent demand.
    full = by_day.reindex(pd.date_range(by_day.index.min(), by_day.index.max(), freq="D"), fill_value=0)
    # The first and last data dates may be partial trading days.
    series = full.iloc[1:-1].astype(float).rename("units")
    if len(series) < 175:
        raise ValueError("At least 175 complete days are required")
    return series, {"raw_rows": int(len(data)), "eligible_rows": int(valid.sum()),
                    "excluded_rows": int((~valid).sum()), "complete_days": len(series),
                    "zero_recorded_days": int((series == 0).sum()),
                    "start": str(series.index[0].date()), "end": str(series.index[-1].date())}


def features(history: np.ndarray, day: pd.Timestamp) -> list[float]:
    """Every lag comes from strictly earlier observations or model predictions."""
    values = [float(history[-lag]) for lag in LAGS]
    values += [float(np.mean(history[-7:])), float(np.mean(history[-28:])),
               float(np.std(history[-7:]))]
    return values + [float(day.dayofweek == i) for i in range(7)]


def training_matrix(history: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    arr = history.to_numpy(dtype=float)
    x = [features(arr[:i], history.index[i]) for i in range(max(LAGS), len(arr))]
    return np.asarray(x), arr[max(LAGS):]


def fit_predict(history: pd.Series, future_dates: pd.DatetimeIndex, model_name: str) -> np.ndarray:
    """Fit at forecast origin, predict recursively without looking at actual future values."""
    arr = list(history.astype(float))
    if model_name == "seasonal_naive":
        model = None
    elif model_name == "ridge":
        model = make_pipeline(StandardScaler(), Ridge(alpha=8.0))
    elif model_name == "hist_gradient_boosting":
        model = HistGradientBoostingRegressor(max_iter=120, max_leaf_nodes=10,
                                               min_samples_leaf=12, l2_regularization=1.0,
                                               random_state=42, early_stopping=False)
    else:
        raise ValueError(f"Unknown model {model_name}")
    if model is not None:
        x, y = training_matrix(history)
        model.fit(x, y)
    predictions = []
    for date in future_dates:
        pred = arr[-7] if model is None else float(model.predict([features(np.asarray(arr), date)])[0])
        pred = max(0.0, pred)
        arr.append(pred)
        predictions.append(pred)
    return np.asarray(predictions)


def backtest(series: pd.Series, start: int, end: int) -> pd.DataFrame:
    """Refit weekly using history available at the origin; simulate a seven-day plan."""
    rows = []
    for origin in range(start, end, HORIZON):
        history = series.iloc[:origin]
        actual = series.iloc[origin:min(origin + HORIZON, end)]
        for name in MODELS:
            pred = fit_predict(history, actual.index, name)
            rows.extend({"date": d, "origin": history.index[-1], "model": name,
                         "actual": float(y), "prediction": float(p)}
                        for d, y, p in zip(actual.index, actual, pred))
    return pd.DataFrame(rows)


def metrics(frame: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for name, group in frame.groupby("model"):
        actual, pred = group.actual.to_numpy(), group.prediction.to_numpy()
        error = actual - pred
        denom = np.abs(actual).sum()
        rows.append({"model": name, "mae": float(np.mean(np.abs(error))),
                     "rmse": float(np.sqrt(np.mean(error ** 2))),
                     "wape_pct": float(100 * np.abs(error).sum() / denom) if denom else float("nan")})
    return pd.DataFrame(rows).sort_values("wape_pct").reset_index(drop=True)


def chart(test: pd.DataFrame, model: str, scores: pd.DataFrame, out: Path) -> None:
    chosen = test[test.model == model].sort_values("date")
    baseline = test[test.model == "seasonal_naive"].sort_values("date")
    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.spines.top": False,
                         "axes.spines.right": False, "font.size": 11})
    fig, (ax, bar) = plt.subplots(2, 1, figsize=(11.5, 7), gridspec_kw={"height_ratios": [2, 1]})
    ax.plot(chosen.date, chosen.actual, color="#24374a", lw=2.1, label="Recorded sales")
    labels = {"seasonal_naive": "Seasonal naïve", "ridge": "Ridge regression", "hist_gradient_boosting": "Gradient boosting"}
    ax.plot(chosen.date, chosen.prediction, color="#06837d", lw=2, label=f"Selected: {labels[model]}")
    if model != "seasonal_naive":
        ax.plot(baseline.date, baseline.prediction, color="#8c98a5", lw=1.25, ls="--", label="Seasonal naïve")
    ax.set_ylabel("Units per day")
    ax.set_title("42-day holdout • weekly seven-day forecasts", loc="left", weight="bold")
    ax.grid(axis="y", alpha=.2)
    ax.legend(frameon=False, loc="upper left", fontsize=10)
    sc = scores.sort_values("wape_pct", ascending=False)
    bars = bar.barh([labels[x] for x in sc.model], sc.wape_pct,
                    color=["#06837d" if x == model else "#b8c8cd" for x in sc.model], height=.55)
    for rect, value in zip(bars, sc.wape_pct):
        bar.text(value + max(sc.wape_pct)*.02, rect.get_y()+rect.get_height()/2, f"{value:.1f}%", va="center")
    bar.set_xlim(0, max(sc.wape_pct)*1.22)
    bar.set_xlabel("Weighted absolute percentage error (lower is better)")
    bar.set_title("Holdout model comparison", loc="left", weight="bold")
    bar.grid(axis="x", alpha=.15)
    fig.tight_layout(pad=2)
    fig.savefig(out / "holdout.png", dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def run(path: Path, out: Path) -> dict:
    raw = pd.read_excel(path) if path.suffix.lower() == ".xlsx" else pd.read_csv(path)
    series, quality = daily_sales(raw)
    out.mkdir(parents=True, exist_ok=True)
    test_start = len(series) - 42
    val_start = test_start - 56
    val = backtest(series, val_start, test_start)
    val_metrics = metrics(val)
    winner = str(val_metrics.iloc[0].model)
    test = backtest(series, test_start, len(series))
    test_metrics = metrics(test)
    # Descriptive symmetric error band; no claim of distribution-free coverage.
    chosen_val = val[val.model == winner]
    radius = float(np.quantile(np.abs(chosen_val.actual - chosen_val.prediction), .90, method="higher"))
    chosen_test = test[test.model == winner].copy()
    lower = np.maximum(0, chosen_test.prediction - radius)
    upper = chosen_test.prediction + radius
    coverage = float(((chosen_test.actual >= lower) & (chosen_test.actual <= upper)).mean())
    dates = pd.date_range(series.index[-1] + pd.Timedelta(days=1), periods=7, freq="D")
    forecast = fit_predict(series, dates, winner)
    final = pd.DataFrame({"date": dates, "prediction": forecast, "lower": np.maximum(0, forecast-radius), "upper": forecast+radius})
    summary = {"data_quality": quality, "selected_model": winner,
               "validation_start": str(series.index[val_start].date()), "validation_end": str(series.index[test_start-1].date()),
               "test_start": str(series.index[test_start].date()), "test_end": str(series.index[-1].date()),
               "validation": val_metrics.to_dict("records"), "test": test_metrics.to_dict("records"),
               "validation_abs_error_p90": radius, "holdout_band_coverage": coverage}
    series.to_csv(out / "daily_sales.csv", index_label="date")
    val.to_csv(out / "validation_predictions.csv", index=False)
    test.to_csv(out / "test_predictions.csv", index=False)
    val_metrics.to_csv(out / "validation_metrics.csv", index=False)
    test_metrics.to_csv(out / "test_metrics.csv", index=False)
    final.to_csv(out / "example_next_week.csv", index=False)
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    chart(test, winner, test_metrics, out)
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, default=Path("reports"))
    args = p.parse_args()
    print(json.dumps(run(args.data, args.out), indent=2))
