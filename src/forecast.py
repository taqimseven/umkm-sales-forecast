"""Leakage-aware recursive demand forecasts, with a seasonal-naive baseline."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, root_mean_squared_error

LAGS = (1, 7, 14, 28)
WINDOWS = (7, 28)
WARMUP = max(*LAGS, *WINDOWS)
HOLDOUT_DAYS = 14
MAX_HORIZON = 30
RF = "Random Forest"
BASELINE = "Seasonal Naive"
FEATURE_NAMES = [
    "hari_minggu_sin", "hari_minggu_cos", "bulan_sin", "bulan_cos",
    "akhir_pekan", *[f"lag_{lag}" for lag in LAGS],
    *[f"mean_{window}" for window in WINDOWS],
]


@dataclass
class ForecastResult:
    forecast: pd.DataFrame
    evaluation: pd.DataFrame
    predictions: pd.DataFrame


def features(day: pd.Timestamp, history: list[float]) -> list[float]:
    """Only known date and observations strictly BEFORE day."""
    weekday = day.dayofweek
    month = day.month - 1
    return [
        np.sin(2 * np.pi * weekday / 7), np.cos(2 * np.pi * weekday / 7),
        np.sin(2 * np.pi * month / 12), np.cos(2 * np.pi * month / 12),
        float(weekday >= 5), *[history[-lag] for lag in LAGS],
        *[float(np.mean(history[-window:])) for window in WINDOWS],
    ]


def fit_model(series: pd.Series) -> RandomForestRegressor:
    history = series.to_numpy(dtype=float).tolist()
    if len(history) <= WARMUP:
        raise ValueError("Data pelatihan tidak cukup.")
    X = [features(day, history[:i]) for i, day in enumerate(series.index) if i >= WARMUP]
    y = history[WARMUP:]
    model = RandomForestRegressor(
        n_estimators=120, max_depth=10, min_samples_leaf=2, random_state=42, n_jobs=1
    )
    model.fit(np.asarray(X), y)
    return model


def recursive_forecast(
    series: pd.Series, days: int, model: RandomForestRegressor | None = None
) -> pd.Series:
    """None = seasonal naive (same weekday last week); never see future actuals."""
    if not 1 <= days <= MAX_HORIZON:
        raise ValueError(f"Horizon harus 1–{MAX_HORIZON} hari.")
    history = series.to_numpy(dtype=float).tolist()
    if len(history) < WARMUP:
        raise ValueError("Riwayat terlalu pendek.")
    dates = pd.date_range(series.index[-1] + pd.Timedelta(days=1), periods=days, freq="D")
    forecasts = []
    for day in dates:
        estimate = history[-7] if model is None else float(model.predict([features(day, history)])[0])
        estimate = max(0.0, estimate)
        history.append(estimate)
        forecasts.append(estimate)
    return pd.Series(forecasts, index=dates, name="prediksi")


def metrics(actual: pd.Series, estimate: pd.Series) -> dict[str, float]:
    y = actual.to_numpy(dtype=float)
    p = estimate.to_numpy(dtype=float)
    denominator = np.abs(y).sum()
    return {
        "mae": float(mean_absolute_error(y, p)),
        "rmse": float(root_mean_squared_error(y, p)),
        "wape": float(100 * np.abs(y - p).sum() / denominator) if denominator else np.nan,
    }


def forecast_product(series: pd.Series, product: str, horizon: int) -> ForecastResult:
    # Train -> validation (select using MAE) -> independent test (report only).
    n = HOLDOUT_DAYS
    initial, validation, test = series.iloc[:-2*n], series.iloc[-2*n:-n], series.iloc[-n:]
    if len(initial) <= WARMUP:
        raise ValueError("Riwayat terlalu pendek untuk validasi dan pengujian.")
    rf_validation = recursive_forecast(initial, n, fit_model(initial))
    base_validation = recursive_forecast(initial, n)
    val_scores = {RF: metrics(validation, rf_validation)["mae"],
                  BASELINE: metrics(validation, base_validation)["mae"]}
    # Prefer simpler baseline in ties; do not choose based on test outcomes.
    chosen = RF if val_scores[RF] < val_scores[BASELINE] else BASELINE

    before_test = series.iloc[:-n]
    rf_test = recursive_forecast(before_test, n, fit_model(before_test))
    base_test = recursive_forecast(before_test, n)
    test_predictions = {RF: rf_test, BASELINE: base_test}
    records = [
        {"produk": product, "model": name, "dipilih": name == chosen,
         "mae_validasi": val_scores[name], **metrics(test, pred)}
        for name, pred in test_predictions.items()
    ]
    predictions = pd.DataFrame({
        "tanggal": test.index, "produk": product, "aktual": test.to_numpy(),
        "random_forest": rf_test.to_numpy(), "seasonal_naive": base_test.to_numpy(),
        "prediksi_terpilih": test_predictions[chosen].to_numpy(),
    })
    # Deployment model learns ALL historical data only after test is measured.
    final_model = fit_model(series) if chosen == RF else None
    future = recursive_forecast(series, horizon, final_model)
    forecast = pd.DataFrame({
        "tanggal": future.index, "produk": product, "prediksi_unit": future.to_numpy(), "model": chosen,
    })
    return ForecastResult(forecast, pd.DataFrame(records), predictions)


def forecast_all(data: pd.DataFrame, horizon: int = MAX_HORIZON) -> ForecastResult:
    """Expects data returned by validate_sales/load_sales."""
    results = []
    for product, group in data.groupby("produk", sort=True):
        series = group.sort_values("tanggal").set_index("tanggal")["jumlah_terjual"].asfreq("D")
        if series.isna().any():
            raise ValueError(f"Data harian {product} tidak lengkap.")
        results.append(forecast_product(series, str(product), horizon))
    return ForecastResult(*[
        pd.concat([getattr(result, name) for result in results], ignore_index=True)
        for name in ("forecast", "evaluation", "predictions")
    ])
