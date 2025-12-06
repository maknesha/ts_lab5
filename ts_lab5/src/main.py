from pathlib import Path
import pandas as pd

from src.config import PLOTS_DIR, TABLES_DIR, FORECAST_MULTIPLIERS
from src.utils import (
    ensure_dirs,
    load_series,
    split_series,
    compute_metrics,
    save_metrics_table,
    plot_series,
    plot_series_with_ma,
    plot_train_test_forecast,
    plot_extended_forecast,
)
from src.models import moving_average, fit_arima, forecast_arima

def main():
    ensure_dirs()
    series = load_series("Oschadbank_3curr.xlsx")
    plot_series(series, PLOTS_DIR / "usd_series.png")

    ma_series = moving_average(series)
    ma_metrics = compute_metrics(series, ma_series)

    train, test = split_series(series)
    arima_model = fit_arima(train)
    test_forecast = arima_model.forecast(steps=len(test))
    test_forecast.index = test.index
    arima_metrics = compute_metrics(test, test_forecast)

    metrics_rows = []
    metrics_rows.append({"model": "moving_average", **ma_metrics})
    metrics_rows.append({"model": "arima", **arima_metrics})
    save_metrics_table(metrics_rows, "models_metrics.csv")

    plot_series_with_ma(series, ma_series, PLOTS_DIR / "usd_with_ma.png")
    plot_train_test_forecast(
        train, test, test_forecast, PLOTS_DIR / "arima_train_test_forecast.png"
    )

    full_model = fit_arima(series)
    n = len(series)
    steps_total = int(2 * n)
    extended_forecast = forecast_arima(full_model, steps_total, series.index)
    plot_extended_forecast(
        series, extended_forecast, PLOTS_DIR / "arima_extended_forecast.png"
    )

    interval_len = n
    rows = []
    for m in FORECAST_MULTIPLIERS:
        steps = int(m * interval_len)
        subset = extended_forecast.iloc[:steps]
        df_out = pd.DataFrame({"date": subset.index, "forecast_usd": subset.values})
        filename = f"arima_forecast_{str(m).replace('.', '_')}_interval.csv"
        df_out.to_csv(TABLES_DIR / filename, index=False)
        rows.append({"multiplier": m, "steps": steps})
    pd.DataFrame(rows).to_csv(
        TABLES_DIR / "forecast_intervals_info.csv", index=False
    )

if __name__ == "__main__":
    main()
