import pandas as pd
from statsmodels.tsa.arima.model import ARIMA
from src.config import ROLLING_WINDOW, ARIMA_ORDER


def moving_average(series: pd.Series):
    return series.rolling(window=ROLLING_WINDOW, min_periods=ROLLING_WINDOW).mean()

def fit_arima(series: pd.Series):
    model = ARIMA(series, order=ARIMA_ORDER)
    fitted = model.fit()
    return fitted

def forecast_arima(model, steps: int, last_index):
    freq = pd.infer_freq(last_index)
    if freq is None:
        freq = "D"
    start = last_index[-1] + pd.tseries.frequencies.to_offset(freq)
    index = pd.date_range(start=start, periods=steps, freq=freq)
    forecast = model.forecast(steps=steps)
    forecast.index = index
    return forecast
