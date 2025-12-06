from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error
import matplotlib.pyplot as plt
from src.config import DATA_DIR, TIME_COL, VALUE_COL, TRAIN_RATIO, PLOTS_DIR, TABLES_DIR

def ensure_dirs():
    for d in [PLOTS_DIR, TABLES_DIR]:
        Path(d).mkdir(parents=True, exist_ok=True)

def load_series(filename: str):
    path = DATA_DIR / filename
    df = pd.read_excel(path)
    df[TIME_COL] = pd.to_datetime(df[TIME_COL], dayfirst=True)
    df = df.sort_values(TIME_COL)
    df = df.set_index(TIME_COL)
    series = df[VALUE_COL].astype(float)
    return series

def split_series(series: pd.Series):
    n = len(series)
    split_idx = int(n * TRAIN_RATIO)
    train = series.iloc[:split_idx]
    test = series.iloc[split_idx:]
    return train, test

def compute_metrics(y_true, y_pred):
    y_true = pd.Series(y_true)
    y_pred = pd.Series(y_pred)
    df = pd.concat([y_true, y_pred], axis=1, join="inner")
    df = df.dropna()
    yt = df.iloc[:, 0].values
    yp = df.iloc[:, 1].values
    mae = mean_absolute_error(yt, yp)
    mse = mean_squared_error(yt, yp)
    rmse = np.sqrt(mse)
    return {"mae": mae, "mse": mse, "rmse": rmse}

def save_metrics_table(rows, filename: str):
    df = pd.DataFrame(rows)
    df.to_csv(TABLES_DIR / filename, index=False)

def plot_series(series: pd.Series, path):
    plt.figure()
    series.plot()
    plt.xlabel("Date")
    plt.ylabel("Value")
    plt.tight_layout()
    plt.savefig(path)
    plt.close()

def plot_series_with_ma(series: pd.Series, ma_series: pd.Series, path):
    plt.figure()
    series.plot(label="Original")
    ma_series.plot(label="Moving average")
    plt.legend()
    plt.xlabel("Date")
    plt.ylabel("Value")
    plt.tight_layout()
    plt.savefig(path)
    plt.close()

def plot_train_test_forecast(train: pd.Series, test: pd.Series, forecast: pd.Series, path):
    plt.figure()
    train.plot(label="Train")
    test.plot(label="Test")
    forecast.plot(label="Forecast")
    plt.legend()
    plt.xlabel("Date")
    plt.ylabel("Value")
    plt.tight_layout()
    plt.savefig(path)
    plt.close()

def plot_extended_forecast(series: pd.Series, forecast: pd.Series, path):
    plt.figure()
    series.plot(label="History")
    forecast.plot(label="Forecast")
    plt.legend()
    plt.xlabel("Date")
    plt.ylabel("Value")
    plt.tight_layout()
    plt.savefig(path)
    plt.close()
