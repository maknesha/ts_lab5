from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "output"
PLOTS_DIR = OUTPUT_DIR / "plots"
TABLES_DIR = OUTPUT_DIR / "tables"

TIME_COL = "Дата"
VALUE_COL = "USD"

TRAIN_RATIO = 0.8
ROLLING_WINDOW = 5
FORECAST_MULTIPLIERS = [0.5, 1.0, 1.5, 2.0]
ARIMA_ORDER = (1, 1, 1)
