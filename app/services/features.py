import numpy as np
import pandas as pd
import holidays
from app.core.config import DATE_COL, TARGET_COL


def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["day_of_week"] = out[DATE_COL].dt.dayofweek
    out["month"] = out[DATE_COL].dt.month
    out["week_of_year"] = out[DATE_COL].dt.isocalendar().week.astype(int)
    out["quarter"] = out[DATE_COL].dt.quarter

    us_holidays = holidays.US(years=range(out[DATE_COL].dt.year.min(), out[DATE_COL].dt.year.max() + 2))
    out["holiday_flag"] = out[DATE_COL].dt.date.astype("object").isin(us_holidays).astype(int)
    return out


def create_lag_features(df: pd.DataFrame) -> pd.DataFrame:
    out = add_time_features(df)
    # Required lag features. Because data is weekly after resampling, these mean previous 1, 7, and 30 observations.
    for lag in [1, 7, 30]:
        out[f"lag_{lag}"] = out[TARGET_COL].shift(lag)

    out["rolling_mean_4"] = out[TARGET_COL].shift(1).rolling(window=4).mean()
    out["rolling_std_4"] = out[TARGET_COL].shift(1).rolling(window=4).std()
    out["rolling_mean_8"] = out[TARGET_COL].shift(1).rolling(window=8).mean()
    out["rolling_std_8"] = out[TARGET_COL].shift(1).rolling(window=8).std()
    return out.dropna().reset_index(drop=True)


FEATURE_COLUMNS = [
    "day_of_week", "month", "week_of_year", "quarter", "holiday_flag",
    "lag_1", "lag_7", "lag_30", "rolling_mean_4", "rolling_std_4",
    "rolling_mean_8", "rolling_std_8"
]


def make_future_feature_row(history: pd.DataFrame, next_date: pd.Timestamp) -> pd.DataFrame:
    tmp = pd.DataFrame({DATE_COL: [next_date], TARGET_COL: [np.nan]})
    tmp = add_time_features(tmp)
    values = history[TARGET_COL].astype(float).values
    tmp["lag_1"] = values[-1]
    tmp["lag_7"] = values[-7] if len(values) >= 7 else values[-1]
    tmp["lag_30"] = values[-30] if len(values) >= 30 else values[0]
    tmp["rolling_mean_4"] = np.mean(values[-4:])
    tmp["rolling_std_4"] = np.std(values[-4:], ddof=1) if len(values[-4:]) > 1 else 0
    tmp["rolling_mean_8"] = np.mean(values[-8:])
    tmp["rolling_std_8"] = np.std(values[-8:], ddof=1) if len(values[-8:]) > 1 else 0
    return tmp[FEATURE_COLUMNS]
