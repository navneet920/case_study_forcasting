import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from statsmodels.tsa.statespace.sarimax import SARIMAX
from prophet import Prophet
from xgboost import XGBRegressor
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping

from app.core.config import DATE_COL, TARGET_COL, FORECAST_HORIZON, FREQ, RANDOM_STATE
from app.services.features import create_lag_features, FEATURE_COLUMNS, make_future_feature_row
from app.utils.metrics import rmse, mae, mape


def train_validation_split(series_df: pd.DataFrame, validation_weeks: int):
    if len(series_df) <= validation_weeks + 40:
        validation_weeks = max(4, min(validation_weeks, len(series_df) // 5))
    train = series_df.iloc[:-validation_weeks].copy()
    valid = series_df.iloc[-validation_weeks:].copy()
    return train, valid


def fit_predict_sarima(train: pd.DataFrame, valid: pd.DataFrame):
    model = SARIMAX(
        train[TARGET_COL],
        order=(1, 1, 1),
        seasonal_order=(1, 1, 1, 52),
        enforce_stationarity=False,
        enforce_invertibility=False,
    )
    fitted = model.fit(disp=False)
    pred = fitted.forecast(steps=len(valid))
    return fitted, np.maximum(pred.values, 0)


def fit_predict_prophet(train: pd.DataFrame, valid: pd.DataFrame):
    ptrain = train.rename(columns={DATE_COL: "ds", TARGET_COL: "y"})[["ds", "y"]]
    model = Prophet(yearly_seasonality=True, weekly_seasonality=False, daily_seasonality=False)
    model.fit(ptrain)
    future = valid[[DATE_COL]].rename(columns={DATE_COL: "ds"})
    forecast = model.predict(future)
    return model, np.maximum(forecast["yhat"].values, 0)


def fit_predict_xgboost(train: pd.DataFrame, valid: pd.DataFrame):
    combined = pd.concat([train, valid], ignore_index=True)
    feat_df = create_lag_features(combined)
    train_end_date = train[DATE_COL].max()
    train_feat = feat_df[feat_df[DATE_COL] <= train_end_date]
    valid_feat = feat_df[feat_df[DATE_COL] > train_end_date]

    model = XGBRegressor(
        n_estimators=500,
        learning_rate=0.03,
        max_depth=4,
        subsample=0.9,
        colsample_bytree=0.9,
        objective="reg:squarederror",
        random_state=RANDOM_STATE,
    )
    model.fit(train_feat[FEATURE_COLUMNS], train_feat[TARGET_COL])
    pred = model.predict(valid_feat[FEATURE_COLUMNS])
    return model, np.maximum(pred, 0), valid_feat[DATE_COL].values


def build_lstm_sequences(values, window=12):
    X, y = [], []
    for i in range(window, len(values)):
        X.append(values[i-window:i])
        y.append(values[i])
    return np.array(X), np.array(y)


def fit_predict_lstm(train: pd.DataFrame, valid: pd.DataFrame, window=12):
    scaler = MinMaxScaler()
    train_values = train[[TARGET_COL]].values.astype(float)
    scaled = scaler.fit_transform(train_values)
    X_train, y_train = build_lstm_sequences(scaled.flatten(), window=window)
    X_train = X_train.reshape((X_train.shape[0], X_train.shape[1], 1))

    model = Sequential([
        LSTM(64, activation="tanh", input_shape=(window, 1)),
        Dropout(0.2),
        Dense(1)
    ])
    model.compile(optimizer="adam", loss="mse")
    model.fit(
        X_train, y_train,
        epochs=80,
        batch_size=16,
        verbose=0,
        callbacks=[EarlyStopping(monitor="loss", patience=10, restore_best_weights=True)]
    )

    history = scaled.flatten().tolist()
    preds_scaled = []
    for _ in range(len(valid)):
        x = np.array(history[-window:]).reshape((1, window, 1))
        p = model.predict(x, verbose=0)[0][0]
        preds_scaled.append(p)
        history.append(p)
    pred = scaler.inverse_transform(np.array(preds_scaled).reshape(-1, 1)).flatten()
    return {"model": model, "scaler": scaler, "window": window}, np.maximum(pred, 0)


def forecast_sarima(model, steps=FORECAST_HORIZON):
    return np.maximum(model.forecast(steps=steps).values, 0)


def forecast_prophet(model, last_date, steps=FORECAST_HORIZON):
    future_dates = pd.date_range(last_date + pd.tseries.frequencies.to_offset(FREQ), periods=steps, freq=FREQ)
    future = pd.DataFrame({"ds": future_dates})
    fc = model.predict(future)
    return future_dates, np.maximum(fc["yhat"].values, 0)


def forecast_xgboost(model, history_df, steps=FORECAST_HORIZON):
    history = history_df.copy()
    dates, preds = [], []
    for _ in range(steps):
        next_date = history[DATE_COL].max() + pd.tseries.frequencies.to_offset(FREQ)
        X_next = make_future_feature_row(history, next_date)
        pred = float(model.predict(X_next)[0])
        pred = max(pred, 0)
        dates.append(next_date)
        preds.append(pred)
        history = pd.concat([history, pd.DataFrame({DATE_COL: [next_date], TARGET_COL: [pred]})], ignore_index=True)
    return pd.to_datetime(dates), np.array(preds)


def forecast_lstm(model_bundle, history_df, steps=FORECAST_HORIZON):
    model = model_bundle["model"]
    scaler = model_bundle["scaler"]
    window = model_bundle["window"]
    scaled_history = scaler.transform(history_df[[TARGET_COL]].values.astype(float)).flatten().tolist()
    preds_scaled = []
    for _ in range(steps):
        x = np.array(scaled_history[-window:]).reshape((1, window, 1))
        p = model.predict(x, verbose=0)[0][0]
        preds_scaled.append(p)
        scaled_history.append(p)
    pred = scaler.inverse_transform(np.array(preds_scaled).reshape(-1, 1)).flatten()
    dates = pd.date_range(history_df[DATE_COL].max() + pd.tseries.frequencies.to_offset(FREQ), periods=steps, freq=FREQ)
    return dates, np.maximum(pred, 0)


def evaluate_predictions(name, valid_df, pred, pred_dates=None):
    if pred_dates is not None:
        temp = pd.DataFrame({DATE_COL: pd.to_datetime(pred_dates), "prediction": pred})
        merged = valid_df.merge(temp, on=DATE_COL, how="inner")
        y_true = merged[TARGET_COL].values
        y_pred = merged["prediction"].values
    else:
        y_true = valid_df[TARGET_COL].values[:len(pred)]
        y_pred = pred[:len(y_true)]
    return {
        "model_name": name,
        "rmse": rmse(y_true, y_pred),
        "mae": mae(y_true, y_pred),
        "mape": mape(y_true, y_pred),
    }
