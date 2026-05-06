import traceback
import joblib
import pandas as pd

from app.core.config import (
    DATA_PATH, ARTIFACT_DIR, MODEL_REGISTRY_PATH, FORECAST_OUTPUT_PATH,
    METRICS_OUTPUT_PATH, STATE_COL, DATE_COL, TARGET_COL,
    FORECAST_HORIZON, VALIDATION_WEEKS
)
from app.services.data_loader import load_excel_data, prepare_state_series
from app.services.model_trainers import (
    train_validation_split,
    fit_predict_sarima, fit_predict_prophet, fit_predict_xgboost, fit_predict_lstm,
    forecast_sarima, forecast_prophet, forecast_xgboost, forecast_lstm,
    evaluate_predictions,
)


def train_all_states(data_path=DATA_PATH):
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    raw = load_excel_data(data_path)
    states = sorted(raw[STATE_COL].unique())

    registry = {}
    all_metrics = []
    all_forecasts = []

    for state in states:
        print(f"Training models for {state}...")
        series = prepare_state_series(raw, state)
        train, valid = train_validation_split(series, VALIDATION_WEEKS)
        candidates = []

        # SARIMA
        try:
            model, pred = fit_predict_sarima(train, valid)
            metric = evaluate_predictions("SARIMA", valid, pred)
            candidates.append((metric, model))
            all_metrics.append({"state": state, **metric})
        except Exception as e:
            all_metrics.append({"state": state, "model_name": "SARIMA", "error": str(e)})
            traceback.print_exc()

        # Prophet
        try:
            model, pred = fit_predict_prophet(train, valid)
            metric = evaluate_predictions("Prophet", valid, pred)
            candidates.append((metric, model))
            all_metrics.append({"state": state, **metric})
        except Exception as e:
            all_metrics.append({"state": state, "model_name": "Prophet", "error": str(e)})
            traceback.print_exc()

        # XGBoost
        try:
            model, pred, pred_dates = fit_predict_xgboost(train, valid)
            metric = evaluate_predictions("XGBoost", valid, pred, pred_dates)
            candidates.append((metric, model))
            all_metrics.append({"state": state, **metric})
        except Exception as e:
            all_metrics.append({"state": state, "model_name": "XGBoost", "error": str(e)})
            traceback.print_exc()

        # LSTM
        try:
            model, pred = fit_predict_lstm(train, valid)
            metric = evaluate_predictions("LSTM", valid, pred)
            candidates.append((metric, model))
            all_metrics.append({"state": state, **metric})
        except Exception as e:
            all_metrics.append({"state": state, "model_name": "LSTM", "error": str(e)})
            traceback.print_exc()

        if not candidates:
            raise RuntimeError(f"All models failed for state: {state}")

        best_metric, best_model = sorted(candidates, key=lambda x: x[0]["rmse"])[0]
        best_name = best_metric["model_name"]

        # Refit best model on full series where applicable and generate next 8 weeks.
        if best_name == "SARIMA":
            full_model, _ = fit_predict_sarima(series.iloc[:-FORECAST_HORIZON], series.iloc[-FORECAST_HORIZON:])
            future_dates = pd.date_range(series[DATE_COL].max() + pd.offsets.Week(), periods=FORECAST_HORIZON, freq="W")
            future_pred = forecast_sarima(full_model, FORECAST_HORIZON)
            model_to_save = full_model
        elif best_name == "Prophet":
            full_model, _ = fit_predict_prophet(series.iloc[:-FORECAST_HORIZON], series.iloc[-FORECAST_HORIZON:])
            future_dates, future_pred = forecast_prophet(full_model, series[DATE_COL].max(), FORECAST_HORIZON)
            model_to_save = full_model
        elif best_name == "XGBoost":
            # Fit XGBoost on nearly full data with lag features; then recursive forecast.
            full_model, _, _ = fit_predict_xgboost(series.iloc[:-FORECAST_HORIZON], series.iloc[-FORECAST_HORIZON:])
            future_dates, future_pred = forecast_xgboost(full_model, series, FORECAST_HORIZON)
            model_to_save = full_model
        else:
            full_model, _ = fit_predict_lstm(series.iloc[:-FORECAST_HORIZON], series.iloc[-FORECAST_HORIZON:])
            future_dates, future_pred = forecast_lstm(full_model, series, FORECAST_HORIZON)
            model_to_save = full_model

        registry[state] = {
            "best_model_name": best_name,
            "validation_rmse": best_metric["rmse"],
            "model": model_to_save,
            "history": series,
        }

        state_forecast = pd.DataFrame({
            "state": state,
            "forecast_date": future_dates,
            "predicted_sales": future_pred,
            "best_model": best_name,
            "validation_rmse": best_metric["rmse"],
        })
        all_forecasts.append(state_forecast)

    metrics_df = pd.DataFrame(all_metrics)
    forecast_df = pd.concat(all_forecasts, ignore_index=True)
    metrics_df.to_csv(METRICS_OUTPUT_PATH, index=False)
    forecast_df.to_csv(FORECAST_OUTPUT_PATH, index=False)
    joblib.dump(registry, MODEL_REGISTRY_PATH)
    return forecast_df, metrics_df


def load_forecasts():
    if not FORECAST_OUTPUT_PATH.exists():
        train_all_states()
    return pd.read_csv(FORECAST_OUTPUT_PATH, parse_dates=["forecast_date"])


def get_states():
    df = load_forecasts()
    return sorted(df["state"].unique())


def get_forecast_for_state(state: str):
    df = load_forecasts()
    sdf = df[df["state"].str.lower() == state.lower()].copy()
    if sdf.empty:
        return None
    return sdf.sort_values("forecast_date")
