from fastapi import APIRouter, HTTPException
from app.core.config import FORECAST_HORIZON
from app.services.forecast_service import get_states, get_forecast_for_state, load_forecasts, train_all_states

router = APIRouter()

@router.get("/")
def home():
    return {"Welcome to Case Study Forcasting"}

@router.get("/health")
def health():
    return {"status": "ok", "service": "forecasting-api"}


@router.get("/states")
def states():
    return {"states": get_states()}


@router.get("/forecast/{state}")
def forecast_state(state: str):
    sdf = get_forecast_for_state(state)
    if sdf is None:
        raise HTTPException(status_code=404, detail=f"State not found: {state}")
    return {
        "state": sdf["state"].iloc[0],
        "horizon_weeks": FORECAST_HORIZON,
        "forecast": sdf.to_dict(orient="records"),
    }


@router.get("/forecast")
def forecast_all():
    df = load_forecasts()
    return {"horizon_weeks": FORECAST_HORIZON, "forecast": df.to_dict(orient="records")}


@router.post("/retrain")
def retrain():
    forecast_df, metrics_df = train_all_states()
    return {
        "message": "Training completed successfully",
        "forecast_rows": len(forecast_df),
        "metrics_rows": len(metrics_df),
    }
