from fastapi import FastAPI
from app.api.routes import router

app = FastAPI(
    title="State Sales Forecasting API",
    description="End-to-end time series forecasting system with SARIMA, Prophet, XGBoost, and LSTM.",
    version="1.0.0",
)

app.include_router(router)
