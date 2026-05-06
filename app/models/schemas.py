from pydantic import BaseModel
from typing import List
from datetime import date


class ForecastRow(BaseModel):
    state: str
    forecast_date: date
    predicted_sales: float
    best_model: str
    validation_rmse: float


class StateForecastResponse(BaseModel):
    state: str
    horizon_weeks: int
    forecast: List[ForecastRow]
