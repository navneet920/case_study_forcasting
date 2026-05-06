# End-to-End Time Series Forecasting System with API

This project solves the assignment: forecast the next 8 weeks of sales for each state using historical Excel data.

## Implemented requirements
- Handles missing dates and missing values.
- Handles trend and seasonality.
- Trains and compares SARIMA, Prophet, XGBoost with lag features, and LSTM.
- Uses time-series validation split to avoid data leakage.
- Automatically selects the best model per state using validation RMSE.
- Exposes forecasts through FastAPI REST endpoints.
- Generates next 8-week forecasts for every state.

## Project structure
```text
forecasting_api_project/
├── app/
│   ├── main.py
│   ├── core/config.py
│   ├── api/routes.py
│   ├── models/schemas.py
│   ├── services/data_loader.py
│   ├── services/features.py
│   ├── services/model_trainers.py
│   ├── services/forecast_service.py
│   └── utils/metrics.py
├── data/forcasting_case_study.xlsx
├── artifacts/
├── train.py
├── requirements.txt
└── README.md
```

## Run locally
```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux/Mac
source .venv/bin/activate

pip install -r requirements.txt
python train.py
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

## API endpoints
```bash
GET  /health
GET  /states
GET  /forecast/{state}
GET  /forecast
POST /retrain
```

Example:
```bash
curl http://127.0.0.1:8000/forecast/California
curl http://127.0.0.1:8000/forecast
```
