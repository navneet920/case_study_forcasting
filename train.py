from app.services.forecast_service import train_all_states

if __name__ == "__main__":
    forecast_df, metrics_df = train_all_states()
    print("\nTraining completed.")
    print("Forecast sample:")
    print(forecast_df.head(20))
    print("\nMetrics sample:")
    print(metrics_df.head(20))
