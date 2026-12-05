# AgentWeather

AI-powered next-hour weather and air-quality forecasting system.

## Project Overview

AgentWeather uses machine learning and AI agents to forecast weather and air-quality conditions. The project is in development.

## Technologies

- Python
- Scikit-learn
- TensorFlow
- SARIMAX
- Hopsworks
- LangGraph
- Groq API
- Streamlit
- GitHub Actions

## Forecast Targets

The project is designed to forecast the following weather and air-quality variables:

| Forecast Target | Unit |
|---|---|
| Air Quality Index (AQI) | US AQI points |
| Temperature | °C |
| Precipitation | mm |
| Humidity | % |
| UV Index | UV Index value |
| Wind Speed | m/s |
| Wind Direction | Degrees (°) |

UV Index is a planned forecast target and is not yet included in the current model evaluation.

## Forecast Horizon

AgentWeather currently predicts weather and air-quality conditions one hour ahead using historical observations, lag features, rolling statistics, and time-based features.

## Data Sources

Historical weather and air-quality data for Karachi (2024–2025) is collected from:

- **Open-Meteo Historical Weather API:** Hourly weather variables.
- **Open-Meteo Air Quality API:** PM2.5, PM10, and US AQI using the CAMS Global model.

The historical dataset contains modelled data rather than verified ground-station measurements. All timestamps are stored in UTC.

## Model Evaluation

Models were selected using validation performance and evaluated on a separate held-out test set.

| Forecast Target | Selected Model | MAE | RMSE | R² |
|---|---|---:|---:|---:|
| AQI | Persistence | 1.6115 | 3.9534 | 0.9751 |
| Humidity | XGBoost | 2.1581 | 3.0846 | 0.9825 |
| Precipitation | Persistence | 0.0112 | 0.1158 | -0.1771 |
| Temperature | XGBoost | 0.2856 | 0.4178 | 0.9921 |
| Wind Direction | XGBoost | 9.4596° | — | — |
| Wind Speed | Random Forest | 0.2515 | 0.3601 | 0.8880 |

### Evaluation Notes

- XGBoost performed better than the persistence baseline for humidity, temperature, and wind direction.
- Random Forest performed better than persistence for wind speed.
- Persistence was selected for AQI and precipitation based on validation MAE.
- Precipitation has a negative R², indicating that the selected model does not explain test-set variation well.
- Wind-direction RMSE and R² are not reported. Circular error metrics are more appropriate for directions that wrap around at 360°.
- The test set was used for final evaluation, not model selection or tuning.
- UV Index is a planned forecast target and has not been included in this evaluation.

## Project Status

In Development.

The current evaluation covers AQI, temperature, precipitation, humidity, wind speed, and wind direction. The forecasting pipeline is currently designed for one-hour-ahead predictions.