
import joblib
import numpy as np
import pandas as pd

from pathlib import Path

from src.ingestion.recent_history import fetch_recent_history
from src.features.feature_engineering import (
    create_time_features,
    create_lag_features,
)
from src.models.train import prepare_features
from config.settings import TIMEZONE
from config.alert_rules import evaluate_alerts


MODEL_DIR = Path("models")


def load_model(filename):
    """Load a saved model bundle."""
    path = MODEL_DIR / filename

    if not path.exists():
        raise FileNotFoundError(f"Model file not found: {path}")

    return joblib.load(path)


def prepare_latest_input(history, feature_columns):
    """Generate features and prepare the latest row for prediction."""

    featured = create_time_features(history.copy())
    featured = create_lag_features(featured)

    X = prepare_features(featured)

    missing = [
        column for column in feature_columns
        if column not in X.columns
    ]

    if missing:
        raise ValueError(
            f"Missing model features: {missing}"
        )

    return X.iloc[[-1]].reindex(columns=feature_columns)


def predict_next_hour():
    """Generate a one-hour-ahead weather and air-quality forecast."""

    # 1. Fetch recent hourly data.
    history = fetch_recent_history()

    # 2. Load saved model bundles.
    temperature_bundle = load_model("temperature.joblib")
    humidity_bundle = load_model("humidity.joblib")
    wind_speed_bundle = load_model("wind_speed.joblib")
    wind_direction_bundle = load_model("wind_direction.joblib")
    rainfall_classifier_bundle = load_model(
        "rainfall_classifier.joblib"
    )
    rainfall_regressor_bundle = load_model(
        "rainfall_regressor_log.joblib"
    )

    # 3. Prepare model input using the trained feature columns.
    feature_columns = temperature_bundle["feature_columns"]

    X = prepare_latest_input(history, feature_columns)

    # 4. Predict temperature, humidity and wind speed.
    temperature = float(
        temperature_bundle["model"].predict(X)[0]
    )

    humidity = float(
        humidity_bundle["model"].predict(
            prepare_latest_input(
                history,
                humidity_bundle["feature_columns"],
            )
        )[0]
    )

    wind_speed = float(
        wind_speed_bundle["model"].predict(
            prepare_latest_input(
                history,
                wind_speed_bundle["feature_columns"],
            )
        )[0]
    )

    # 5. Predict wind direction using sine and cosine outputs.
    wind_prediction = wind_direction_bundle["model"].predict(
        prepare_latest_input(
            history,
            wind_direction_bundle["feature_columns"],
        )
    )

    wind_prediction = np.asarray(wind_prediction).reshape(-1)

    wind_direction = float(
        np.degrees(
            np.arctan2(
                wind_prediction[0],
                wind_prediction[1],
            )
        ) % 360
    )

    # 6. Predict rainfall probability.
    rainfall_X = prepare_latest_input(
        history,
        rainfall_classifier_bundle["feature_columns"],
    )

    classifier = rainfall_classifier_bundle["model"]
    probabilities = classifier.predict_proba(rainfall_X)[0]

    classes = classifier.classes_
    rain_class_index = list(classes).index(1)

    rain_probability = float(
        probabilities[rain_class_index]
    )

    # 7. Predict rainfall amount.
    rainfall = 0.0

    threshold = rainfall_classifier_bundle["threshold"]

    if rain_probability >= threshold:
        rainfall_X = prepare_latest_input(
            history,
            rainfall_regressor_bundle["feature_columns"],
        )

        log_amount = rainfall_regressor_bundle["model"].predict(
            rainfall_X
        )[0]

        rainfall = max(0.0, float(np.expm1(log_amount)))

    # 8. Use persistence baselines for AQI and precipitation.
    latest = history.iloc[-1]

    aqi = float(latest["aqi"])
    precipitation = float(latest["precipitation"])

    # 9. Set the forecast time.
    latest_time = pd.Timestamp(latest["collected_at"])
    forecast_time = (
        latest_time + pd.Timedelta(hours=1)
    ).tz_convert(TIMEZONE)

    # 10. Build forecast output.
    forecast = {
        "city": str(latest["city"]),
        "forecast_time": forecast_time.isoformat(),
        "temperature": round(temperature, 2),
        "humidity": round(humidity, 2),
        "wind_speed": round(wind_speed, 2),
        "wind_direction": round(wind_direction, 2),
        "aqi": round(aqi, 2),
        "precipitation": round(precipitation, 3),
        "rain_probability": round(rain_probability, 4),
        "rain": round(rainfall, 3),
        "data_source": str(latest["data_source"]),
    }

    # 11. Evaluate configurable alert rules.
    forecast["alerts"] = evaluate_alerts(forecast)

    return forecast


if __name__ == "__main__":
    try:
        result = predict_next_hour()

        print("\nNext-Hour Forecast")
        print("------------------")

        for key, value in result.items():
            print(f"{key}: {value}")

    except Exception as error:
        print("Prediction failed:", error)
        raise
