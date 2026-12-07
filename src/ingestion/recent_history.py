import requests
import pandas as pd

from config.settings import CITY, LATITUDE, LONGITUDE


WEATHER_URL = "https://api.open-meteo.com/v1/forecast"
AIR_QUALITY_URL = "https://air-quality-api.open-meteo.com/v1/air-quality"


def fetch_recent_history(past_days=2):
    """Fetch recent hourly weather and CAMS air-quality history."""

    common_params = {
        "latitude": LATITUDE,
        "longitude": LONGITUDE,
        "past_days": past_days,
        "forecast_days": 1,
        "timezone": "UTC",
    }

    weather_params = {
        **common_params,
        "hourly": (
            "temperature_2m,"
            "relative_humidity_2m,"
            "precipitation,"
            "rain,"
            "wind_speed_10m,"
            "wind_direction_10m,"
            "wind_gusts_10m"
        ),
        "wind_speed_unit": "ms",
    }

    air_quality_params = {
        **common_params,
        "hourly": "pm2_5,pm10,us_aqi,us_aqi_pm2_5",
        "domains": "cams_global",
    }

    weather_response = requests.get(
        WEATHER_URL,
        params=weather_params,
        timeout=30,
    )
    weather_response.raise_for_status()

    air_response = requests.get(
        AIR_QUALITY_URL,
        params=air_quality_params,
        timeout=30,
    )
    air_response.raise_for_status()

    weather = pd.DataFrame(
        weather_response.json()["hourly"]
    )

    air_quality = pd.DataFrame(
        air_response.json()["hourly"]
    )

    weather = weather.rename(columns={
        "temperature_2m": "temperature",
        "relative_humidity_2m": "humidity",
        "wind_speed_10m": "wind_speed",
        "wind_direction_10m": "wind_direction",
        "wind_gusts_10m": "wind_gusts",
    })

    air_quality = air_quality.rename(columns={
        "pm2_5": "pm25",
        "us_aqi": "aqi",
        "us_aqi_pm2_5": "aqi_pm25",
    })

    history = weather.merge(
        air_quality,
        on="time",
        how="inner",
        validate="one_to_one",
    )

    history["collected_at"] = pd.to_datetime(
        history.pop("time"),
        utc=True,
    )

    history = history.sort_values(
        "collected_at"
    ).reset_index(drop=True)

    # Exclude the current incomplete hour and future forecast hours.
    latest_completed_hour = pd.Timestamp.now(
        tz="UTC"
    ).floor("h")

    history = history[
        history["collected_at"] <= latest_completed_hour
    ].copy()

    history.insert(0, "city", CITY)
    history["data_source"] = (
        "Open-Meteo Forecast + CAMS Global (modelled)"
    )

    expected_columns = [
        "city",
        "collected_at",
        "temperature",
        "humidity",
        "precipitation",
        "rain",
        "wind_speed",
        "wind_direction",
        "wind_gusts",
        "pm25",
        "pm10",
        "aqi",
        "aqi_pm25",
        "data_source",
    ]

    history = history[expected_columns]

    if len(history) < 25:
        raise ValueError(
            f"Insufficient hourly history: {len(history)} records."
        )

    differences = history["collected_at"].diff().dropna()

    if not differences.eq(pd.Timedelta(hours=1)).all():
        raise ValueError(
            "Recent history contains missing or discontinuous hours."
        )

    print("Recent history collected successfully.")
    print("Observations:", len(history))
    print("First hour:", history["collected_at"].iloc[0])
    print("Last hour:", history["collected_at"].iloc[-1])

    return history


if __name__ == "__main__":
    try:
        df = fetch_recent_history()
        print("\nData preview:")
        print(df.tail().to_string(index=False))
    except Exception as error:
        print("Recent history collection failed:", error)
