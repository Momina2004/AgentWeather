
import requests
import pandas as pd
from pathlib import Path

from config.settings import LATITUDE, LONGITUDE, CITY


def fetch_historical_weather():
    """Download two years of hourly historical weather data."""

    url = "https://archive-api.open-meteo.com/v1/archive"

    params = {
        "latitude": LATITUDE,
        "longitude": LONGITUDE,
        "start_date": "2024-01-01",
        "end_date": "2025-12-31",
        "hourly": (
            "temperature_2m,"
            "relative_humidity_2m,"
            "precipitation,"
            "rain,"
            "wind_speed_10m,"
            "wind_direction_10m,"
            "wind_gusts_10m"
        ),
        "timezone": "UTC",
        "wind_speed_unit": "ms",
    }

    print("Downloading historical weather data...")

    response = requests.get(url, params=params, timeout=60)
    response.raise_for_status()

    data = response.json()

    if "hourly" not in data:
        raise ValueError("No hourly data returned by the API.")

    df = pd.DataFrame(data["hourly"])

    df = df.rename(columns={
        "time": "collected_at",
        "temperature_2m": "temperature",
        "relative_humidity_2m": "humidity",
        "wind_speed_10m": "wind_speed",
        "wind_direction_10m": "wind_direction",
        "wind_gusts_10m": "wind_gusts",
    })

    df.insert(0, "city", CITY)

    df["collected_at"] = pd.to_datetime(
        df["collected_at"], utc=True
    )

    output_path = Path("data/raw/historical_weather.csv")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    df.to_csv(output_path, index=False)

    print("\nHistorical weather data downloaded!")
    print(f"Total observations: {len(df)}")
    print(f"Date range: {df['collected_at'].min()} to {df['collected_at'].max()}")
    print(f"Columns: {df.columns.tolist()}")
    print(f"\nSaved to: {output_path}")

    print("\nFirst five rows:")
    print(df.head())

    return df


if __name__ == "__main__":
    fetch_historical_weather()
