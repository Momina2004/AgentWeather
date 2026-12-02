
import requests
import pandas as pd
from pathlib import Path

from config.settings import LATITUDE, LONGITUDE, CITY


def fetch_year(year):
    """Fetch one year of historical air-quality data."""

    url = "https://air-quality-api.open-meteo.com/v1/air-quality"

    params = {
        "latitude": LATITUDE,
        "longitude": LONGITUDE,
        "start_date": f"{year}-01-01",
        "end_date": f"{year}-12-31",
        "hourly": "pm2_5,pm10,us_aqi,us_aqi_pm2_5",
        "domains": "cams_global",
        "timezone": "UTC",
    }

    print(f"Downloading air-quality data for {year}...")

    response = requests.get(url, params=params, timeout=120)
    response.raise_for_status()

    data = response.json()

    if "hourly" not in data:
        raise ValueError(f"No hourly data returned for {year}.")

    df = pd.DataFrame(data["hourly"])

    df = df.rename(columns={
        "time": "collected_at",
        "pm2_5": "pm25",
        "us_aqi": "aqi",
        "us_aqi_pm2_5": "aqi_pm25",
    })

    df.insert(0, "city", CITY)

    df["collected_at"] = pd.to_datetime(
        df["collected_at"], utc=True
    )

    df["data_source"] = "Open-Meteo CAMS Global (modelled)"

    print(f"Received {len(df)} records for {year}.")

    return df


def fetch_historical_air_quality():
    """Download and combine 2024 and 2025 air-quality data."""

    yearly_data = []

    for year in [2024, 2025]:
        yearly_data.append(fetch_year(year))

    df = pd.concat(yearly_data, ignore_index=True)

    output_path = Path("data/raw/historical_air_quality.csv")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    df.to_csv(output_path, index=False)

    print("\nHistorical air-quality download completed!")
    print(f"Total records: {len(df)}")
    print(f"Date range: {df['collected_at'].min()} to {df['collected_at'].max()}")
    print(f"\nMissing values:\n{df.isnull().sum()}")
    print(f"\nFirst five rows:\n{df.head()}")

    print(f"\nSaved to: {output_path}")

    return df


if __name__ == "__main__":
    fetch_historical_air_quality()
