
import requests
import pandas as pd
from pathlib import Path

from config.settings import LATITUDE, LONGITUDE, CITY


def fetch_supplementary_data():
    """Fetch historical UV index and precipitation probability."""

    url = "https://historical-forecast-api.open-meteo.com/v1/forecast"

    params = {
        "latitude": LATITUDE,
        "longitude": LONGITUDE,
        "start_date": "2024-01-01",
        "end_date": "2025-12-31",
        "hourly": "uv_index,precipitation_probability",
        "timezone": "UTC",
    }

    print("Downloading historical UV and precipitation probability...")

    response = requests.get(url, params=params, timeout=120)
    response.raise_for_status()

    data = response.json()

    if "hourly" not in data:
        raise ValueError("No hourly data returned.")

    df = pd.DataFrame(data["hourly"])

    df = df.rename(columns={
        "time": "collected_at",
    })

    df.insert(0, "city", CITY)

    df["collected_at"] = pd.to_datetime(
        df["collected_at"], utc=True
    )

    output_path = Path(
        "data/raw/historical_supplementary.csv"
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)

    print("\nDownload completed!")
    print("Total records:", len(df))
    print("\nMissing values:")
    print(df.isnull().sum())
    print("\nFirst five rows:")
    print(df.head())
    print(f"\nSaved to: {output_path}")

    return df


if __name__ == "__main__":
    fetch_supplementary_data()
