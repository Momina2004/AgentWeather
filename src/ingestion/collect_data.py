
import pandas as pd
from datetime import datetime
from zoneinfo import ZoneInfo
from pathlib import Path

from config.settings import CITY, TIMEZONE
from src.ingestion.openweather import fetch_current_weather
from src.ingestion.aqicn import fetch_air_quality


def collect_all_data():
    """Collect and combine weather and air-quality data."""

    collected_at = datetime.now(ZoneInfo(TIMEZONE))

    weather_data = None
    air_quality_data = None

    # Fetch weather data
    try:
        weather_data = fetch_current_weather()
        print("Weather data collected successfully.")
    except Exception as error:
        print(f"Weather collection failed: {error}")

    # Fetch air-quality data
    try:
        air_quality_data = fetch_air_quality()
        print("Air-quality data collected successfully.")
    except Exception as error:
        print(f"Air-quality collection failed: {error}")

    # Combine both sources
    combined_data = {
        "city": CITY,
        "collected_at": collected_at.isoformat(),
    }

    if weather_data:
        combined_data.update({
            "temperature": weather_data.get("temperature"),
            "humidity": weather_data.get("humidity"),
            "precipitation": weather_data.get("precipitation"),
            "wind_speed": weather_data.get("wind_speed"),
            "wind_direction": weather_data.get("wind_direction"),
            "weather_description": weather_data.get("weather"),
        })

    if air_quality_data:
        combined_data.update({
            "aqi": air_quality_data.get("aqi"),
            "pm25": air_quality_data.get("pm25"),
            "pm10": air_quality_data.get("pm10"),
            "dominant_pollutant": air_quality_data.get(
                "dominant_pollutant"
            ),
            "aqi_last_updated": air_quality_data.get("last_updated"),
            "aqi_age_hours": air_quality_data.get("age_hours"),
            "aqi_is_fresh": air_quality_data.get("is_fresh"),
        })

    return combined_data


if __name__ == "__main__":
    result = collect_all_data()

    print("\nCombined Data:")
    for key, value in result.items():
        print(f"{key}: {value}")

    # Save the collected observation
    output_path = "data/raw/current_weather.csv"

    df = pd.DataFrame([result])

    if pd.io.common.file_exists(output_path):
        existing_df = pd.read_csv(output_path)

        # Preserve all columns from old and new observations
        all_columns = list(dict.fromkeys(
            list(existing_df.columns) + list(df.columns)
        ))

        existing_df = existing_df.reindex(columns=all_columns)
        df = df.reindex(columns=all_columns)

        df = pd.concat(
            [existing_df, df],
            ignore_index=True
        )

    Path(output_path).parent.mkdir(
        parents=True,
        exist_ok=True
    )

    df.to_csv(output_path, index=False)

    print(f"\nData saved to {output_path}")
