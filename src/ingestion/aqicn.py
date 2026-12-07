
import requests
from datetime import datetime
from zoneinfo import ZoneInfo

from config.settings import AQICN_API_TOKEN, TIMEZONE


def fetch_air_quality():
    """Fetch current air quality data for Karachi."""

    if not AQICN_API_TOKEN:
        raise ValueError("AQICN token is missing. Check your .env file.")

    url = "https://api.waqi.info/feed/karachi/"

    params = {
        "token": AQICN_API_TOKEN
    }

    response = requests.get(url, params=params, timeout=20)
    response.raise_for_status()

    result = response.json()

    if result.get("status") != "ok":
        raise ValueError(f"AQICN API error: {result.get('data')}")

    data = result["data"]
    iaqi = data.get("iaqi", {})

    # Check the observation timestamp
    timestamp = data.get("time", {}).get("s")

    if not timestamp:
        raise ValueError(
            "AQICN response does not contain an update timestamp."
        )

    updated_at = datetime.strptime(
        timestamp, "%Y-%m-%d %H:%M:%S"
    ).replace(tzinfo=ZoneInfo(TIMEZONE))

    current_time = datetime.now(ZoneInfo(TIMEZONE))

    age_hours = (
        current_time - updated_at
    ).total_seconds() / 3600

    # Consider readings fresh if they are no more than 3 hours old
    is_fresh = 0 <= age_hours <= 3

    # Only use pollutant readings when the observation is fresh
    aqi = data.get("aqi") if is_fresh else None
    pm25 = iaqi.get("pm25", {}).get("v") if is_fresh else None
    pm10 = iaqi.get("pm10", {}).get("v") if is_fresh else None

    return {
        "city": data.get("city", {}).get("name"),
        "aqi": aqi,
        "dominant_pollutant": (
            data.get("dominentpol") if is_fresh else None
        ),
        "pm25": pm25,
        "pm10": pm10,
        "temperature": iaqi.get("t", {}).get("v"),
        "humidity": iaqi.get("h", {}).get("v"),
        "wind_speed": iaqi.get("w", {}).get("v"),
        "last_updated": timestamp,
        "age_hours": round(age_hours, 2),
        "is_fresh": is_fresh,
    }


if __name__ == "__main__":
    try:
        air_quality = fetch_air_quality()

        print("\nAQICN API connection successful!")

        for key, value in air_quality.items():
            print(f"{key}: {value}")

    except requests.exceptions.HTTPError as error:
        print("API request failed:", error)

    except requests.exceptions.RequestException as error:
        print("Network error:", error)

    except Exception as error:
        print("Error:", error)
