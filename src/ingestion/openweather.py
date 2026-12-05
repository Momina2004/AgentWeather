
import requests

from config.settings import (
    OPENWEATHER_API_KEY,
    LATITUDE,
    LONGITUDE,
)


def fetch_current_weather():
    """Fetch current weather data for Karachi."""

    if not OPENWEATHER_API_KEY:
        raise ValueError("OpenWeather API key is missing. Check your .env file.")

    url = "https://api.openweathermap.org/data/2.5/weather"

    params = {
        "lat": LATITUDE,
        "lon": LONGITUDE,
        "appid": OPENWEATHER_API_KEY,
        "units": "metric",
    }

    response = requests.get(url, params=params, timeout=20)
    response.raise_for_status()

    data = response.json()

    return {
        "city": data["name"],
        "temperature": data["main"]["temp"],
        "humidity": data["main"]["humidity"],
        "weather": data["weather"][0]["description"],
        "wind_speed": data["wind"]["speed"],
    }


if __name__ == "__main__":
    try:
        weather = fetch_current_weather()

        print("\nOpenWeather API connection successful!")
        for key, value in weather.items():
            print(f"{key}: {value}")

    except requests.exceptions.HTTPError as error:
        print("API request failed:", error)
        print("Check whether your API key is active.")
    except Exception as error:
        print("Error:", error)
