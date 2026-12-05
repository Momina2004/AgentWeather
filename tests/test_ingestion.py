
import pandas as pd
import pytest
from datetime import datetime
from zoneinfo import ZoneInfo

from src.ingestion import (
    historical_weather,
    openweather,
    aqicn,
    collect_data,
)


class MockResponse:
    def raise_for_status(self):
        pass

    def json(self):
        return {
            "hourly": {
                "time": [
                    "2024-01-01T00:00",
                    "2024-01-01T01:00",
                ],
                "temperature_2m": [25.0, 26.0],
                "relative_humidity_2m": [60, 65],
                "precipitation": [0.0, 0.2],
                "rain": [0.0, 0.2],
                "wind_speed_10m": [3.0, 4.0],
                "wind_direction_10m": [90, 180],
                "wind_gusts_10m": [5.0, 6.0],
            }
        }


# Historical weather tests

def test_fetch_historical_weather(monkeypatch, tmp_path):
    monkeypatch.setattr(
        historical_weather.requests,
        "get",
        lambda *args, **kwargs: MockResponse(),
    )

    monkeypatch.chdir(tmp_path)

    result = historical_weather.fetch_historical_weather()

    assert len(result) == 2
    assert "city" in result.columns
    assert "collected_at" in result.columns
    assert "temperature" in result.columns
    assert "humidity" in result.columns
    assert "wind_speed" in result.columns
    assert "wind_direction" in result.columns

    assert result.loc[0, "temperature"] == 25.0
    assert result.loc[1, "humidity"] == 65

    assert result["collected_at"].dt.tz is not None

    assert (tmp_path / "data/raw/historical_weather.csv").exists()


def test_fetch_historical_weather_missing_hourly_data(monkeypatch):
    class EmptyResponse:
        def raise_for_status(self):
            pass

        def json(self):
            return {}

    monkeypatch.setattr(
        historical_weather.requests,
        "get",
        lambda *args, **kwargs: EmptyResponse(),
    )

    with pytest.raises(ValueError, match="No hourly data returned"):
        historical_weather.fetch_historical_weather()


def test_fetch_historical_weather_api_error(monkeypatch):
    def raise_error(*args, **kwargs):
        raise historical_weather.requests.RequestException("API unavailable")

    monkeypatch.setattr(
        historical_weather.requests,
        "get",
        raise_error,
    )

    with pytest.raises(historical_weather.requests.RequestException):
        historical_weather.fetch_historical_weather()


# OpenWeather tests

def test_fetch_current_weather(monkeypatch):
    class WeatherResponse:
        def raise_for_status(self):
            pass

        def json(self):
            return {
                "name": "Karachi",
                "main": {
                    "temp": 29.07,
                    "humidity": 54,
                },
                "weather": [
                    {"description": "haze"}
                ],
                "wind": {
                    "speed": 8.75,
                },
            }

    monkeypatch.setattr(openweather, "OPENWEATHER_API_KEY", "test_key")

    monkeypatch.setattr(
        openweather.requests,
        "get",
        lambda *args, **kwargs: WeatherResponse(),
    )

    result = openweather.fetch_current_weather()

    assert result["city"] == "Karachi"
    assert result["temperature"] == 29.07
    assert result["humidity"] == 54
    assert result["weather"] == "haze"
    assert result["wind_speed"] == 8.75


def test_fetch_current_weather_missing_api_key(monkeypatch):
    monkeypatch.setattr(openweather, "OPENWEATHER_API_KEY", None)

    with pytest.raises(ValueError):
        openweather.fetch_current_weather()


# AQICN tests

def test_fetch_air_quality(monkeypatch):
    current_time = datetime.now(
        ZoneInfo(aqicn.TIMEZONE)
    )

    timestamp = current_time.strftime("%Y-%m-%d %H:%M:%S")

    class AirQualityResponse:
        def raise_for_status(self):
            pass

        def json(self):
            return {
                "status": "ok",
                "data": {
                    "city": {
                        "name": "Karachi",
                    },
                    "aqi": 85,
                    "dominentpol": "pm25",
                    "time": {
                        "s": timestamp,
                    },
                    "iaqi": {
                        "pm25": {"v": 85},
                        "pm10": {"v": 40},
                        "t": {"v": 29},
                        "h": {"v": 54},
                        "w": {"v": 8.75},
                    },
                },
            }

    monkeypatch.setattr(aqicn, "AQICN_API_TOKEN", "test_token")

    monkeypatch.setattr(
        aqicn.requests,
        "get",
        lambda *args, **kwargs: AirQualityResponse(),
    )

    result = aqicn.fetch_air_quality()

    assert result["city"] == "Karachi"
    assert result["aqi"] == 85
    assert result["pm25"] == 85
    assert result["pm10"] == 40
    assert result["dominant_pollutant"] == "pm25"
    assert result["temperature"] == 29
    assert result["humidity"] == 54
    assert result["wind_speed"] == 8.75
    assert result["is_fresh"] is True


def test_fetch_air_quality_missing_api_token(monkeypatch):
    monkeypatch.setattr(aqicn, "AQICN_API_TOKEN", None)

    with pytest.raises(ValueError):
        aqicn.fetch_air_quality()


def test_fetch_air_quality_api_error(monkeypatch):
    class ErrorResponse:
        def raise_for_status(self):
            pass

        def json(self):
            return {
                "status": "error",
            }

    monkeypatch.setattr(aqicn, "AQICN_API_TOKEN", "test_token")

    monkeypatch.setattr(
        aqicn.requests,
        "get",
        lambda *args, **kwargs: ErrorResponse(),
    )

    with pytest.raises(ValueError):
        aqicn.fetch_air_quality()


def test_fetch_air_quality_missing_timestamp(monkeypatch):
    class MissingTimestampResponse:
        def raise_for_status(self):
            pass

        def json(self):
            return {
                "status": "ok",
                "data": {
                    "city": {"name": "Karachi"},
                    "time": {},
                    "iaqi": {},
                },
            }

    monkeypatch.setattr(aqicn, "AQICN_API_TOKEN", "test_token")

    monkeypatch.setattr(
        aqicn.requests,
        "get",
        lambda *args, **kwargs: MissingTimestampResponse(),
    )

    with pytest.raises(ValueError, match="update timestamp"):
        aqicn.fetch_air_quality()

def test_collect_all_data(monkeypatch):
    monkeypatch.setattr(
        collect_data,
        "fetch_current_weather",
        lambda: {
            "temperature": 29.0,
            "humidity": 54,
            "wind_speed": 8.5,
            "weather": "clear sky",
        },
    )

    monkeypatch.setattr(
        collect_data,
        "fetch_air_quality",
        lambda: {
            "aqi": 85,
            "pm25": 55,
            "pm10": 40,
            "dominant_pollutant": "pm25",
            "last_updated": "2026-12-05 15:00:00",
            "age_hours": 1.0,
            "is_fresh": True,
        },
    )

    result = collect_data.collect_all_data()

    assert result["city"] == "Karachi"
    assert result["temperature"] == 29.0
    assert result["humidity"] == 54
    assert result["aqi"] == 85
    assert result["pm25"] == 55
    assert result["aqi_is_fresh"] is True
    assert "collected_at" in result

def test_collect_all_data_when_weather_fails(monkeypatch):
    def mock_weather_failure():
        raise Exception("Weather API unavailable")

    monkeypatch.setattr(
        collect_data,
        "fetch_current_weather",
        mock_weather_failure,
    )

    monkeypatch.setattr(
        collect_data,
        "fetch_air_quality",
        lambda: {
            "aqi": 85,
            "pm25": 55,
            "pm10": 40,
            "dominant_pollutant": "pm25",
            "last_updated": "2026-12-05 15:00:00",
            "age_hours": 1.0,
            "is_fresh": True,
        },
    )

    result = collect_data.collect_all_data()

    assert result["aqi"] == 85
    assert result["pm25"] == 55
    assert result["aqi_is_fresh"] is True
    assert "temperature" not in result

def test_collect_all_data_when_aqi_fails(monkeypatch):
    monkeypatch.setattr(
        collect_data,
        "fetch_current_weather",
        lambda: {
            "temperature": 29.0,
            "humidity": 54,
            "wind_speed": 8.5,
            "weather": "clear sky",
        },
    )

    def mock_aqi_failure():
        raise Exception("AQI API unavailable")

    monkeypatch.setattr(
        collect_data,
        "fetch_air_quality",
        mock_aqi_failure,
    )

    result = collect_data.collect_all_data()

    assert result["temperature"] == 29.0
    assert result["humidity"] == 54
    assert result["wind_speed"] == 8.5
    assert "aqi" not in result