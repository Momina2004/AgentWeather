
import pandas as pd
import pytest

from src.ingestion import historical_weather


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
