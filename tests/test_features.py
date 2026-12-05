
import numpy as np
import pandas as pd

from src.features.feature_engineering import (
    create_time_features,
    create_lag_features,
    create_target_columns,
)


def sample_data(rows=30):
    """Create sample hourly weather data for testing."""

    timestamps = pd.date_range(
        start="2024-01-01",
        periods=rows,
        freq="h",
        tz="UTC",
    )

    return pd.DataFrame({
        "collected_at": timestamps,
        "aqi": np.arange(rows, dtype=float),
        "temperature": np.arange(rows, dtype=float) + 15,
        "precipitation": np.zeros(rows),
        "humidity": np.full(rows, 60.0),
        "wind_speed": np.full(rows, 3.0),
        "wind_direction": np.full(rows, 90.0),
        "pm25": np.full(rows, 20.0),
        "pm10": np.full(rows, 30.0),
    })


def test_create_time_features():
    df = sample_data()

    result = create_time_features(df)

    expected_columns = [
        "hour",
        "day_of_week",
        "month",
        "hour_sin",
        "hour_cos",
        "forecast_hour",
        "forecast_hour_sin",
        "forecast_hour_cos",
    ]

    for column in expected_columns:
        assert column in result.columns

    assert result.loc[0, "hour"] == 5
    assert result.loc[0, "forecast_hour"] == 6


def test_create_lag_features():
    df = sample_data()

    result = create_lag_features(df)

    assert "temperature_lag_1" in result.columns
    assert "temperature_lag_24" in result.columns
    assert "temperature_rolling_mean_6" in result.columns

    assert pd.isna(result.loc[0, "temperature_lag_1"])
    assert result.loc[1, "temperature_lag_1"] == 15


def test_wind_direction_rolling_features():
    df = sample_data()

    result = create_lag_features(df)

    assert "wind_direction_rolling_mean_6" in result.columns

    # A constant 90-degree wind direction should remain 90 degrees.
    assert np.isclose(
        result.loc[6, "wind_direction_rolling_mean_6"],
        90.0,
    )


def test_create_target_columns():
    df = sample_data()

    result = create_target_columns(df)

    assert "target_aqi" in result.columns
    assert "target_temperature" in result.columns

    assert result.loc[0, "target_aqi"] == 1
    assert result.loc[0, "target_temperature"] == 16

    # Last row has no next-hour target.
    assert pd.isna(result.iloc[-1]["target_aqi"])


def test_original_dataframe_is_not_modified():
    df = sample_data()
    original_columns = df.columns.tolist()

    create_time_features(df)
    create_lag_features(df)
    create_target_columns(df)

    assert df.columns.tolist() == original_columns
