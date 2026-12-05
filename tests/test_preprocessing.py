
import pandas as pd
import pytest

from src.features.preprocessing import (
    load_raw_data,
    clean_data,
    save_processed_data,
)


def test_load_raw_data_missing_file():
    with pytest.raises(FileNotFoundError):
        load_raw_data("missing_file.csv")


def test_clean_data_removes_duplicates_and_converts_timezone():
    df = pd.DataFrame({
        "city": ["Karachi", "Karachi"],
        "collected_at": [
            "2026-12-05T16:00:00+05:00",
            "2026-12-05T16:00:00+05:00",
        ],
        "humidity": [54, 54],
    })

    cleaned = clean_data(df)

    assert len(cleaned) == 1
    assert cleaned["collected_at"].dt.tz is not None
    assert str(cleaned["collected_at"].dt.tz) == "UTC"


def test_clean_data_removes_stale_aqi():
    df = pd.DataFrame({
        "city": ["Karachi"],
        "collected_at": ["2026-12-05T16:00:00+05:00"],
        "aqi": [161],
        "pm25": [161],
        "pm10": [50],
        "aqi_is_fresh": [False],
    })

    cleaned = clean_data(df)

    assert pd.isna(cleaned.loc[0, "aqi"])
    assert pd.isna(cleaned.loc[0, "pm25"])
    assert pd.isna(cleaned.loc[0, "pm10"])


def test_clean_data_invalid_measurements():
    df = pd.DataFrame({
        "city": ["Karachi"],
        "collected_at": ["2026-12-05T16:00:00+05:00"],
        "humidity": [120],
        "wind_speed": [-5],
        "aqi": [-10],
    })

    cleaned = clean_data(df)

    assert pd.isna(cleaned.loc[0, "humidity"])
    assert pd.isna(cleaned.loc[0, "wind_speed"])
    assert pd.isna(cleaned.loc[0, "aqi"])


def test_save_processed_data(tmp_path):
    df = pd.DataFrame({"city": ["Karachi"]})
    output = tmp_path / "processed" / "cleaned.csv"

    save_processed_data(df, output)

    assert output.exists()
    assert pd.read_csv(output).equals(df)


def test_clean_data_missing_required_columns():
    df = pd.DataFrame({
        "temperature": [29.0],
    })

    with pytest.raises(ValueError, match="Missing required columns"):
        clean_data(df)


def test_clean_data_missing_aqi_freshness():
    df = pd.DataFrame({
        "city": ["Karachi"],
        "collected_at": ["2026-12-05T16:00:00+05:00"],
        "aqi": [85],
        "pm25": [55],
        "pm10": [40],
    })

    cleaned = clean_data(df)

    assert pd.isna(cleaned.loc[0, "aqi"])
    assert pd.isna(cleaned.loc[0, "pm25"])
    assert pd.isna(cleaned.loc[0, "pm10"])

