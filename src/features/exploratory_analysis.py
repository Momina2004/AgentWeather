
import pandas as pd
from pathlib import Path


def run_eda():
    """Perform initial exploratory data analysis."""

    file_path = Path(
        "data/processed/combined_historical_data.csv"
    )

    df = pd.read_csv(file_path)

    df["collected_at"] = pd.to_datetime(
        df["collected_at"], utc=True
    )

    numerical_columns = [
        "temperature",
        "humidity",
        "precipitation",
        "rain",
        "wind_speed",
        "wind_direction",
        "wind_gusts",
        "pm25",
        "pm10",
        "aqi",
        "aqi_pm25",
    ]

    print("\n========== DATASET OVERVIEW ==========")

    print("Shape:", df.shape)
    print("\nData types:")
    print(df.dtypes)

    print("\n========== STATISTICAL SUMMARY ==========")

    print(
        df[numerical_columns].describe().round(2)
    )

    print("\n========== DATA QUALITY ==========")

    print("Missing values:")
    print(df.isnull().sum())

    print(
        "\nDuplicate timestamps:",
        df["collected_at"].duplicated().sum()
    )

    # Check whether hourly observations are continuous
    time_difference = df["collected_at"].diff()

    gaps = df[
        time_difference > pd.Timedelta(hours=1)
    ]

    print("\nMissing hourly intervals:", len(gaps))

    print("\n========== MONTHLY AVERAGES ==========")

    df["month"] = df["collected_at"].dt.month

    print(
        df.groupby("month")[
            ["temperature", "humidity", "pm25", "aqi"]
        ].mean().round(2)
    )

    print("\n========== EXTREME VALUES ==========")

    for column in numerical_columns:
        print(
            f"{column}: "
            f"Minimum = {df[column].min()}, "
            f"Maximum = {df[column].max()}"
        )


if __name__ == "__main__":
    run_eda()
