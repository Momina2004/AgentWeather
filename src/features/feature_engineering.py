
import pandas as pd
from pathlib import Path


DATA_PATH = "data/processed/combined_historical_data.csv"

TARGET_COLUMNS = [
    "aqi",
    "temperature",
    "precipitation",
    "humidity",
    "wind_speed",
    "wind_direction",
]

LAG_COLUMNS = TARGET_COLUMNS + ["pm25", "pm10"]


def load_historical_data():
    """Load the combined historical dataset."""

    df = pd.read_csv(DATA_PATH)

    df["collected_at"] = pd.to_datetime(
        df["collected_at"], utc=True
    )

    df = df.sort_values("collected_at").reset_index(drop=True)

    return df



def create_time_features(df):
    """Extract observation-time and next-hour forecast-time features."""

    import numpy as np

    df = df.copy()

    # Current observation time in Karachi.
    local_time = df["collected_at"].dt.tz_convert(
        "Asia/Karachi"
    )

    df["hour"] = local_time.dt.hour
    df["day_of_week"] = local_time.dt.day_of_week
    df["day_of_month"] = local_time.dt.day
    df["month"] = local_time.dt.month
    df["is_weekend"] = (
        df["day_of_week"] >= 5
    ).astype(int)

    # Cyclical encoding of observation time.
    df["hour_sin"] = np.sin(
        2 * np.pi * df["hour"] / 24
    )
    df["hour_cos"] = np.cos(
        2 * np.pi * df["hour"] / 24
    )
    df["month_sin"] = np.sin(
        2 * np.pi * df["month"] / 12
    )
    df["month_cos"] = np.cos(
        2 * np.pi * df["month"] / 12
    )

    # Next-hour forecast time.
    forecast_time = (
        df["collected_at"] + pd.Timedelta(hours=1)
    ).dt.tz_convert("Asia/Karachi")

    df["forecast_hour"] = forecast_time.dt.hour
    df["forecast_day_of_week"] = forecast_time.dt.day_of_week
    df["forecast_month"] = forecast_time.dt.month
    df["forecast_is_weekend"] = (
        df["forecast_day_of_week"] >= 5
    ).astype(int)

    # Cyclical encoding of forecast time.
    df["forecast_hour_sin"] = np.sin(
        2 * np.pi * df["forecast_hour"] / 24
    )
    df["forecast_hour_cos"] = np.cos(
        2 * np.pi * df["forecast_hour"] / 24
    )
    df["forecast_month_sin"] = np.sin(
        2 * np.pi * df["forecast_month"] / 12
    )
    df["forecast_month_cos"] = np.cos(
        2 * np.pi * df["forecast_month"] / 12
    )

    return df




def create_lag_features(df):
    """Create historical lag and rolling features."""

    import numpy as np

    df = df.copy()

    for column in LAG_COLUMNS:

        for lag in [1, 3, 6, 12, 24]:
            df[f"{column}_lag_{lag}"] = (
                df[column].shift(lag)
            )

        previous_values = df[column].shift(1)

        if column == "wind_direction":
            # Convert degrees into circular components.
            radians = np.deg2rad(previous_values)

            sin_values = np.sin(radians)
            cos_values = np.cos(radians)

            for window in [6, 12, 24]:
                sin_mean = sin_values.rolling(
                    window=window
                ).mean()

                cos_mean = cos_values.rolling(
                    window=window
                ).mean()

                df[
                    f"{column}_rolling_mean_{window}"
                ] = (
                    np.rad2deg(
                        np.arctan2(sin_mean, cos_mean)
                    ) % 360
                )

        else:
            for window in [6, 12, 24]:
                df[f"{column}_rolling_mean_{window}"] = (
                    previous_values.rolling(
                        window=window
                    ).mean()
                )

    return df



def create_target_columns(df):
    """Create next-hour forecasting targets."""

    df = df.copy()

    for column in TARGET_COLUMNS:
        df[f"target_{column}"] = df[column].shift(-1)

    return df


def create_features():
    """Run the complete feature engineering pipeline."""

    df = load_historical_data()

    df = create_time_features(df)
    df = create_lag_features(df)
    df = create_target_columns(df)

    # Remove rows without sufficient historical
    # information or a next-hour target.
    df = df.dropna().reset_index(drop=True)

    output_path = Path(
        "data/processed/modeling_dataset.csv"
    )

    output_path.parent.mkdir(
        parents=True, exist_ok=True
    )

    df.to_csv(output_path, index=False)

    print("\nFeature engineering completed!")
    print("Total observations:", len(df))
    print("Total columns:", len(df.columns))

    print("\nTarget columns:")

    for column in TARGET_COLUMNS:
        print(f"target_{column}")

    print("\nMissing values:", df.isnull().sum().sum())

    print("\nFirst five rows:")
    print(df.head())

    print(f"\nSaved to: {output_path}")

    return df


if __name__ == "__main__":
    create_features()