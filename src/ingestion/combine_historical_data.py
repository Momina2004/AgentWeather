
import pandas as pd
from pathlib import Path


def combine_datasets():
    """Combine hourly weather and air-quality datasets."""

    weather_path = Path("data/raw/historical_weather.csv")
    air_quality_path = Path("data/raw/historical_air_quality.csv")

    if not weather_path.exists():
        raise FileNotFoundError("Historical weather file not found.")

    if not air_quality_path.exists():
        raise FileNotFoundError("Historical air-quality file not found.")

    weather_df = pd.read_csv(weather_path)
    air_quality_df = pd.read_csv(air_quality_path)

    # Convert timestamps to a consistent format
    weather_df["collected_at"] = pd.to_datetime(
        weather_df["collected_at"], utc=True
    )

    air_quality_df["collected_at"] = pd.to_datetime(
        air_quality_df["collected_at"], utc=True
    )

    # Check for duplicate timestamps
    print("Weather duplicates:", weather_df["collected_at"].duplicated().sum())
    print("Air-quality duplicates:", air_quality_df["collected_at"].duplicated().sum())

    # Merge using matching hourly timestamps
    combined_df = pd.merge(
        weather_df,
        air_quality_df,
        on=["city", "collected_at"],
        how="inner",
        suffixes=("_weather", "_air_quality"),
        validate="one_to_one",
    )

    # Save combined dataset
    output_path = Path("data/processed/combined_historical_data.csv")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    combined_df.to_csv(output_path, index=False)

    print("\nDataset combination completed!")
    print("Total observations:", len(combined_df))
    print("Total columns:", len(combined_df.columns))

    print("\nDate range:")
    print(combined_df["collected_at"].min())
    print(combined_df["collected_at"].max())

    print("\nMissing values:")
    print(combined_df.isnull().sum())

    print("\nAvailable columns:")
    print(combined_df.columns.tolist())

    print("\nFirst five rows:")
    print(combined_df.head())

    print(f"\nSaved to: {output_path}")

    return combined_df


if __name__ == "__main__":
    combine_datasets()

