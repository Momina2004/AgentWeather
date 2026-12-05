
import pandas as pd
from pathlib import Path


def load_raw_data(file_path="data/raw/current_weather.csv"):
    """Load collected observations from CSV."""

    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(f"Data file not found: {file_path}")

    df = pd.read_csv(path)

    if df.empty:
        raise ValueError("The raw data file is empty.")

    return df


def clean_data(df):
    """Clean and prepare weather and air-quality observations."""

    df = df.copy()

    # Validate required columns
    required_columns = ["city", "collected_at"]
    missing_columns = [
        column for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    # Convert collection timestamp
    df["collected_at"] = pd.to_datetime(
        df["collected_at"], errors="coerce", utc=True
    )

    # Convert numeric columns
    numeric_columns = [
        "temperature",
        "humidity",
        "wind_speed",
        "aqi",
        "pm25",
        "pm10",
        "aqi_age_hours",
    ]

    for column in numeric_columns:
        if column in df.columns:
            df[column] = pd.to_numeric(
                df[column], errors="coerce"
            )

    # Remove rows without a valid collection timestamp
    df = df.dropna(subset=["collected_at"])

    # Remove duplicate collection timestamps
    df = df.drop_duplicates(subset=["city", "collected_at"])

    # Exclude stale or unverified AQI readings
    aqi_columns = ["aqi", "pm25", "pm10"]
    available_aqi_columns = [
        column for column in aqi_columns
        if column in df.columns
    ]

    if available_aqi_columns:
        if "aqi_is_fresh" in df.columns:
            fresh = (
                df["aqi_is_fresh"]
                .astype(str)
                .str.lower()
                .eq("true")
            )
        else:
            fresh = pd.Series(False, index=df.index)

        df.loc[~fresh, available_aqi_columns] = pd.NA

    # Validate basic physical ranges
    if "humidity" in df.columns:
        df.loc[
            ~df["humidity"].between(0, 100),
            "humidity"
        ] = pd.NA

    if "aqi" in df.columns:
        df.loc[df["aqi"] < 0, "aqi"] = pd.NA

    if "wind_speed" in df.columns:
        df.loc[df["wind_speed"] < 0, "wind_speed"] = pd.NA

    return df


def save_processed_data(df, file_path="data/processed/cleaned_weather.csv"):
    """Save cleaned observations."""

    path = Path(file_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    df.to_csv(path, index=False)

    print(f"Processed data saved to: {path}")


def run_preprocessing():
    """Run the complete preprocessing process."""

    raw_df = load_raw_data()

    print(f"Raw observations: {len(raw_df)}")

    cleaned_df = clean_data(raw_df)

    print(f"Cleaned observations: {len(cleaned_df)}")

    save_processed_data(cleaned_df)

    print("\nPreprocessing completed!")

    print("\nMissing values:")
    print(cleaned_df.isnull().sum())

    return cleaned_df


if __name__ == "__main__":
    run_preprocessing()
