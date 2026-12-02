
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path


def create_visualizations():
    """Generate visualizations for historical weather data."""

    df = pd.read_csv(
        "data/processed/combined_historical_data.csv"
    )

    df["collected_at"] = pd.to_datetime(
        df["collected_at"], utc=True
    )

    # Use daily averages for clearer trend plots
    df["date"] = df["collected_at"].dt.date

    daily = df.groupby("date").agg({
        "temperature": "mean",
        "aqi": "mean",
    })

    output_dir = Path("reports/eda")
    output_dir.mkdir(parents=True, exist_ok=True)

    sns.set_theme(style="whitegrid")

    # 1. Temperature and AQI trends
    fig, axes = plt.subplots(2, 1, figsize=(14, 9))

    axes[0].plot(daily.index, daily["temperature"])
    axes[0].set_title("Daily Average Temperature")
    axes[0].set_ylabel("Temperature (°C)")

    axes[1].plot(daily.index, daily["aqi"])
    axes[1].set_title("Daily Average AQI")
    axes[1].set_ylabel("US AQI")

    plt.tight_layout()
    plt.savefig(output_dir / "weather_aqi_trends.png")
    plt.close()

    # 2. Variable distributions
    columns = ["temperature", "humidity", "pm25", "pm10"]

    fig, axes = plt.subplots(2, 2, figsize=(12, 9))

    for column, ax in zip(columns, axes.flatten()):
        sns.histplot(
            df[column],
            kde=True,
            ax=ax
        )
        ax.set_title(f"Distribution of {column}")

    plt.tight_layout()
    plt.savefig(output_dir / "variable_distributions.png")
    plt.close()

    # 3. Correlation heatmap
    numeric_df = df.select_dtypes(include="number")

    plt.figure(figsize=(12, 9))

    sns.heatmap(
        numeric_df.corr(),
        annot=True,
        cmap="coolwarm",
        fmt=".2f"
    )

    plt.title("Correlation Between Numerical Variables")
    plt.tight_layout()
    plt.savefig(output_dir / "correlation_heatmap.png")
    plt.close()

    # 4. Monthly averages
    df["month"] = df["collected_at"].dt.month

    monthly = df.groupby("month").agg({
        "temperature": "mean",
        "aqi": "mean",
    })

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    monthly["temperature"].plot(
        kind="bar", ax=axes[0], title="Monthly Average Temperature"
    )

    monthly["aqi"].plot(
        kind="bar", ax=axes[1], title="Monthly Average AQI"
    )

    axes[0].set_ylabel("Temperature (°C)")
    axes[1].set_ylabel("US AQI")

    plt.tight_layout()
    plt.savefig(output_dir / "monthly_averages.png")
    plt.close()

    print("Visualizations generated successfully!")

    print("\nSaved plots:")
    for file in output_dir.glob("*.png"):
        print(file)


if __name__ == "__main__":
    create_visualizations()
