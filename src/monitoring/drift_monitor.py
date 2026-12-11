
"""Detect data drift in recent weather and air-quality observations."""

import pandas as pd
from scipy.stats import ks_2samp


def benjamini_hochberg(p_values, alpha=0.05):
    """Apply Benjamini-Hochberg false discovery rate correction."""

    p_values = list(p_values)
    count = len(p_values)

    if count == 0:
        return [], []

    sorted_indices = sorted(
        range(count),
        key=lambda index: p_values[index],
    )

    adjusted = [0.0] * count
    running_minimum = 1.0

    for rank_index in range(count - 1, -1, -1):
        original_index = sorted_indices[rank_index]
        rank = rank_index + 1

        corrected = (
            p_values[original_index] * count / rank
        )

        running_minimum = min(running_minimum, corrected)
        adjusted[original_index] = min(running_minimum, 1.0)

    rejected = [
        value <= alpha for value in adjusted
    ]

    return rejected, adjusted


from src.ingestion.recent_history import fetch_recent_history


REFERENCE_DATA_PATH = "data/processed/train.csv"

MONITORED_COLUMNS = [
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

SIGNIFICANCE_LEVEL = 0.05


def detect_drift(reference_data, current_data):
    """Compare reference and current distributions using KS tests."""

    results = []

    for column in MONITORED_COLUMNS:
        reference_values = (
            pd.to_numeric(reference_data[column], errors="coerce")
            .dropna()
        )
        current_values = (
            pd.to_numeric(current_data[column], errors="coerce")
            .dropna()
        )

        if reference_values.empty or current_values.empty:
            results.append({
                "feature": column,
                "ks_statistic": None,
                "p_value": None,
                "adjusted_p_value": None,
                "drift_detected": None,
                "status": "Insufficient data",
            })
            continue

        statistic, p_value = ks_2samp(
            reference_values,
            current_values,
        )

        results.append({
            "feature": column,
            "ks_statistic": float(statistic),
            "p_value": float(p_value),
            "adjusted_p_value": None,
            "drift_detected": None,
            "status": "Pending correction",
        })

    valid_indices = [
        index
        for index, result in enumerate(results)
        if result["p_value"] is not None
    ]

    if valid_indices:
        p_values = [
            results[index]["p_value"]
            for index in valid_indices
        ]
        
        rejected, adjusted_p_values = benjamini_hochberg(
            p_values,
            alpha=SIGNIFICANCE_LEVEL,
            )

        for index, adjusted_p, is_drift in zip(
            valid_indices,
            adjusted_p_values,
            rejected,
        ):
            results[index]["adjusted_p_value"] = float(adjusted_p)
            results[index]["drift_detected"] = bool(is_drift)
            results[index]["status"] = (
                "Drift detected" if is_drift else "No drift"
            )

    report = pd.DataFrame(results)

    for column in ["ks_statistic", "p_value", "adjusted_p_value"]:
        report[column] = report[column].round(6)

    return report


def run_drift_monitor():
    """Load reference and recent data, then detect drift."""

    print("\nStarting AgentWeather drift monitoring...")
    print("-" * 55)

    reference_data = pd.read_csv(REFERENCE_DATA_PATH)
    current_data = fetch_recent_history()

    missing_columns = [
        column for column in MONITORED_COLUMNS
        if column not in reference_data.columns
        or column not in current_data.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing monitored columns: {missing_columns}"
        )

    results = detect_drift(reference_data, current_data)

    print("\nDATA DRIFT REPORT")
    print("-" * 75)
    print(results.to_string(index=False))

    drifted_features = results[
        results["drift_detected"] == True
    ]["feature"].tolist()

    insufficient_features = results[
        results["status"] == "Insufficient data"
    ]["feature"].tolist()

    print("\nSUMMARY")
    print("-" * 55)
    print("Features monitored:", len(MONITORED_COLUMNS))
    print("Features with detected drift:", len(drifted_features))
    print("Features with insufficient data:", len(insufficient_features))

    if drifted_features:
        print("Drift detected in:", ", ".join(drifted_features))
    else:
        print("No statistically significant drift detected.")

    print("\nDrift monitoring completed.")

    return results


if __name__ == "__main__":
    run_drift_monitor()
