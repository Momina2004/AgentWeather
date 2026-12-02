
import pandas as pd
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

DATASETS = {
    "validation": "data/processed/validation.csv",
    "test": "data/processed/test.csv",
}

TARGET_COLUMNS = [
    "aqi",
    "temperature",
    "precipitation",
    "humidity",
    "wind_speed",
    "wind_direction",
]


def calculate_wind_direction_mae(actual, predicted):
    """Calculate circular angular error in degrees."""

    difference = np.abs(actual - predicted)

    circular_difference = np.minimum(
        difference, 360 - difference
    )

    return circular_difference.mean()


def evaluate_baseline(dataset_name, file_path):
    df = pd.read_csv(file_path)

    results = []

    for column in TARGET_COLUMNS:
        actual = df[f"target_{column}"]
        predicted = df[column]

        if column == "wind_direction":
            mae = calculate_wind_direction_mae(
                actual, predicted
            )
            results.append({
                "target": column,
                "MAE": mae,
                "RMSE": np.nan,
                "R2": np.nan,
            })
        else:
            mae = mean_absolute_error(actual, predicted)
            rmse = np.sqrt(
                mean_squared_error(actual, predicted)
            )
            r2 = r2_score(actual, predicted)

            results.append({
                "target": column,
                "MAE": mae,
                "RMSE": rmse,
                "R2": r2,
            })

    results_df = pd.DataFrame(results)

    print(f"\n{dataset_name.upper()} BASELINE RESULTS")
    print(results_df.to_string(index=False))

    return results_df


if __name__ == "__main__":

    all_results = []

    for name, path in DATASETS.items():
        results = evaluate_baseline(name, path)
        results["dataset"] = name
        all_results.append(results)

    final_results = pd.concat(
        all_results, ignore_index=True
    )

    final_results.to_csv(
        "data/processed/baseline_results.csv",
        index=False
    )

    print("\nBaseline evaluation completed!")
    print("Results saved to data/processed/baseline_results.csv")

