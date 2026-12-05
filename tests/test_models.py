
import numpy as np
import pandas as pd

from src.models.baseline import (
    calculate_wind_direction_mae,
    evaluate_baseline,
)


def test_wind_direction_mae_handles_360_degree_boundary():
    actual = np.array([359, 1])
    predicted = np.array([1, 359])

    result = calculate_wind_direction_mae(actual, predicted)

    assert np.isclose(result, 2.0)


def test_wind_direction_mae_for_normal_angles():
    actual = np.array([90, 180])
    predicted = np.array([100, 170])

    result = calculate_wind_direction_mae(actual, predicted)

    assert np.isclose(result, 10.0)


def test_evaluate_baseline(tmp_path):
    data = pd.DataFrame({
        "aqi": [10, 20, 30],
        "target_aqi": [12, 22, 32],
        "temperature": [20, 25, 30],
        "target_temperature": [21, 26, 31],
        "precipitation": [0, 1, 2],
        "target_precipitation": [0, 2, 2],
        "humidity": [50, 60, 70],
        "target_humidity": [55, 65, 75],
        "wind_speed": [2, 3, 4],
        "target_wind_speed": [3, 4, 5],
        "wind_direction": [90, 180, 270],
        "target_wind_direction": [100, 190, 280],
    })

    file_path = tmp_path / "sample.csv"
    data.to_csv(file_path, index=False)

    results = evaluate_baseline("test", file_path)

    assert len(results) == 6
    assert set(results["target"]) == {
        "aqi",
        "temperature",
        "precipitation",
        "humidity",
        "wind_speed",
        "wind_direction",
    }

    assert np.isclose(
        results.loc[results["target"] == "aqi", "MAE"].iloc[0],
        2.0,
    )

    wind_result = results[results["target"] == "wind_direction"].iloc[0]

    assert np.isclose(wind_result["MAE"], 10.0)
    assert np.isnan(wind_result["RMSE"])
    assert np.isnan(wind_result["R2"])
