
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


from src.models.random_forest import (
    prepare_features,
    circular_mae,
    train_and_evaluate,
)


def create_model_sample(rows=20):
    """Create sample data for Random Forest tests."""

    return pd.DataFrame({
        "city": ["Karachi"] * rows,
        "collected_at": pd.date_range(
            "2024-01-01", periods=rows, freq="h", tz="UTC"
        ),
        "temperature": np.arange(rows, dtype=float) + 20,
        "humidity": np.arange(rows, dtype=float) + 50,
        "precipitation": np.zeros(rows),
        "wind_speed": np.arange(rows, dtype=float) + 2,
        "wind_direction": np.linspace(0, 359, rows),
        "rain": np.zeros(rows),
        "target_aqi": np.arange(rows, dtype=float) + 30,
        "target_temperature": np.arange(rows, dtype=float) + 21,
        "target_precipitation": np.zeros(rows),
        "target_humidity": np.arange(rows, dtype=float) + 51,
        "target_wind_speed": np.arange(rows, dtype=float) + 3,
        "target_wind_direction": np.linspace(5, 355, rows),
    })


def test_prepare_features_prevents_target_leakage():
    df = create_model_sample()

    X, y = prepare_features(df, "temperature")

    assert "target_temperature" not in X.columns
    assert "target_aqi" not in X.columns
    assert "city" not in X.columns
    assert "collected_at" not in X.columns
    assert "rain" not in X.columns
    assert len(X) == len(y)


def test_prepare_features_encodes_wind_direction():
    df = create_model_sample()

    X, y = prepare_features(df, "temperature")

    assert "wind_direction" not in X.columns
    assert "wind_direction_sin" in X.columns
    assert "wind_direction_cos" in X.columns


def test_random_forest_circular_mae():
    actual = np.array([359, 1])
    predicted = np.array([1, 359])

    result = circular_mae(actual, predicted)

    assert np.isclose(result, 2.0)


def test_random_forest_training_for_temperature():
    train_df = create_model_sample(30)
    validation_df = create_model_sample(10)

    model, metrics = train_and_evaluate(
        train_df, validation_df, "temperature"
    )

    assert model is not None
    assert np.isfinite(metrics["MAE"])
    assert np.isfinite(metrics["RMSE"])
    assert np.isfinite(metrics["R2"])


def test_random_forest_training_for_wind_direction():
    train_df = create_model_sample(30)
    validation_df = create_model_sample(10)

    model, metrics = train_and_evaluate(
        train_df, validation_df, "wind_direction"
    )

    assert model is not None
    assert np.isfinite(metrics["MAE"])
    assert 0 <= metrics["MAE"] <= 180
    assert np.isnan(metrics["RMSE"])
    assert np.isnan(metrics["R2"])
