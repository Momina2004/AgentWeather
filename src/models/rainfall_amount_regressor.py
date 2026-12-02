import pandas as pd
import numpy as np

from pathlib import Path
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from xgboost import XGBRegressor


TRAIN_PATH = "data/processed/train.csv"
VALIDATION_PATH = "data/processed/validation.csv"
OUTPUT_DIR = Path("data/processed")

TARGET_COLUMNS = [
    "aqi",
    "temperature",
    "precipitation",
    "humidity",
    "wind_speed",
    "wind_direction",
]

EXCLUDED_COLUMNS = [
    "city",
    "collected_at",
    "data_source",
]


def load_datasets():
    train_df = pd.read_csv(TRAIN_PATH)
    validation_df = pd.read_csv(VALIDATION_PATH)
    return train_df, validation_df


def prepare_features(df):
    excluded = EXCLUDED_COLUMNS + [
        f"target_{column}" for column in TARGET_COLUMNS
    ]

    X = df.drop(
        columns=excluded + ["rain"],
        errors="ignore"
    )

    if "wind_direction" in X.columns:
        radians = np.deg2rad(X["wind_direction"])
        X["wind_direction_sin"] = np.sin(radians)
        X["wind_direction_cos"] = np.cos(radians)
        X = X.drop(columns=["wind_direction"])

    return X


def create_model():
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("xgboost", XGBRegressor(
            n_estimators=300,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            objective="reg:squarederror",
            random_state=42,
            n_jobs=-1
        ))
    ])


def evaluate_predictions(model_name, actual, predicted):
    return {
        "model": model_name,
        "MAE": mean_absolute_error(actual, predicted),
        "RMSE": np.sqrt(mean_squared_error(actual, predicted)),
        "R2": r2_score(actual, predicted)
    }


def main():
    print("Loading datasets...")

    train_df, validation_df = load_datasets()

    rainy_train = train_df[
        train_df["target_precipitation"] > 0
    ].copy()

    rainy_validation = validation_df[
        validation_df["target_precipitation"] > 0
    ].copy()

    print("\nRainfall regression dataset:")
    print("Rainy training records:", len(rainy_train))
    print("Rainy validation records:", len(rainy_validation))

    X_train = prepare_features(rainy_train)
    y_train = rainy_train["target_precipitation"]

    X_val = prepare_features(rainy_validation)
    y_val = rainy_validation["target_precipitation"]

    results = []
    prediction_results = pd.DataFrame({
        "actual_precipitation": y_val.to_numpy()
    })

    # Model 1: Original rainfall target.
    print("\nTraining original XGBoost model...")

    original_model = create_model()
    original_model.fit(X_train, y_train)

    original_predictions = np.maximum(
        original_model.predict(X_val), 0
    )

    results.append(evaluate_predictions(
        "Original XGBoost",
        y_val,
        original_predictions
    ))

    prediction_results["original_prediction"] = original_predictions

    # Model 2: Log-transformed rainfall target.
    print("Training log-transformed XGBoost model...")

    log_model = create_model()
    log_model.fit(X_train, np.log1p(y_train))

    log_predictions = np.expm1(log_model.predict(X_val))
    log_predictions = np.maximum(log_predictions, 0)

    results.append(evaluate_predictions(
        "Log-transformed XGBoost",
        y_val,
        log_predictions
    ))

    prediction_results["log_transformed_prediction"] = log_predictions

    results_df = pd.DataFrame(results)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    results_path = OUTPUT_DIR / "rainfall_amount_model_comparison.csv"
    predictions_path = (
        OUTPUT_DIR / "rainfall_amount_model_comparison_predictions.csv"
    )

    results_df.to_csv(results_path, index=False)
    prediction_results.to_csv(predictions_path, index=False)

    print("\nRAINFALL AMOUNT MODEL COMPARISON")
    print(results_df.to_string(index=False))

    print("\nComparison results saved:")
    print(results_path)
    print(predictions_path)

    print("\nValidation experiments completed. Test dataset was not used.")


if __name__ == "__main__":
    main()