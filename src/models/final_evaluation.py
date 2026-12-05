import pandas as pd
import numpy as np

from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.multioutput import MultiOutputRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)

from xgboost import XGBRegressor


TRAIN_PATH = "data/processed/train.csv"
VALIDATION_PATH = "data/processed/validation.csv"
TEST_PATH = "data/processed/test.csv"

OUTPUT_PATH = "data/processed/final_test_results.csv"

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


def prepare_features(df, target):

    X = df.drop(
        columns=EXCLUDED_COLUMNS
        + [f"target_{column}" for column in TARGET_COLUMNS]
        + ["rain"],
        errors="ignore",
    ).copy()

    if "wind_direction" in X.columns:
        direction = np.radians(X["wind_direction"])

        X["wind_direction_sin"] = np.sin(direction)
        X["wind_direction_cos"] = np.cos(direction)

        X = X.drop(columns=["wind_direction"])

    y = df[f"target_{target}"].copy()

    return X, y


def calculate_wind_direction_mae(actual, predicted):

    difference = np.abs(actual - predicted)

    circular_difference = np.minimum(
        difference,
        360 - difference,
    )

    return circular_difference.mean()


def evaluate_model(model_name, target, actual, predicted):

    if target == "wind_direction":

        mae = calculate_wind_direction_mae(
            actual,
            predicted,
        )

        return {
            "model": model_name,
            "target": target,
            "MAE": mae,
            "RMSE": np.nan,
            "R2": np.nan,
        }

    return {
        "model": model_name,
        "target": target,
        "MAE": mean_absolute_error(actual, predicted),
        "RMSE": np.sqrt(
            mean_squared_error(actual, predicted)
        ),
        "R2": r2_score(actual, predicted),
    }


def train_random_forest(X, y, target):

    model = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        (
            "model",
            RandomForestRegressor(
                n_estimators=100,
                max_depth=15,
                min_samples_split=5,
                min_samples_leaf=2,
                random_state=42,
                n_jobs=-1,
            ),
        ),
    ])

    if target == "wind_direction":

        radians = np.radians(y)

        y = np.column_stack([
            np.sin(radians),
            np.cos(radians),
        ])

    model.fit(X, y)

    return model


def train_xgboost(X, y, target):

    base_model = XGBRegressor(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        objective="reg:squarederror",
        random_state=42,
        n_jobs=-1,
    )

    if target == "wind_direction":

        radians = np.radians(y)

        y = np.column_stack([
            np.sin(radians),
            np.cos(radians),
        ])

        model = MultiOutputRegressor(base_model)

    else:
        model = base_model

    pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("model", model),
    ])

    pipeline.fit(X, y)

    return pipeline


def convert_wind_predictions(predictions):

    sine = predictions[:, 0]
    cosine = predictions[:, 1]

    angles = np.degrees(
        np.arctan2(sine, cosine)
    )

    return angles % 360


def main():

    print("Loading datasets...")

    train_df = pd.read_csv(TRAIN_PATH)
    validation_df = pd.read_csv(VALIDATION_PATH)
    test_df = pd.read_csv(TEST_PATH)

    development_df = pd.concat(
        [train_df, validation_df],
        ignore_index=True,
    )

    print("Training records:", len(development_df))
    print("Testing records:", len(test_df))

    results = []

    
    # Models selected using validation MAE
    selected_models = {
        "aqi": "Persistence",
        "humidity": "XGBoost",
        "precipitation": "Persistence",
        "temperature": "XGBoost",
        "wind_direction": "XGBoost",
        "wind_speed": "Random Forest",
    }

    results = []

    for target, model_name in selected_models.items():

        print(f"\nProcessing {target}: {model_name}")

        if model_name == "Persistence":
            continue

        X_train, y_train = prepare_features(
            development_df,
            target,
        )

        X_test, y_test = prepare_features(
            test_df,
            target,
        )

        if model_name == "Random Forest":
            print("Training Random Forest...")
            model = train_random_forest(
                X_train,
                y_train,
                target,
            )

        else:
            print("Training XGBoost...")
            model = train_xgboost(
                X_train,
                y_train,
                target,
            )

        predictions = model.predict(X_test)

        if target == "wind_direction":
            predictions = convert_wind_predictions(
                predictions
            )

        results.append(
            evaluate_model(
                model_name,
                target,
                y_test,
                predictions,
            )
        )


    # Add previously calculated persistence baseline results
    baseline_df = pd.read_csv(
        "data/processed/baseline_results.csv"
    )

    baseline_test = baseline_df[
        baseline_df["dataset"] == "test"
    ]

    for _, row in baseline_test.iterrows():

        results.append({
            "model": "Persistence",
            "target": row["target"],
            "MAE": row["MAE"],
            "RMSE": row["RMSE"],
            "R2": row["R2"],
        })

    final_df = pd.DataFrame(results)

    final_df = final_df[
        ["target", "model", "MAE", "RMSE", "R2"]
    ]

    final_df = final_df.sort_values(
        ["target", "MAE"]
    )

    final_df.to_csv(
        OUTPUT_PATH,
        index=False,
    )

    print("\nFINAL TEST RESULTS")
    print(final_df.to_string(index=False))

    print("\nResults saved to:", OUTPUT_PATH)


if __name__ == "__main__":
    main()