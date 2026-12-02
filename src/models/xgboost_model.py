
import pandas as pd
import numpy as np

from pathlib import Path
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.multioutput import MultiOutputRegressor
from xgboost import XGBRegressor


TRAIN_PATH = "data/processed/train.csv"
VALIDATION_PATH = "data/processed/validation.csv"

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


def prepare_features(df, target):
    """Select input features without future target leakage."""

    excluded = EXCLUDED_COLUMNS + [
        f"target_{column}" for column in TARGET_COLUMNS
    ]

    X = df.drop(
        columns=excluded + ["rain"],
        errors="ignore"
    )

    y = df[f"target_{target}"]

    # Encode wind direction as circular components.
    if "wind_direction" in X.columns:
        radians = np.deg2rad(X["wind_direction"])

        X["wind_direction_sin"] = np.sin(radians)
        X["wind_direction_cos"] = np.cos(radians)

        X = X.drop(columns=["wind_direction"])

    return X, y


def circular_mae(actual, predicted):
    difference = np.abs(actual - predicted)
    difference = np.minimum(difference, 360 - difference)

    return difference.mean()


def create_model(target):
    xgb = XGBRegressor(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        objective="reg:squarederror",
        random_state=42,
        n_jobs=-1
    )

    if target == "wind_direction":
        xgb = MultiOutputRegressor(xgb)

    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("xgboost", xgb)
    ])


def train_and_evaluate(train_df, validation_df, target):
    X_train, y_train = prepare_features(train_df, target)
    X_val, y_val = prepare_features(validation_df, target)

    model = create_model(target)

    if target == "wind_direction":
        # Convert direction into sine and cosine components.
        y_train_rad = np.deg2rad(y_train)

        y_train_encoded = np.column_stack([
            np.sin(y_train_rad),
            np.cos(y_train_rad)
        ])

        model.fit(X_train, y_train_encoded)

        prediction = model.predict(X_val)

        predicted = np.rad2deg(
            np.arctan2(
                prediction[:, 0],
                prediction[:, 1]
            )
        ) % 360

        mae = circular_mae(y_val, predicted)

        rmse = np.nan
        r2 = np.nan

    else:
        model.fit(X_train, y_train)

        predicted = model.predict(X_val)

        mae = mean_absolute_error(y_val, predicted)
        rmse = np.sqrt(mean_squared_error(y_val, predicted))
        r2 = r2_score(y_val, predicted)

    return model, {
        "target": target,
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2,
    }


def main():
    train_df, validation_df = load_datasets()

    results = []
    trained_models = {}

    print("Training XGBoost models...\n")

    for target in TARGET_COLUMNS:
        print(f"Training model for: {target}")

        model, metrics = train_and_evaluate(
            train_df,
            validation_df,
            target
        )

        trained_models[target] = model
        results.append(metrics)

        print(
            f"MAE: {metrics['MAE']:.4f} | "
            f"RMSE: {metrics['RMSE']:.4f} | "
            f"R2: {metrics['R2']:.4f}\n"
        )

    results_df = pd.DataFrame(results)

    output_dir = Path("data/processed")
    output_dir.mkdir(parents=True, exist_ok=True)

    results_df.to_csv(
        output_dir / "xgboost_results.csv",
        index=False
    )

    print("XGBoost training completed!")
    print("\nValidation results:")
    print(results_df.to_string(index=False))

    print("\nResults saved to:")
    print("data/processed/xgboost_results.csv")


if __name__ == "__main__":
    main()
