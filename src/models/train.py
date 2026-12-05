
import joblib
import numpy as np
import pandas as pd

from pathlib import Path
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.multioutput import MultiOutputRegressor
from xgboost import XGBRegressor, XGBClassifier


TRAIN_PATH = "data/processed/train.csv"
VALIDATION_PATH = "data/processed/validation.csv"

MODEL_DIR = Path("models")
MODEL_DIR.mkdir(parents=True, exist_ok=True)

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


def prepare_features(df):
    excluded = (
        EXCLUDED_COLUMNS
        + [f"target_{column}" for column in TARGET_COLUMNS]
        + ["rain"]
    )

    X = df.drop(columns=excluded, errors="ignore").copy()

    if "wind_direction" in X.columns:
        radians = np.radians(X["wind_direction"])

        X["wind_direction_sin"] = np.sin(radians)
        X["wind_direction_cos"] = np.cos(radians)

        X = X.drop(columns=["wind_direction"])

    return X


def train_random_forest(X, y):
    model = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("model", RandomForestRegressor(
            n_estimators=100,
            max_depth=15,
            min_samples_split=5,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1,
        )),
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


def train_rainfall_models(df):
    X = prepare_features(df)

    y_rain = (
        df["target_precipitation"] > 0
    ).astype(int)

    positives = int(y_rain.sum())
    negatives = len(y_rain) - positives

    if positives == 0:
        raise ValueError("No rainy training records found.")

    classifier = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("model", XGBClassifier(
            n_estimators=300,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=negatives / positives,
            eval_metric="logloss",
            random_state=42,
            n_jobs=-1,
        )),
    ])

    classifier.fit(X, y_rain)

    rainy_mask = df["target_precipitation"] > 0

    X_rainy = X.loc[rainy_mask]
    y_rainy = df.loc[
        rainy_mask, "target_precipitation"
    ]

    if len(y_rainy) == 0:
        raise ValueError("No rainy records available for regression.")

    regressor = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("model", XGBRegressor(
            n_estimators=300,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            objective="reg:squarederror",
            random_state=42,
            n_jobs=-1,
        )),
    ])

    regressor.fit(X_rainy, np.log1p(y_rainy))

    joblib.dump({
        "model": classifier,
        "feature_columns": list(X.columns),
        "threshold": 0.75,
    }, MODEL_DIR / "rainfall_classifier.joblib")

    joblib.dump({
        "model": regressor,
        "feature_columns": list(X.columns),
        "target_transform": "log1p",
    }, MODEL_DIR / "rainfall_regressor_log.joblib")

    print("Saved rainfall classifier and regressor.")


def main():
    print("Loading training and validation datasets...")

    train_df = pd.read_csv(TRAIN_PATH)
    validation_df = pd.read_csv(VALIDATION_PATH)

    development_df = pd.concat(
        [train_df, validation_df],
        ignore_index=True,
    )

    print("Development records:", len(development_df))

    selected_models = {
        "aqi": "Persistence",
        "humidity": "XGBoost",
        "precipitation": "Persistence",
        "temperature": "XGBoost",
        "wind_direction": "XGBoost",
        "wind_speed": "Random Forest",
    }

    for target, model_name in selected_models.items():
        if model_name == "Persistence":
            print(f"Skipping {target}: using Persistence baseline.")
            continue

        print(f"\nTraining {target}: {model_name}")

        X = prepare_features(development_df)
        y = development_df[f"target_{target}"]

        if model_name == "Random Forest":
            model = train_random_forest(X, y)
        else:
            model = train_xgboost(X, y, target)

        joblib.dump({
            "model": model,
            "feature_columns": list(X.columns),
            "target": target,
            "model_type": model_name,
        }, MODEL_DIR / f"{target}.joblib")

        print(f"Saved {target}.joblib")

    print("\nTraining rainfall models...")
    train_rainfall_models(development_df)

    print("\nAll selected models trained and saved.")
    print("Model directory:", MODEL_DIR.resolve())
    print("Test dataset was not loaded or used.")


if __name__ == "__main__":
    main()
