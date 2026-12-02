import numpy as np
import pandas as pd

from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from xgboost import XGBClassifier, XGBRegressor


TRAIN_PATH = "data/processed/train.csv"
VALIDATION_PATH = "data/processed/validation.csv"
RAIN_THRESHOLD = 0.75


def prepare_features(df):
    """Use the same feature preparation as the rainfall classifier."""
    excluded = ["city", "collected_at", "data_source"]

    X = df.drop(
        columns=excluded + [
            col for col in df.columns if col.startswith("target_")
        ] + ["rain"],
        errors="ignore",
    ).copy()

    if "wind_direction" in X.columns:
        direction = X["wind_direction"]
        X["wind_direction_sin"] = np.sin(np.radians(direction))
        X["wind_direction_cos"] = np.cos(np.radians(direction))
        X = X.drop(columns=["wind_direction"])

    return X


def build_classifier(class_weight):
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("classifier", XGBClassifier(
            n_estimators=300,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=class_weight,
            eval_metric="logloss",
            random_state=42,
            n_jobs=-1,
        )),
    ])


def build_regressor():
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("regressor", XGBRegressor(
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


def main():
    print("Loading train and validation datasets...")
    train_df = pd.read_csv(TRAIN_PATH)
    validation_df = pd.read_csv(VALIDATION_PATH)

    X_train = prepare_features(train_df)
    X_validation = prepare_features(validation_df)

    y_train = train_df["target_precipitation"].clip(lower=0)
    y_validation = validation_df["target_precipitation"].clip(lower=0)

    # Stage 1: train the rain/no-rain classifier.
    y_train_rain = (y_train > 0).astype(int)
    y_validation_rain = (y_validation > 0).astype(int)

    positives = int(y_train_rain.sum())
    negatives = int((y_train_rain == 0).sum())

    classifier = build_classifier(negatives / positives)
    print("Training rainfall classifier...")
    classifier.fit(X_train, y_train_rain)

    rain_probability = classifier.predict_proba(X_validation)[:, 1]
    predicted_rain = (rain_probability >= RAIN_THRESHOLD).astype(int)

    print(f"\nRain classification results at threshold {RAIN_THRESHOLD:.2f}")
    print(f"Accuracy:  {accuracy_score(y_validation_rain, predicted_rain):.4f}")
    print(f"Precision: {precision_score(y_validation_rain, predicted_rain, zero_division=0):.4f}")
    print(f"Recall:    {recall_score(y_validation_rain, predicted_rain, zero_division=0):.4f}")
    print(f"F1 score:  {f1_score(y_validation_rain, predicted_rain, zero_division=0):.4f}")

    # Stage 2: train amount models using rainy training records only.
    rainy_train_mask = y_train > 0
    rainy_validation_mask = y_validation > 0

    X_rain_train = X_train.loc[rainy_train_mask]
    y_rain_train = y_train.loc[rainy_train_mask]

    X_rain_validation = X_validation.loc[rainy_validation_mask]
    y_rain_validation = y_validation.loc[rainy_validation_mask]

    print(f"\nRainy training records for amount models: {len(X_rain_train)}")
    print(f"Rainy validation records for conditional comparison: {len(X_rain_validation)}")

    amount_models = {
        "original": build_regressor(),
        "log_transformed": build_regressor(),
    }

    for name, model in amount_models.items():
        print(f"Training {name} amount model...")

        if name == "original":
            model.fit(X_rain_train, y_rain_train)
        else:
            model.fit(X_rain_train, np.log1p(y_rain_train))

    # Evaluate the complete two-stage forecast over every validation hour.
    results = []

    for name, model in amount_models.items():
        if name == "original":
            amount_if_rain = model.predict(X_validation)
        else:
            amount_if_rain = np.expm1(model.predict(X_validation))

        amount_if_rain = np.clip(amount_if_rain, 0, None)

        # If the classifier predicts no rain, forecast zero precipitation.
        full_forecast = np.where(predicted_rain == 1, amount_if_rain, 0)

        results.append({
            "model": name,
            "validation_hours": len(y_validation),
            "MAE_all_hours": mean_absolute_error(y_validation, full_forecast),
            "RMSE_all_hours": np.sqrt(mean_squared_error(y_validation, full_forecast)),
            "R2_all_hours": r2_score(y_validation, full_forecast),
            "MAE_rainy_hours_only": mean_absolute_error(
                y_rain_validation,
                full_forecast[rainy_validation_mask.to_numpy()],
            ),
        })

    results_df = pd.DataFrame(results)
    results_df.to_csv(
        "data/processed/rainfall_pipeline_validation_results.csv",
        index=False,
    )

    predictions_df = pd.DataFrame({
        "actual_precipitation": y_validation,
        "rain_probability": rain_probability,
        "predicted_rain": predicted_rain,
        "original_pipeline_forecast": np.where(
            predicted_rain == 1,
            np.clip(amount_models["original"].predict(X_validation), 0, None),
            0,
        ),
        "log_pipeline_forecast": np.where(
            predicted_rain == 1,
            np.clip(
                np.expm1(amount_models["log_transformed"].predict(X_validation)),
                0,
                None,
            ),
            0,
        ),
    })

    predictions_df.to_csv(
        "data/processed/rainfall_pipeline_validation_predictions.csv",
        index=False,
    )

    print("\nEND-TO-END VALIDATION RESULTS (all hours)")
    print(results_df.round(4).to_string(index=False))
    print("\nSaved results to data/processed/rainfall_pipeline_validation_results.csv")
    print("Saved predictions to data/processed/rainfall_pipeline_validation_predictions.csv")
    print("Test data was not loaded or used.")


if __name__ == "__main__":
    main()
