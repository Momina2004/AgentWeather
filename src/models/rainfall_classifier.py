
import pandas as pd
import numpy as np

from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)

from xgboost import XGBClassifier


TRAIN_PATH = "data/processed/train.csv"
VALIDATION_PATH = "data/processed/validation.csv"

EXCLUDED_COLUMNS = ["city", "collected_at", "data_source"]


def prepare_features(df):
    """Prepare input features for rainfall classification."""

    X = df.drop(
        columns=EXCLUDED_COLUMNS + [
            col for col in df.columns if col.startswith("target_")
        ] + ["rain"],
        errors="ignore",
    ).copy()

    # Encode wind direction as circular components.
    if "wind_direction" in X.columns:
        direction = X["wind_direction"]

        X["wind_direction_sin"] = np.sin(
            np.radians(direction)
        )

        X["wind_direction_cos"] = np.cos(
            np.radians(direction)
        )

        X = X.drop(columns=["wind_direction"])

    return X


def main():

    print("Loading datasets...")

    train_df = pd.read_csv(TRAIN_PATH)
    validation_df = pd.read_csv(VALIDATION_PATH)

    # Rainfall occurrence targets:
    # 1 = Rain, 0 = No Rain

    y_train = (
        train_df["target_precipitation"] > 0
    ).astype(int)

    y_validation = (
        validation_df["target_precipitation"] > 0
    ).astype(int)

    X_train = prepare_features(train_df)
    X_validation = prepare_features(validation_df)

    print("\nTraining records:", len(X_train))
    print("Validation records:", len(X_validation))

    print(
        "Training rainfall percentage:",
        round(y_train.mean() * 100, 2),
        "%"
    )

    # Handle class imbalance.
    negative_count = (y_train == 0).sum()
    positive_count = (y_train == 1).sum()

    class_weight = negative_count / positive_count

    # Build the classification pipeline.
    model = Pipeline([
        (
            "imputer",
            SimpleImputer(strategy="median")
        ),
        (
            "classifier",
            XGBClassifier(
                n_estimators=300,
                max_depth=4,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.8,
                scale_pos_weight=class_weight,
                eval_metric="logloss",
                random_state=42,
                n_jobs=-1,
            )
        ),
    ])

    # Train the model.
    print("\nTraining rainfall classifier...")

    model.fit(X_train, y_train)

    # Feature importance analysis.
    classifier = model.named_steps["classifier"]

    importance = pd.Series(
        classifier.feature_importances_,
        index=X_train.columns
    ).sort_values(ascending=False)

    print("\nTOP 20 RAINFALL PREDICTION FEATURES")
    print(importance.head(20).to_string())

    # Generate rainfall probabilities on validation data.
    probabilities = model.predict_proba(
        X_validation
    )[:, 1]

    # Compare different probability thresholds.
    print("\nTHRESHOLD COMPARISON")
    print("Validation dataset only")

    thresholds = [0.50, 0.60, 0.65, 0.70, 0.75, 0.80]

    results = []

    for threshold in thresholds:

        predictions = (
            probabilities >= threshold
        ).astype(int)

        accuracy = accuracy_score(
            y_validation, predictions
        )

        precision = precision_score(
            y_validation,
            predictions,
            zero_division=0
        )

        recall = recall_score(
            y_validation,
            predictions,
            zero_division=0
        )

        f1 = f1_score(
            y_validation,
            predictions,
            zero_division=0
        )

        results.append({
            "Threshold": threshold,
            "Accuracy": round(accuracy, 4),
            "Precision": round(precision, 4),
            "Recall": round(recall, 4),
            "F1 Score": round(f1, 4),
        })

        print(f"\nThreshold: {threshold}")
        print(f"Accuracy:  {accuracy:.4f}")
        print(f"Precision: {precision:.4f}")
        print(f"Recall:    {recall:.4f}")
        print(f"F1 Score:  {f1:.4f}")

        print("Confusion Matrix:")
        print(
            confusion_matrix(
                y_validation,
                predictions
            )
        )

    # Display threshold comparison table.
    results_df = pd.DataFrame(results)

    results_df.to_csv(
        "data/processed/rainfall_threshold_comparison.csv",
        index=False
    )

    print("Threshold results saved successfully.")

    print("\nFINAL THRESHOLD COMPARISON")
    print(results_df.to_string(index=False))

    print("\nBest validation F1 threshold:")

    best_result = results_df.loc[
        results_df["F1 Score"].idxmax()
    ]

    print(best_result.to_string())

    print("\nValidation experiments completed.")
    print("The test dataset was not used.")


if __name__ == "__main__":
    main()
