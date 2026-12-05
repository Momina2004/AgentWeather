
import pandas as pd
from pathlib import Path


RESULTS_DIR = Path("data/processed")


def load_results():
    baseline = pd.read_csv(
        RESULTS_DIR / "baseline_results.csv"
    )
    random_forest = pd.read_csv(
        RESULTS_DIR / "random_forest_results.csv"
    )
    xgboost = pd.read_csv(
        RESULTS_DIR / "xgboost_results.csv"
    )

    # Keep only validation results for a fair comparison.
    baseline = baseline[
        baseline["dataset"] == "validation"
    ].copy()

    # RF and XGBoost files already contain validation results only.
    random_forest = random_forest.copy()
    xgboost = xgboost.copy()

    baseline["model"] = "Persistence"
    random_forest["model"] = "Random Forest"
    xgboost["model"] = "XGBoost"

    return pd.concat(
        [baseline, random_forest, xgboost],
        ignore_index=True
    )


def main():
    results = load_results()

    comparison = results[
        ["target", "model", "MAE", "RMSE", "R2"]
    ]

    comparison = comparison.sort_values(
        ["target", "MAE"]
    )

    print("\nMODEL VALIDATION COMPARISON\n")
    print(comparison.to_string(index=False))

    print("\nBEST MODEL PER TARGET (LOWEST MAE)\n")

    best_models = comparison.loc[
        comparison.groupby("target")["MAE"].idxmin()
    ]

    print(
        best_models[
            ["target", "model", "MAE"]
        ].to_string(index=False)
    )

    output_path = RESULTS_DIR / "model_comparison.csv"

    comparison.to_csv(output_path, index=False)

    print(f"\nComparison saved to: {output_path}")


if __name__ == "__main__":
    main()
