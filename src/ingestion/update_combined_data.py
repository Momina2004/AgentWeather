
import pandas as pd
from pathlib import Path


def update_combined_dataset():

    main_path = Path(
        "data/processed/combined_historical_data.csv"
    )

    supplementary_path = Path(
        "data/raw/historical_supplementary.csv"
    )

    main_df = pd.read_csv(main_path)
    supplementary_df = pd.read_csv(supplementary_path)

    main_df["collected_at"] = pd.to_datetime(
        main_df["collected_at"], utc=True
    )

    supplementary_df["collected_at"] = pd.to_datetime(
        supplementary_df["collected_at"], utc=True
    )

    # Keep UV Index only for now.
    uv_df = supplementary_df[
        ["city", "collected_at", "uv_index"]
    ]

    combined_df = pd.merge(
        main_df,
        uv_df,
        on=["city", "collected_at"],
        how="left",
        validate="one_to_one"
    )

    output_path = Path(
        "data/processed/combined_historical_data.csv"
    )

    combined_df.to_csv(output_path, index=False)

    print("Dataset updated successfully!")
    print("Total observations:", len(combined_df))
    print("Total columns:", len(combined_df.columns))

    print("\nUV Index missing values:")
    print(combined_df["uv_index"].isnull().sum())

    print("\nUpdated columns:")
    print(combined_df.columns.tolist())

    print("\nFirst five rows:")
    print(combined_df.head())

    print(f"\nSaved to: {output_path}")


if __name__ == "__main__":
    update_combined_dataset()
