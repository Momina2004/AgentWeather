
import pandas as pd

DATA_PATH = "data/processed/modeling_dataset.csv"
OUTPUT_DIR = "data/processed"

def split_data():
    df = pd.read_csv(DATA_PATH)

    # Keep records in chronological order
    df["collected_at"] = pd.to_datetime(
        df["collected_at"], utc=True
    )
    df = df.sort_values("collected_at").reset_index(drop=True)

    total = len(df)

    train_end = int(total * 0.70)
    validation_end = int(total * 0.85)

    train_df = df.iloc[:train_end].copy()
    validation_df = df.iloc[train_end:validation_end].copy()
    test_df = df.iloc[validation_end:].copy()

    # Remove boundary rows whose next-hour targets
    # fall into the following dataset.
    train_df = train_df.iloc[:-1].copy()
    validation_df = validation_df.iloc[:-1].copy()

    train_df.to_csv(
        f"{OUTPUT_DIR}/train.csv", index=False
    )
    validation_df.to_csv(
        f"{OUTPUT_DIR}/validation.csv", index=False
    )
    test_df.to_csv(
        f"{OUTPUT_DIR}/test.csv", index=False
    )

    print("Chronological split completed!\n")

    print(f"Total records: {total}")
    print(f"Training records: {len(train_df)}")
    print(f"Validation records: {len(validation_df)}")
    print(f"Testing records: {len(test_df)}")

    print("\nDate ranges:")

    for name, dataset in [
        ("Training", train_df),
        ("Validation", validation_df),
        ("Testing", test_df),
    ]:
        print(
            f"{name}: "
            f"{dataset['collected_at'].min()} "
            f"to {dataset['collected_at'].max()}"
        )

    print("\nFiles saved in:", OUTPUT_DIR)


if __name__ == "__main__":
    split_data()

