import argparse
from pathlib import Path

import pandas as pd


MISSING_TOKENS = {"", "na", "n/a", "null", "none", "unknown", "?"}


def clean_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # Standardize column names.
    df.columns = (
        df.columns.astype(str)
        .str.strip()
        .str.lower()
        .str.replace(r"\s+", "_", regex=True)
    )

    # Normalize text values and mark common missing tokens as NaN.
    object_columns = df.select_dtypes(include=["object", "string"]).columns
    for column in object_columns:
        normalized = df[column].astype("string").str.strip()
        lower_values = normalized.str.lower()
        df[column] = normalized.mask(lower_values.isin(MISSING_TOKENS))

    df = df.drop_duplicates()
    df = df.dropna(how="all")
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="Clean a CSV dataset.")
    parser.add_argument("--input", required=True, help="Path to input CSV file")
    parser.add_argument("--output", required=True, help="Path to output CSV file")
    args = parser.parse_args()

    input_path = Path(args.input)
    output_path = Path(args.output)

    df = pd.read_csv(input_path)
    cleaned_df = clean_dataframe(df)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    cleaned_df.to_csv(output_path, index=False)

    print(f"Saved cleaned data to: {output_path}")
    print(f"Rows: {len(df)} -> {len(cleaned_df)}")


if __name__ == "__main__":
    main()
