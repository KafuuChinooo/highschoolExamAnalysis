from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from config import ID_COL, PROVINCE_COL, SUBJECTS
from load_data import load_exam_data


MISSING_TOKENS = {"", "na", "n/a", "null", "none", "unknown", "?", "-"}


def clean_exam_data(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    df = df.copy()
    original_rows = len(df)

    object_columns = df.select_dtypes(include=["object", "string"]).columns
    for column in object_columns:
        normalized = df[column].astype("string").str.strip()
        lower_values = normalized.str.lower()
        df[column] = normalized.mask(lower_values.isin(MISSING_TOKENS))

    if ID_COL in df.columns:
        df[ID_COL] = df[ID_COL].astype("string").str.replace(r"\.0$", "", regex=True).str.strip()
        duplicate_sbd = int(df[ID_COL].duplicated().sum())
        df = df.drop_duplicates(subset=[ID_COL], keep="first")
    else:
        duplicate_sbd = 0

    df = df.dropna(how="all")

    invalid_scores = {}
    for subject in SUBJECTS:
        if subject not in df.columns:
            continue
        df[subject] = pd.to_numeric(df[subject], errors="coerce")
        invalid_mask = df[subject].notna() & ~df[subject].between(0, 10)
        invalid_scores[subject] = int(invalid_mask.sum())
        df.loc[invalid_mask, subject] = pd.NA

    if PROVINCE_COL in df.columns:
        df[PROVINCE_COL] = (
            df[PROVINCE_COL]
            .astype("string")
            .str.replace(r"\s+", " ", regex=True)
            .str.strip()
            .str.title()
        )

    missing_values = {col: int(df[col].isna().sum()) for col in df.columns}
    metadata = {
        "original_rows": original_rows,
        "clean_rows": len(df),
        "removed_rows": original_rows - len(df),
        "duplicate_sbd": duplicate_sbd,
        "invalid_scores": invalid_scores,
        "missing_values": missing_values,
    }
    return df, metadata


def subject_participation(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    total = len(df)
    for subject in SUBJECTS:
        if subject not in df.columns:
            continue
        count = int(df[subject].notna().sum())
        rows.append(
            {
                "subject": subject,
                "num_students": count,
                "participation_rate": count / total if total else 0,
            }
        )
    return pd.DataFrame(rows).sort_values("participation_rate", ascending=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="Clean standardized THPT exam data.")
    parser.add_argument("--input", required=True, help="Input data path")
    parser.add_argument("--output", required=True, help="Clean CSV output path")
    args = parser.parse_args()

    df = load_exam_data(args.input)
    cleaned, metadata = clean_exam_data(df)

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cleaned.to_csv(output_path, index=False)
    print(f"Saved cleaned data to {output_path}")
    print(metadata)


if __name__ == "__main__":
    main()
