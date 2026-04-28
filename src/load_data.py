from __future__ import annotations

import argparse
import re
import unicodedata
from pathlib import Path

import pandas as pd

from config import (
    COLUMN_ALIASES,
    DEFAULT_DATA_PATH,
    ORIGINAL_PROVINCE_COL,
    PROVINCE_CODE_COL,
    PROVINCE_COL,
    PROVINCE_MAP,
    PROVINCE_MERGE_2025,
)


def slugify_column(value: object) -> str:
    text = str(value).strip().lower()
    text = re.sub(r"\s+", "_", text)
    text = text.replace("-", "_")
    text = re.sub(r"_+", "_", text)
    return text.strip("_")


def ascii_text(value: object) -> str:
    text = str(value)
    text = unicodedata.normalize("NFKD", text)
    text = "".join(char for char in text if not unicodedata.combining(char))
    return text.replace("Đ", "D").replace("đ", "d")


def standardize_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    renamed = {}
    for column in df.columns:
        slug = slugify_column(column)
        ascii_slug = slugify_column(ascii_text(column))
        renamed[column] = COLUMN_ALIASES.get(slug, COLUMN_ALIASES.get(ascii_slug, ascii_slug))
    df = df.rename(columns=renamed)
    df = df.loc[:, ~df.columns.duplicated()]
    return df


def add_province_from_sbd(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if "sbd" not in df.columns:
        return df

    sbd = df["sbd"].astype("string").str.replace(r"\.0$", "", regex=True).str.strip()
    province_code = sbd.str.zfill(8).str[:2]
    original_province = province_code.map(PROVINCE_MAP).fillna("Unknown")
    df[PROVINCE_CODE_COL] = province_code
    df[ORIGINAL_PROVINCE_COL] = original_province
    df[PROVINCE_COL] = original_province.map(PROVINCE_MERGE_2025).fillna(original_province)
    return df


def load_exam_data(path: str | Path = DEFAULT_DATA_PATH, sheet_name: str | int | None = None) -> pd.DataFrame:
    path = Path(path)
    suffix = path.suffix.lower()

    if suffix == ".csv":
        df = pd.read_csv(path)
    elif suffix in {".xlsx", ".xls"}:
        if sheet_name is None:
            sheets = pd.read_excel(path, sheet_name=None)
            frames = [frame for frame in sheets.values() if not frame.empty]
            df = pd.concat(frames, ignore_index=True)
        else:
            df = pd.read_excel(path, sheet_name=sheet_name)
    elif suffix == ".parquet":
        df = pd.read_parquet(path)
    else:
        raise ValueError(f"Unsupported file type: {path.suffix}")

    df = standardize_columns(df)
    df = add_province_from_sbd(df)
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="Load and standardize THPT exam data.")
    parser.add_argument("--input", default=str(DEFAULT_DATA_PATH), help="Input CSV, Excel, or Parquet file")
    parser.add_argument("--output", help="Optional standardized CSV output path")
    args = parser.parse_args()

    df = load_exam_data(args.input)
    print(df.info())
    print(df.head().to_string())

    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(output_path, index=False)
        print(f"Saved standardized data to {output_path}")


if __name__ == "__main__":
    main()
