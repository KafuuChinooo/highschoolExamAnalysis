from __future__ import annotations

import pandas as pd

from config import ADMISSION_COMBINATIONS, SUBJECTS


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    available_subjects = [subject for subject in SUBJECTS if subject in df.columns]

    for combo_name, subjects in ADMISSION_COMBINATIONS.items():
        present = [subject for subject in subjects if subject in df.columns]
        if len(present) == len(subjects):
            df[combo_name] = df[present].sum(axis=1, min_count=len(subjects))

    if available_subjects:
        scores = df[available_subjects]
        df["num_subjects_taken"] = scores.notna().sum(axis=1)
        df["num_subjects_above_8"] = scores.ge(8).sum(axis=1)
        df["num_subjects_below_5"] = scores.lt(5).sum(axis=1)
        df["average_score"] = scores.mean(axis=1)
        df["score_std"] = scores.std(axis=1)
        df["profile_type"] = "Can bang"
        df.loc[(df["average_score"] >= 8) & (df["score_std"] <= 1.0), "profile_type"] = "Gioi deu"
        df.loc[(df["average_score"] >= 7) & (df["score_std"] > 1.5), "profile_type"] = "Lech mon"
        df.loc[df["average_score"] < 5, "profile_type"] = "Can ho tro"

    return df
