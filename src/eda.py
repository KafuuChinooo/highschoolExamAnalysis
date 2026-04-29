from __future__ import annotations

import numpy as np
import pandas as pd

from config import ADMISSION_COMBINATIONS, PROVINCE_COL, SUBJECTS


def subject_statistics(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for subject in SUBJECTS:
        if subject not in df.columns:
            continue
        series = df[subject].dropna()
        rows.append(
            {
                "subject": subject,
                "count": int(series.count()),
                "mean": series.mean(),
                "median": series.median(),
                "std": series.std(),
                "variance": series.var(),
                "skew": series.skew(),
                "q1": series.quantile(0.25),
                "q3": series.quantile(0.75),
                "iqr": series.quantile(0.75) - series.quantile(0.25),
                "min": series.min(),
                "max": series.max(),
            }
        )
    return pd.DataFrame(rows).sort_values("mean", ascending=False)


def province_statistics(df: pd.DataFrame, min_students: int = 100) -> pd.DataFrame:
    available_subjects = [subject for subject in SUBJECTS if subject in df.columns]
    if PROVINCE_COL not in df.columns or not available_subjects:
        return pd.DataFrame()

    temp = df[[PROVINCE_COL] + available_subjects].copy()
    temp["overall_mean"] = temp[available_subjects].mean(axis=1)
    grouped = (
        temp.groupby(PROVINCE_COL)
        .agg(num_students=("overall_mean", "count"), mean_score=("overall_mean", "mean"), std_score=("overall_mean", "std"))
        .query("num_students >= @min_students")
        .sort_values("mean_score", ascending=False)
        .reset_index()
    )
    grouped["z_mean_score"] = (grouped["mean_score"] - grouped["mean_score"].mean()) / grouped["mean_score"].std()
    return grouped


def combination_statistics(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for combo_name in ADMISSION_COMBINATIONS:
        if combo_name not in df.columns:
            continue
        series = df[combo_name].dropna()
        rows.append(
            {
                "combination": combo_name,
                "subjects": " + ".join(ADMISSION_COMBINATIONS[combo_name]),
                "count": int(series.count()),
                "mean": series.mean(),
                "median": series.median(),
                "std": series.std(),
                "q90": series.quantile(0.90),
                "q95": series.quantile(0.95),
                "max": series.max(),
            }
        )
    return pd.DataFrame(rows).sort_values("mean", ascending=False)


def correlation_matrix(df: pd.DataFrame) -> pd.DataFrame:
    available_subjects = [subject for subject in SUBJECTS if subject in df.columns]
    return df[available_subjects].corr()


def top_bottom_students(df: pd.DataFrame, pct: float = 0.01) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    available_subjects = [subject for subject in SUBJECTS if subject in df.columns]
    score_col = "average_score"
    if score_col not in df.columns:
        temp = df.copy()
        temp[score_col] = temp[available_subjects].mean(axis=1)
    else:
        temp = df.copy()

    valid = temp[temp[score_col].notna()]
    n = max(int(len(valid) * pct), 1)
    top = valid.nlargest(n, score_col)
    bottom = valid.nsmallest(n, score_col)
    pattern = pd.DataFrame(
        {
            "group": ["top_1_percent", "bottom_1_percent"],
            "num_students": [len(top), len(bottom)],
            "average_score": [top[score_col].mean(), bottom[score_col].mean()],
            "avg_subjects_taken": [top[available_subjects].notna().sum(axis=1).mean(), bottom[available_subjects].notna().sum(axis=1).mean()],
            **{
                f"mean_{subject}": [top[subject].mean(), bottom[subject].mean()]
                for subject in available_subjects
            },
        }
    )
    return top, bottom, pattern


def outlier_summary(df: pd.DataFrame, z_threshold: float = 3.0) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    masks = []
    for subject in SUBJECTS:
        if subject not in df.columns:
            continue
        series = df[subject]
        valid = series.dropna()
        q1, q3 = valid.quantile([0.25, 0.75])
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        iqr_mask = series.notna() & ((series < lower) | (series > upper))
        std = valid.std()
        z_mask = series.notna() & (std > 0) & ((series - valid.mean()).abs() / std > z_threshold)
        rows.append(
            {
                "subject": subject,
                "iqr_lower": lower,
                "iqr_upper": upper,
                "iqr_outliers": int(iqr_mask.sum()),
                "z_outliers": int(z_mask.sum()),
                "perfect_10": int((series == 10).sum()),
                "diem_liet_lt_1": int((series < 1).sum()),
                "diem_liet_rate": (series < 1).sum() / series.notna().sum() if series.notna().sum() else np.nan,
            }
        )
        masks.append(iqr_mask.rename(subject))

    summary = pd.DataFrame(rows).sort_values("iqr_outliers", ascending=False)
    outlier_mask = pd.concat(masks, axis=1).any(axis=1) if masks else pd.Series(False, index=df.index)
    outlier_rows = df.loc[outlier_mask].copy()
    return summary, outlier_rows


def generate_insights(
    stats: pd.DataFrame,
    province_stats: pd.DataFrame,
    combo_stats: pd.DataFrame,
    corr: pd.DataFrame,
    outliers: pd.DataFrame,
) -> list[str]:
    insights: list[str] = []
    if not stats.empty:
        hardest = stats.sort_values("mean").iloc[0]
        easiest = stats.sort_values("mean", ascending=False).iloc[0]
        most_variable = stats.sort_values("std", ascending=False).iloc[0]
        right_skewed = stats.sort_values("skew", ascending=False).iloc[0]
        left_skewed = stats.sort_values("skew").iloc[0]
        insights.extend(
            [
                f"Mon kho nhat theo diem trung binh la {hardest['subject']} (mean={hardest['mean']:.2f}); mon de nhat la {easiest['subject']} (mean={easiest['mean']:.2f}).",
                f"Mon phan hoa manh nhat theo do lech chuan la {most_variable['subject']} (std={most_variable['std']:.2f}).",
                f"Phan phoi lech phai ro nhat o {right_skewed['subject']} (skew={right_skewed['skew']:.2f}); lech trai ro nhat o {left_skewed['subject']} (skew={left_skewed['skew']:.2f}).",
            ]
        )
    if not province_stats.empty:
        top = province_stats.iloc[0]
        bottom = province_stats.iloc[-1]
        province_gap = top["mean_score"] - bottom["mean_score"]
        province_std = province_stats["mean_score"].std()
        outlier_provinces = province_stats[province_stats["z_mean_score"].abs() > 2][PROVINCE_COL].tolist()
        insights.append(
            f"Tinh/thanh co diem trung binh cao nhat la {top[PROVINCE_COL]} ({top['mean_score']:.2f}); thap nhat la {bottom[PROVINCE_COL]} ({bottom['mean_score']:.2f})."
        )
        insights.append(f"Chenh lech diem trung binh giua tinh/thanh cao nhat va thap nhat la {province_gap:.2f}; std giua cac tinh/thanh la {province_std:.2f}.")
        if outlier_provinces:
            insights.append("Cac tinh/thanh co mean cach xa mat bang chung (|z|>2): " + ", ".join(outlier_provinces[:10]) + ".")
    if not combo_stats.empty:
        best = combo_stats.iloc[0]
        competitive = combo_stats.sort_values("std", ascending=False).iloc[0]
        insights.append(f"To hop co diem trung binh cao nhat la {best['combination']} (mean={best['mean']:.2f}).")
        insights.append(f"To hop co do phan tan cao nhat la {competitive['combination']} (std={competitive['std']:.2f}), ham y canh tranh/phan loai manh hon.")
    if not corr.empty:
        corr_pairs = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool)).stack().sort_values(ascending=False)
        if not corr_pairs.empty:
            strongest_pair = corr_pairs.index[0]
            weakest_pair = corr_pairs.index[-1]
            insights.append(f"Cap mon tuong quan manh nhat la {strongest_pair[0]} va {strongest_pair[1]} (r={corr_pairs.iloc[0]:.2f}).")
            insights.append(f"Cap mon tuong quan yeu nhat la {weakest_pair[0]} va {weakest_pair[1]} (r={corr_pairs.iloc[-1]:.2f}), goi y hoc sinh co xu huong lech theo cum mon.")
    if not outliers.empty:
        max_liet = outliers.sort_values("diem_liet_rate", ascending=False).iloc[0]
        insights.append(f"Ty le diem liet (<1) cao nhat nam o {max_liet['subject']} ({max_liet['diem_liet_rate']:.2%}).")
    return insights
