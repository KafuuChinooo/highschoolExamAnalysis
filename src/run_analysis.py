from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from advanced import run_clustering, run_pca
from clean_data import clean_exam_data, subject_participation
from config import DEFAULT_DATA_PATH, FIGURE_DIR, OUTPUT_DIR, TABLE_DIR
from eda import (
    combination_statistics,
    correlation_matrix,
    generate_insights,
    outlier_summary,
    province_statistics,
    subject_statistics,
    top_bottom_students,
)
from features import add_features
from load_data import load_exam_data
from visualize import (
    plot_cluster_profiles,
    plot_cluster_subject_bars,
    plot_combination_distributions,
    plot_correlation_heatmap,
    plot_province_bar,
    plot_subject_boxplot,
    plot_subject_distributions,
)


def save_table(df: pd.DataFrame, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, encoding="utf-8-sig")
    return path


def run_pipeline(data_path: str | Path = DEFAULT_DATA_PATH) -> dict:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    raw = load_exam_data(data_path)
    cleaned, cleaning_report = clean_exam_data(raw)
    df = add_features(cleaned)

    stats = subject_statistics(df)
    participation = subject_participation(df)
    provinces = province_statistics(df)
    combos = combination_statistics(df)
    corr = correlation_matrix(df)
    top, bottom, top_bottom_pattern = top_bottom_students(df)
    outliers, outlier_rows = outlier_summary(df)
    clustered_sample, cluster_profile = run_clustering(df)
    pca_df, pca_explained = run_pca(df)

    insights = generate_insights(stats, provinces, combos, corr, outliers)

    table_paths = {
        "cleaned_sample": save_table(df.head(1000), TABLE_DIR / "cleaned_sample.csv"),
        "subject_stats": save_table(stats, TABLE_DIR / "subject_stats.csv"),
        "participation": save_table(participation, TABLE_DIR / "participation.csv"),
        "province_stats": save_table(provinces, TABLE_DIR / "province_stats.csv"),
        "combination_stats": save_table(combos, TABLE_DIR / "combination_stats.csv"),
        "correlation": save_table(corr.reset_index().rename(columns={"index": "subject"}), TABLE_DIR / "correlation.csv"),
        "top_bottom_pattern": save_table(top_bottom_pattern, TABLE_DIR / "top_bottom_pattern.csv"),
        "outliers": save_table(outliers, TABLE_DIR / "outliers.csv"),
        "outlier_rows_sample": save_table(outlier_rows.head(1000), TABLE_DIR / "outlier_rows_sample.csv"),
        "cluster_profile": save_table(cluster_profile, TABLE_DIR / "cluster_profile.csv"),
        "pca_explained": save_table(pca_explained, TABLE_DIR / "pca_explained.csv"),
        "pca_sample": save_table(pca_df.head(10000), TABLE_DIR / "pca_sample.csv"),
    }

    figure_paths = [str(path) for path in plot_subject_distributions(df)]
    figure_paths.append(str(plot_subject_boxplot(df)))
    province_fig = plot_province_bar(provinces)
    if province_fig is not None:
        figure_paths.append(str(province_fig))
    figure_paths.append(str(plot_correlation_heatmap(corr)))
    figure_paths.append(str(plot_combination_distributions(df)))
    figure_paths.append(str(plot_cluster_profiles(cluster_profile)))
    figure_paths.append(str(plot_cluster_subject_bars(cluster_profile)))

    summary = {
        "data_path": str(Path(data_path).resolve()),
        "shape": {"rows": int(df.shape[0]), "columns": int(df.shape[1])},
        "cleaning_report": cleaning_report,
        "insights": insights,
        "table_paths": {key: str(path) for key, path in table_paths.items()},
        "figure_paths": figure_paths,
    }
    summary_path = OUTPUT_DIR / "analysis_summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the complete THPT score analysis pipeline.")
    parser.add_argument("--data", default=str(DEFAULT_DATA_PATH), help="Path to input data")
    args = parser.parse_args()
    summary = run_pipeline(args.data)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
