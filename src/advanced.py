from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from config import ADMISSION_COMBINATIONS, SUBJECTS


STEM_SUBJECTS = ["toan", "vat_li", "hoa_hoc", "sinh_hoc"]
SOCIAL_SCIENCE_SUBJECTS = ["ngu_van", "lich_su", "dia_li", "gdcd"]
STEM_TRACK_SUBJECTS = ["vat_li", "hoa_hoc", "sinh_hoc"]
SOCIAL_TRACK_SUBJECTS = ["lich_su", "dia_li", "gdcd"]


def _mean_existing(row: pd.Series, columns: list[str]) -> float:
    values = [row[col] for col in columns if col in row.index and pd.notna(row[col])]
    return float(np.mean(values)) if values else np.nan


def _classify_cluster(row: pd.Series) -> str:
    overall = row.get("overall_mean", np.nan)
    gap = row.get("stem_social_gap", np.nan)
    english = row.get("ngoai_ngu", np.nan)
    stem_track_rate = row.get("stem_track_taken_rate", np.nan)
    social_track_rate = row.get("social_track_taken_rate", np.nan)

    if pd.notna(stem_track_rate) and pd.notna(social_track_rate):
        if stem_track_rate >= 0.6 and social_track_rate < 0.2:
            return "STEM-track moderate performers" if overall < 6.3 else "STEM-track applicants"

    if pd.notna(overall) and overall < 6.0:
        if pd.notna(english) and english < 4.5:
            return "Lower overall / low English"
        return "Lower overall performers"
    if pd.notna(stem_track_rate) and pd.notna(social_track_rate):
        if social_track_rate >= 0.6 and stem_track_rate < 0.2:
            return "Social-science oriented"
    if pd.notna(gap) and gap >= 0.7:
        return "STEM-oriented"
    if pd.notna(gap) and gap <= -0.7:
        return "Social-science oriented"
    if pd.notna(overall) and overall >= 7.2:
        return "High balanced performers"
    return "Balanced / mixed profile"


def run_clustering(df: pd.DataFrame, n_clusters: int = 4, sample_size: int = 200_000) -> tuple[pd.DataFrame, pd.DataFrame]:
    available = [subject for subject in SUBJECTS if subject in df.columns]
    combo_cols = [combo for combo in ADMISSION_COMBINATIONS if combo in df.columns]
    data = df[available].copy()
    valid = data[data.notna().any(axis=1)]
    sample = valid.sample(min(sample_size, len(valid)), random_state=42) if len(valid) else valid

    pipeline = make_pipeline(
        SimpleImputer(strategy="mean"),
        StandardScaler(),
        KMeans(n_clusters=n_clusters, random_state=42, n_init=10),
    )
    labels = pipeline.fit_predict(sample)
    clustered_sample = df.loc[sample.index, available + combo_cols].copy()
    clustered_sample["cluster"] = labels

    grouped = clustered_sample.groupby("cluster")
    subject_means = grouped[available].mean()
    subject_taken_rates = grouped[available].apply(lambda part: part.notna().mean()).add_suffix("_taken_rate")
    profile_parts = [subject_means, subject_taken_rates, grouped.size().rename("num_students")]

    if combo_cols:
        combo_means = grouped[combo_cols].mean().add_suffix("_mean")
        profile_parts.append(combo_means)

    profile = pd.concat(profile_parts, axis=1).reset_index()
    profile["overall_mean"] = profile[available].mean(axis=1)
    profile["stem_mean"] = profile.apply(lambda row: _mean_existing(row, STEM_SUBJECTS), axis=1)
    profile["social_science_mean"] = profile.apply(lambda row: _mean_existing(row, SOCIAL_SCIENCE_SUBJECTS), axis=1)
    profile["stem_social_gap"] = profile["stem_mean"] - profile["social_science_mean"]
    profile["stem_track_taken_rate"] = profile.apply(
        lambda row: _mean_existing(row, [f"{subject}_taken_rate" for subject in STEM_TRACK_SUBJECTS]),
        axis=1,
    )
    profile["social_track_taken_rate"] = profile.apply(
        lambda row: _mean_existing(row, [f"{subject}_taken_rate" for subject in SOCIAL_TRACK_SUBJECTS]),
        axis=1,
    )
    profile["dominant_pattern"] = profile[available].idxmax(axis=1)
    profile["weakest_subject"] = profile[available].idxmin(axis=1)
    if combo_cols:
        combo_mean_cols = [f"{combo}_mean" for combo in combo_cols]
        profile["best_combination"] = profile[combo_mean_cols].idxmax(axis=1).str.replace("_mean", "", regex=False)
    else:
        profile["best_combination"] = pd.NA
    profile["archetype"] = profile.apply(_classify_cluster, axis=1)
    profile = profile.sort_values("num_students", ascending=False).reset_index(drop=True)
    return clustered_sample, profile


def run_pca(df: pd.DataFrame, sample_size: int = 200_000) -> tuple[pd.DataFrame, pd.DataFrame]:
    available = [subject for subject in SUBJECTS if subject in df.columns]
    data = df[available].copy()
    valid = data[data.notna().any(axis=1)]
    sample = valid.sample(min(sample_size, len(valid)), random_state=42) if len(valid) else valid

    preprocessing = make_pipeline(SimpleImputer(strategy="mean"), StandardScaler())
    matrix = preprocessing.fit_transform(sample)
    pca = PCA(n_components=2, random_state=42)
    components = pca.fit_transform(matrix)
    pca_df = pd.DataFrame(components, columns=["PC1", "PC2"], index=sample.index)
    explained = pd.DataFrame(
        {
            "component": ["PC1", "PC2"],
            "explained_variance_ratio": pca.explained_variance_ratio_,
        }
    )
    return pca_df, explained
