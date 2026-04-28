from __future__ import annotations

import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from config import SUBJECTS


def run_clustering(df: pd.DataFrame, n_clusters: int = 4, sample_size: int = 200_000) -> tuple[pd.DataFrame, pd.DataFrame]:
    available = [subject for subject in SUBJECTS if subject in df.columns]
    data = df[available].copy()
    valid = data[data.notna().any(axis=1)]
    sample = valid.sample(min(sample_size, len(valid)), random_state=42) if len(valid) else valid

    pipeline = make_pipeline(
        SimpleImputer(strategy="mean"),
        StandardScaler(),
        KMeans(n_clusters=n_clusters, random_state=42, n_init=10),
    )
    labels = pipeline.fit_predict(sample)
    clustered_sample = sample.copy()
    clustered_sample["cluster"] = labels

    profile = (
        clustered_sample.groupby("cluster")[available]
        .mean()
        .assign(num_students=clustered_sample.groupby("cluster").size())
        .reset_index()
    )
    profile["dominant_pattern"] = profile[available].idxmax(axis=1)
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
