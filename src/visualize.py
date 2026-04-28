from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from config import ADMISSION_COMBINATIONS, FIGURE_DIR, PROVINCE_COL, SUBJECT_LABELS, SUBJECTS


plt.style.use("seaborn-v0_8-whitegrid")


def _save(fig: plt.Figure, output_path: Path) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_subject_distributions(df: pd.DataFrame, output_dir: Path = FIGURE_DIR, sample_size: int = 200_000) -> list[Path]:
    paths = []
    for subject in SUBJECTS:
        if subject not in df.columns:
            continue
        data = df[subject].dropna()
        if len(data) > sample_size:
            data = data.sample(sample_size, random_state=42)
        fig, ax = plt.subplots(figsize=(8, 4.5))
        sns.histplot(data, bins=41, kde=True, ax=ax, color="#2f6f8f")
        ax.set_title(f"Phan phoi diem {SUBJECT_LABELS.get(subject, subject)}")
        ax.set_xlabel("Diem")
        ax.set_ylabel("So thi sinh")
        paths.append(_save(fig, output_dir / f"hist_{subject}.png"))
    return paths


def plot_subject_boxplot(df: pd.DataFrame, output_dir: Path = FIGURE_DIR, sample_size: int = 200_000) -> Path:
    available = [subject for subject in SUBJECTS if subject in df.columns]
    data = df[available]
    if len(data) > sample_size:
        data = data.sample(sample_size, random_state=42)
    long_df = data.melt(var_name="subject", value_name="score").dropna()
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.boxplot(data=long_df, x="subject", y="score", ax=ax, color="#80b1d3")
    ax.set_title("Boxplot so sanh diem cac mon")
    ax.set_xlabel("Mon")
    ax.set_ylabel("Diem")
    ax.tick_params(axis="x", rotation=30)
    return _save(fig, output_dir / "boxplot_subjects.png")


def plot_province_bar(province_stats: pd.DataFrame, output_dir: Path = FIGURE_DIR) -> Path | None:
    if province_stats.empty:
        return None
    top_bottom = pd.concat([province_stats.head(10), province_stats.tail(10)])
    fig, ax = plt.subplots(figsize=(10, 7))
    sns.barplot(data=top_bottom, y=PROVINCE_COL, x="mean_score", hue=top_bottom.index < 10, dodge=False, palette=["#d95f02", "#1b9e77"], ax=ax)
    ax.get_legend().remove()
    ax.set_title("Top 10 va Bottom 10 tinh/thanh theo diem trung binh")
    ax.set_xlabel("Diem trung binh")
    ax.set_ylabel("Tinh/thanh")
    return _save(fig, output_dir / "province_top_bottom.png")


def plot_correlation_heatmap(corr: pd.DataFrame, output_dir: Path = FIGURE_DIR) -> Path:
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="vlag", center=0, square=True, ax=ax)
    ax.set_title("Correlation heatmap giua cac mon")
    return _save(fig, output_dir / "correlation_heatmap.png")


def plot_combination_distributions(df: pd.DataFrame, output_dir: Path = FIGURE_DIR, sample_size: int = 200_000) -> Path:
    combo_cols = [combo for combo in ADMISSION_COMBINATIONS if combo in df.columns]
    data = df[combo_cols]
    if len(data) > sample_size:
        data = data.sample(sample_size, random_state=42)
    long_df = data.melt(var_name="combination", value_name="score").dropna()
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.kdeplot(data=long_df, x="score", hue="combination", common_norm=False, ax=ax)
    ax.set_title("Phan phoi diem cac to hop xet tuyen")
    ax.set_xlabel("Tong diem")
    ax.set_ylabel("Mat do")
    return _save(fig, output_dir / "combination_distributions.png")
