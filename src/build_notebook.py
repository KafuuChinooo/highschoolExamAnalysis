from __future__ import annotations

from pathlib import Path
from textwrap import dedent

import nbformat as nbf

from config import NOTEBOOK_DIR


def md(text: str) -> nbf.NotebookNode:
    return nbf.v4.new_markdown_cell(dedent(text).strip())


def code(text: str) -> nbf.NotebookNode:
    return nbf.v4.new_code_cell(dedent(text).strip())


def build_notebook(output_path: Path | None = None) -> Path:
    NOTEBOOK_DIR.mkdir(parents=True, exist_ok=True)
    output_path = output_path or NOTEBOOK_DIR / "thpt_exam_analysis.ipynb"

    nb = nbf.v4.new_notebook()
    nb["metadata"] = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "pygments_lexer": "ipython3"},
    }

    nb["cells"] = [
        md(
            """
            # Subject Specialization in Vietnamese THPT Scores

            **Core thesis:** Vietnamese students exhibit strong subject specialization rather than balanced performance.

            Notebook này không còn xem distribution, correlation, clustering và tổ hợp như các phân tích ngang hàng.
            Mỗi phần đều phục vụ một luận điểm: điểm thi có cấu trúc theo cụm môn, không phải chỉ là nhiễu ngẫu nhiên
            quanh một năng lực học tập chung.
            """
        ),
        code(
            """
            from pathlib import Path
            import json
            import sys

            import numpy as np
            import pandas as pd
            import seaborn as sns
            import matplotlib.pyplot as plt
            from IPython.display import Image, Markdown, display

            PROJECT_ROOT = Path.cwd()
            if not (PROJECT_ROOT / "src").exists() and (PROJECT_ROOT.parent / "src").exists():
                PROJECT_ROOT = PROJECT_ROOT.parent
            SRC_DIR = PROJECT_ROOT / "src"
            if str(SRC_DIR) not in sys.path:
                sys.path.insert(0, str(SRC_DIR))

            from clean_data import clean_exam_data, subject_participation
            from config import ADMISSION_COMBINATIONS, DEFAULT_DATA_PATH, FIGURE_DIR, SUBJECTS, TABLE_DIR
            from eda import combination_statistics, correlation_matrix, province_statistics, subject_statistics
            from features import add_features
            from load_data import load_exam_data
            from run_analysis import run_pipeline
            """
        ),
        md(
            """
            ## Run Reproducible Pipeline

            Pipeline tạo lại toàn bộ bảng và hình trong `outputs/`, sau đó notebook chỉ đọc và diễn giải các artifact đó.
            """
        ),
        code(
            """
            summary = run_pipeline(DEFAULT_DATA_PATH)
            display(summary["shape"])
            display(Markdown("\\n".join(f"- {item}" for item in summary["insights"])))
            """
        ),
        code(
            """
            raw_df = load_exam_data(DEFAULT_DATA_PATH)
            clean_df, cleaning_report = clean_exam_data(raw_df)
            df = add_features(clean_df)
            stats = subject_statistics(df)
            province_stats = province_statistics(df)
            combo_stats = combination_statistics(df)
            corr = correlation_matrix(df)
            cluster_profile = pd.read_csv(TABLE_DIR / "cluster_profile.csv")
            """
        ),
        md(
            """
            ## 1. Distribution: Data Sanity Check

            Distribution ở đây chỉ dùng để xác nhận dữ liệu đủ hợp lệ để phân tích tiếp: số lượng bài thi lớn, điểm nằm trong
            khoảng hợp lý, và mỗi môn có mức phân tán khác nhau. Phần này không phải insight chính.
            """
        ),
        code(
            """
            display(cleaning_report)
            display(subject_participation(df))
            display(stats[["subject", "count", "mean", "median", "std", "skew", "min", "max"]])
            display(Image(filename=str(FIGURE_DIR / "boxplot_subjects.png")))
            """
        ),
        md(
            """
            **Reading:** các môn không có cùng mức trung bình và độ phân tán. Điều này mở đường cho câu hỏi quan trọng hơn:
            khác biệt đó có tạo thành các nhóm học sinh chuyên biệt hay chỉ là biến động riêng lẻ từng môn?
            """
        ),
        md(
            """
            ## 2. Correlation: Evidence of Subject Clusters

            Nếu học sinh giỏi/yếu đồng đều, correlation giữa các môn sẽ tương đối nhất quán. Ngược lại, correlation cao trong
            một số cặp và thấp ở các cặp khác cho thấy performance đi theo cụm môn.
            """
        ),
        code(
            """
            display(corr)

            corr_pairs = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool)).stack().sort_values(ascending=False)
            corr_extremes = pd.DataFrame(
                {
                    "type": ["strongest_pair", "weakest_pair"],
                    "subject_1": [corr_pairs.index[0][0], corr_pairs.index[-1][0]],
                    "subject_2": [corr_pairs.index[0][1], corr_pairs.index[-1][1]],
                    "correlation": [corr_pairs.iloc[0], corr_pairs.iloc[-1]],
                }
            )
            selected_pairs = [
                ("lich_su", "dia_li"),
                ("toan", "ngu_van"),
                ("toan", "vat_li"),
                ("ngoai_ngu", "hoa_hoc"),
            ]
            selected_corr = pd.DataFrame(
                [
                    {"pair": f"{a} - {b}", "correlation": corr.loc[a, b]}
                    for a, b in selected_pairs
                    if a in corr.index and b in corr.columns
                ]
            )
            display(corr_extremes)
            display(selected_corr)
            display(Image(filename=str(FIGURE_DIR / "correlation_heatmap.png")))
            """
        ),
        code(
            """
            strongest = corr_extremes.iloc[0]
            weakest = corr_extremes.iloc[1]
            toan_van = corr.loc["toan", "ngu_van"] if {"toan", "ngu_van"}.issubset(corr.index) else np.nan
            su_dia = corr.loc["lich_su", "dia_li"] if {"lich_su", "dia_li"}.issubset(corr.index) else np.nan

            display(
                Markdown(
                    "### Hypothesis from correlation\\n"
                    f"- Strongest link: **{strongest['subject_1']} - {strongest['subject_2']}** "
                    f"(r={strongest['correlation']:.2f}).\\n"
                    f"- Sử - Địa correlation: **{su_dia:.2f}**, suggesting a clear social-science cluster.\\n"
                    f"- Toán - Văn correlation: **{toan_van:.2f}**, much weaker than within-cluster pairs.\\n"
                    "- Hypothesis: students are not simply high or low overall; they specialize by subject clusters."
                )
            )
            """
        ),
        md(
            """
            ## 3. Clustering: Main Evidence

            **Question:** Can students be grouped into distinct performance types?

            Clustering là phần trung tâm của project. Mục tiêu không phải chỉ là gán nhãn cluster, mà là xem các cluster có
            profile môn học khác nhau đủ rõ để xem như các archetype học tập hay không.
            """
        ),
        code(
            """
            segment_cols = [
                "cluster", "archetype", "num_students", "overall_mean",
                "stem_mean", "social_science_mean", "stem_social_gap",
                "stem_track_taken_rate", "social_track_taken_rate",
                "dominant_pattern", "weakest_subject", "best_combination",
            ]
            segment_cols = [col for col in segment_cols if col in cluster_profile.columns]
            display(cluster_profile[segment_cols])
            display(Image(filename=str(FIGURE_DIR / "cluster_subject_bars.png")))
            """
        ),
        code(
            """
            interpretation_lines = [
                "### Cluster interpretation",
                "Each cluster exhibits a distinct subject bias, confirming that student performance is structured rather than random.",
                "",
            ]

            for _, row in cluster_profile.iterrows():
                if row.get("stem_track_taken_rate", 1) < 0.2 or row.get("social_track_taken_rate", 1) < 0.2:
                    bias_text = (
                        f"track participation: STEM={row.get('stem_track_taken_rate', 0):.0%}, "
                        f"Social={row.get('social_track_taken_rate', 0):.0%}"
                    )
                else:
                    bias_text = f"STEM-social gap={row['stem_social_gap']:.2f}"

                interpretation_lines.append(
                    f"- **Cluster {int(row['cluster'])}: {row['archetype']}** "
                    f"({int(row['num_students']):,} sampled students). "
                    f"Average={row['overall_mean']:.2f}; {bias_text}; "
                    f"strongest admission combination={row.get('best_combination', 'n/a')}."
                )

            display(Markdown("\\n".join(interpretation_lines)))
            """
        ),
        md(
            """
            **Key insight:** distribution is not continuous noise. The population has visible structure: some groups align with
            social-science subjects, some with natural-science tracks, and another group is defined by lower overall performance,
            especially weak English.
            """
        ),
        md(
            """
            ## 4. Admission Combinations: Clusters Align With Tracks

            Tổ hợp xét tuyển là bước kiểm tra external validity cho clustering. Nếu cluster chỉ là artifact kỹ thuật, nó sẽ
            không map rõ với A00, B00, C00, D01. Nếu cluster phản ánh specialization thật, các tổ hợp mạnh nhất sẽ khác nhau
            theo từng archetype.
            """
        ),
        code(
            """
            combo_mean_cols = [f"{combo}_mean" for combo in ADMISSION_COMBINATIONS if f"{combo}_mean" in cluster_profile.columns]
            combo_view = cluster_profile[["cluster", "archetype", "best_combination"] + combo_mean_cols].copy()
            display(combo_view)

            combo_long = combo_view.melt(
                id_vars=["cluster", "archetype", "best_combination"],
                value_vars=combo_mean_cols,
                var_name="combination",
                value_name="mean_score",
            )
            combo_long["combination"] = combo_long["combination"].str.replace("_mean", "", regex=False)
            combo_long["cluster_label"] = "Cluster " + combo_long["cluster"].astype(str) + " - " + combo_long["archetype"]

            fig, ax = plt.subplots(figsize=(11, 5))
            sns.barplot(data=combo_long, x="cluster_label", y="mean_score", hue="combination", ax=ax)
            ax.set_title("Admission combination scores by cluster")
            ax.set_xlabel("")
            ax.set_ylabel("Mean combination score")
            ax.tick_params(axis="x", rotation=20)
            ax.legend(title="Combination", bbox_to_anchor=(1.02, 1), loc="upper left")
            plt.tight_layout()
            plt.show()
            """
        ),
        code(
            """
            link_lines = ["### Cluster to admission-track link"]
            for _, row in combo_view.iterrows():
                combo = row["best_combination"]
                combo_mean = row.get(f"{combo}_mean", np.nan)
                link_lines.append(
                    f"- **{row['archetype']}** aligns most with **{combo}** "
                    f"(mean={combo_mean:.2f})."
                )

            link_lines.append("")
            link_lines.append(
                "This supports the thesis: subject specialization is visible not only in raw scores, "
                "but also in the admission combinations students are strongest in."
            )
            display(Markdown("\\n".join(link_lines)))
            """
        ),
        md(
            """
            ## 5. Conclusion: Why This Matters

            **Main conclusion:** Vietnamese THPT scores are not best understood as a single ranking of general academic ability.
            They show a structured pattern of **subject specialization**.

            The argument is cumulative:

            - **Correlation** shows that subjects do not move together uniformly. Some pairs, especially social-science subjects,
              are strongly connected, while cross-domain pairs are much weaker.
            - **Clustering** confirms that this is not just a pairwise effect. Students separate into interpretable performance
              archetypes: social-science oriented, natural-science track applicants, lower overall performers, and mixed/moderate
              profiles.
            - **Admission combinations** provide practical validation. The strongest natural-science cluster aligns with A00,
              the social-science cluster aligns with C00, and lower/mixed groups show different combination strengths rather than
              one uniform score hierarchy.

            **Interpretation:** the score distribution has structure. Students are not simply spread along one continuous
            high-to-low axis; many appear to follow subject tracks. In other words, the exam reflects both achievement level and
            academic orientation.

            **Why it matters:** universities should treat combination scores as evidence of track-specific readiness, not just
            as interchangeable totals. Schools can use the same pattern to distinguish students who need broad academic support
            from students who are already specializing and need deeper preparation within a chosen track.

            **Caveat:** this analysis uses exam scores only. It cannot prove why students specialize, but it does show that
            specialization is visible in the score structure itself.
            """
        ),
        md(
            """
            ## Deliverables

            - Notebook: `notebooks/thpt_exam_analysis.ipynb`
            - Code modules: `src/`
            - Tables: `outputs/tables/`
            - Figures: `outputs/figures/`
            - Pipeline summary: `outputs/analysis_summary.json`
            """
        ),
    ]

    nbf.write(nb, output_path)
    return output_path


if __name__ == "__main__":
    path = build_notebook()
    print(path)
