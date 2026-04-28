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
            # Phân tích điểm thi THPT

            Notebook này thực hiện đầy đủ quy trình: xác định mục tiêu, hiểu dữ liệu, làm sạch,
            EDA, feature engineering, phân tích nâng cao, trực quan hóa và kết luận.

            Dữ liệu mặc định: `Data/diem_thi_thpt_2024.csv`, vì file này khớp trực tiếp với bộ môn
            được yêu cầu: Toán, Văn, Anh, Lý, Hóa, Sinh, Sử, Địa, GDCD. Tỉnh/thành gốc được suy ra từ
            2 chữ số đầu của SBD, sau đó chuẩn hóa sang danh sách tỉnh/thành sau sáp nhập năm 2025.
            """
        ),
        md(
            """
            ## 1. Mục tiêu phân tích

            Các câu hỏi chính:

            - Phân phối điểm từng môn như thế nào?
            - Môn nào có xu hướng dễ/khó và môn nào phân hóa tốt?
            - Có khác biệt đáng kể giữa các tỉnh/thành không?
            - Tổ hợp xét tuyển nào có lợi thế về mặt điểm số?
            - Các môn có tương quan ra sao?
            - Nhóm học sinh top/bottom 1% có pattern gì?
            - Có điểm bất thường hoặc outlier cần kiểm tra không?
            - Tỷ lệ điểm liệt dưới 1 tập trung ở môn nào?
            """
        ),
        code(
            """
            from pathlib import Path
            import json
            import sys

            import pandas as pd
            from IPython.display import Image, Markdown, display

            PROJECT_ROOT = Path.cwd()
            if not (PROJECT_ROOT / "src").exists() and (PROJECT_ROOT.parent / "src").exists():
                PROJECT_ROOT = PROJECT_ROOT.parent
            SRC_DIR = PROJECT_ROOT / "src"
            if str(SRC_DIR) not in sys.path:
                sys.path.insert(0, str(SRC_DIR))

            from clean_data import clean_exam_data, subject_participation
            from config import DEFAULT_DATA_PATH, FIGURE_DIR, OUTPUT_DIR, TABLE_DIR, SUBJECTS
            from eda import (
                combination_statistics,
                correlation_matrix,
                outlier_summary,
                province_statistics,
                subject_statistics,
                top_bottom_students,
            )
            from features import add_features
            from load_data import load_exam_data
            from run_analysis import run_pipeline
            """
        ),
        md("## Chạy pipeline tổng thể"),
        code(
            """
            summary = run_pipeline(DEFAULT_DATA_PATH)
            display(summary["shape"])
            display(Markdown("\\n".join(f"- {item}" for item in summary["insights"])))
            """
        ),
        md("## 2. Data Understanding"),
        code(
            """
            raw_df = load_exam_data(DEFAULT_DATA_PATH)
            print("Shape:", raw_df.shape)
            raw_df.info()
            """
        ),
        code(
            """
            display(raw_df.head())
            display(raw_df[SUBJECTS].describe().T)
            display(pd.DataFrame({"dtype": raw_df.dtypes.astype(str), "missing": raw_df.isna().sum()}))
            """
        ),
        md(
            """
            ## 3. Data Cleaning

            Nguyên tắc:

            - Giữ `NaN` nếu thí sinh không thi môn đó.
            - Điểm ngoài khoảng `[0,10]` được xem là lỗi dữ liệu và chuyển thành `NaN`.
            - Duplicate theo SBD bị loại, giữ bản ghi đầu tiên.
            - Tên tỉnh gốc được lưu ở `province_original`; phân tích chính dùng `province` theo danh sách sáp nhập 2025.
            """
        ),
        code(
            """
            clean_df, cleaning_report = clean_exam_data(raw_df)
            df = add_features(clean_df)
            display(cleaning_report)
            display(subject_participation(df))
            """
        ),
        md("## 4.1. Phân phối điểm từng môn"),
        code(
            """
            stats = subject_statistics(df)
            display(stats)
            for subject in SUBJECTS:
                path = FIGURE_DIR / f"hist_{subject}.png"
                if path.exists():
                    display(Image(filename=str(path)))
            """
        ),
        md(
            """
            Gợi ý đọc insight:

            - `skew > 0`: lệch phải, nhiều điểm thấp hơn và đuôi kéo về phía điểm cao.
            - `skew < 0`: lệch trái, nhiều điểm cao hơn và đuôi kéo về phía điểm thấp.
            - `std` và `iqr` càng lớn thì môn càng có khả năng phân hóa.
            """
        ),
        md("## 4.2. So sánh độ khó các môn"),
        code(
            """
            difficulty = stats.sort_values("mean")[["subject", "mean", "median", "std", "variance", "skew"]]
            display(difficulty)
            display(Image(filename=str(FIGURE_DIR / "boxplot_subjects.png")))
            """
        ),
        md("## 4.3. Phân tích theo tỉnh/thành"),
        code(
            """
            province_stats = province_statistics(df)
            display(province_stats.head(10))
            display(province_stats.tail(10))
            display(province_stats[province_stats["z_mean_score"].abs() > 2])
            display(Image(filename=str(FIGURE_DIR / "province_top_bottom.png")))
            """
        ),
        md("## 4.4. Phân tích tổ hợp xét tuyển"),
        code(
            """
            combo_stats = combination_statistics(df)
            display(combo_stats)
            display(Image(filename=str(FIGURE_DIR / "combination_distributions.png")))
            """
        ),
        md("## 4.5. Correlation Analysis"),
        code(
            """
            corr = correlation_matrix(df)
            display(corr)
            display(Image(filename=str(FIGURE_DIR / "correlation_heatmap.png")))
            """
        ),
        md("## 4.6. Phân tích học sinh giỏi/yếu"),
        code(
            """
            top_1, bottom_1, top_bottom_pattern = top_bottom_students(df)
            display(top_bottom_pattern)
            display(top_1.head())
            display(bottom_1.head())
            """
        ),
        md(
            """
            ## 4.7. Outlier Detection

            Outlier ở đây chỉ là dấu hiệu thống kê cần kiểm tra thêm, không đủ để kết luận gian lận.
            """
        ),
        code(
            """
            outliers, outlier_rows = outlier_summary(df)
            display(outliers)
            display(outlier_rows.head())
            """
        ),
        md("## 4.8. Tỷ lệ điểm liệt (<1)"),
        code(
            """
            liet = outliers[["subject", "diem_liet_lt_1", "diem_liet_rate"]].sort_values("diem_liet_rate", ascending=False)
            display(liet)
            """
        ),
        md("## 5. Feature Engineering"),
        code(
            """
            engineered_columns = [
                "A00", "A01", "B00", "C00", "D01",
                "num_subjects_taken", "num_subjects_above_8",
                "num_subjects_below_5", "average_score", "score_std", "profile_type"
            ]
            display(df[["sbd", "province"] + [col for col in engineered_columns if col in df.columns]].head())
            display(df["profile_type"].value_counts(dropna=False).rename_axis("profile_type").reset_index(name="num_students"))
            """
        ),
        md("## 6. Advanced Analysis: Clustering và PCA"),
        code(
            """
            cluster_profile = pd.read_csv(TABLE_DIR / "cluster_profile.csv")
            pca_explained = pd.read_csv(TABLE_DIR / "pca_explained.csv")
            display(cluster_profile)
            display(pca_explained)
            """
        ),
        md("## 7. Visualization đã tạo"),
        code(
            """
            for path in summary["figure_paths"]:
                print(path)
            """
        ),
        md("## 8-9. Insight và kết luận"),
        code(
            """
            conclusion_lines = [
                "### Insight chính",
                *[f"- {item}" for item in summary["insights"]],
                "",
                "### Kết luận",
            ]

            hardest = stats.sort_values("mean").iloc[0]
            easiest = stats.sort_values("mean", ascending=False).iloc[0]
            strongest_variance = stats.sort_values("std", ascending=False).iloc[0]
            province_gap = province_stats.iloc[0]["mean_score"] - province_stats.iloc[-1]["mean_score"]

            conclusion_lines.extend(
                [
                    f"- Môn khó nhất theo trung bình: **{hardest['subject']}**; môn dễ nhất: **{easiest['subject']}**.",
                    f"- Môn phân hóa tốt nhất theo độ lệch chuẩn: **{strongest_variance['subject']}**.",
                    f"- Chênh lệch top-bottom tỉnh/thành theo điểm trung bình khoảng **{province_gap:.2f} điểm**, cho thấy có khác biệt vùng miền cần phân tích sâu hơn.",
                    "- Gợi ý chính sách: ưu tiên hỗ trợ các địa phương ở nhóm cuối, theo dõi môn có tỷ lệ điểm liệt cao, và dùng các môn có độ phân hóa tốt cho mục tiêu tuyển chọn.",
                    "- Các outlier chỉ nên xem là danh sách kiểm tra dữ liệu/thống kê, không phải bằng chứng gian lận độc lập.",
                ]
            )
            display(Markdown("\\n".join(conclusion_lines)))
            """
        ),
        md(
            """
            ## 10. Deliverables

            - Notebook: `notebooks/thpt_exam_analysis.ipynb`
            - Code module: thư mục `src/`
            - Bảng kết quả: `outputs/tables/`
            - Biểu đồ: `outputs/figures/`
            - Tóm tắt pipeline: `outputs/analysis_summary.json`
            """
        ),
    ]

    nbf.write(nb, output_path)
    return output_path


if __name__ == "__main__":
    path = build_notebook()
    print(path)
