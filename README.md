# THPT Exam Score Analysis

Portfolio project phân tích dữ liệu điểm thi THPT tại Việt Nam, tập trung vào làm sạch dữ liệu, thống kê mô tả, trực quan hóa, phân tích tổ hợp xét tuyển, phát hiện ngoại lệ và phân cụm thí sinh.

## Mục tiêu

- Chuẩn hóa dữ liệu điểm thi theo môn, mã tỉnh/thành và tổ hợp xét tuyển.
- Khám phá phân phối điểm theo từng môn và theo địa phương.
- So sánh các tổ hợp phổ biến như A00, A01, B00, C00 và D01.
- Tìm các mẫu điểm bất thường, nhóm thí sinh nổi bật và quan hệ tương quan giữa các môn.
- Tạo notebook, bảng kết quả và biểu đồ có thể dùng trực tiếp cho portfolio.

## Dữ liệu

Repo bao gồm dữ liệu điểm thi trong thư mục `Data/`, trong đó pipeline mặc định sử dụng:

- `Data/diem_thi_thpt_2024.csv`
- `Data/diem_thi_thpt_2023.csv`
- `Data/diem_thi_thpt_2022.csv`
- `Data/20250715-ketquathi-ct2018a.xlsx`

Pipeline hiện xử lý tập 2024 với 1,061,605 dòng và 25 cột sau khi tạo thêm đặc trưng.

## Phương pháp

- Data loading và chuẩn hóa tên cột.
- Làm sạch điểm thi, kiểm tra duplicate, điểm ngoài khoảng hợp lệ và missing values.
- Feature engineering: điểm trung bình, số môn dự thi, tổ hợp xét tuyển.
- EDA: thống kê từng môn, thống kê địa phương, tương quan, top/bottom students.
- Outlier analysis bằng IQR và z-score.
- Machine learning exploration bằng KMeans clustering và PCA.
- Visualization bằng Matplotlib/Seaborn.

## Kết quả nổi bật

- Môn có điểm trung bình thấp nhất trong dữ liệu 2024 là `ngoai_ngu` với mean khoảng 5.52.
- Môn có điểm trung bình cao nhất là `gdcd` với mean khoảng 8.16.
- Tỉnh/thành có điểm trung bình cao nhất là `Tinh Ninh Binh`; thấp nhất là `Tinh Ha Giang`.
- Tổ hợp có điểm trung bình cao nhất là `C00`.
- Cặp môn tương quan mạnh nhất là `lich_su` và `dia_li`.

Chi tiết kết quả được lưu tại `outputs/analysis_summary.json`, `outputs/tables/` và `outputs/figures/`.

## Cấu trúc repo

```text
.
├── Data/                    # Raw datasets
├── notebooks/               # Notebook phân tích hoàn chỉnh
├── outputs/
│   ├── figures/             # Biểu đồ xuất ra từ pipeline
│   ├── tables/              # Bảng thống kê và mẫu dữ liệu sau xử lý
│   └── analysis_summary.json
├── src/
│   ├── load_data.py
│   ├── clean_data.py
│   ├── features.py
│   ├── eda.py
│   ├── visualize.py
│   ├── advanced.py
│   └── run_analysis.py
└── requirements.txt
```

## Cách chạy

Tạo môi trường Python và cài dependency:

```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

Chạy toàn bộ pipeline với dữ liệu mặc định:

```bash
python src/run_analysis.py
```

Hoặc chỉ định file dữ liệu khác:

```bash
python src/run_analysis.py --data Data/diem_thi_thpt_2023.csv
```

Mở notebook:

```bash
jupyter notebook notebooks/thpt_exam_analysis.ipynb
```

## Hình ảnh mẫu

![Correlation heatmap](outputs/figures/correlation_heatmap.png)

![Combination distributions](outputs/figures/combination_distributions.png)

![Province top bottom](outputs/figures/province_top_bottom.png)

## Tech stack

Python, Pandas, NumPy, Scikit-learn, Matplotlib, Seaborn, Jupyter Notebook.
