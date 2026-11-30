# Đồ án Lập trình Tính toán Song song (2026-1)

Kho lưu trữ mã nguồn, bộ kiểm thử, dữ liệu thực nghiệm, báo cáo và slide cho đồ án môn học **Lập trình Tính toán Song song (2026-1)**.

## 1. Nội dung đồ án
- **Bài chung (A1):** Tính tích vô hướng của 2 vector (tuần tự & song song OpenMP với các phương án `reduction`, `local_padded`, `atomic` và các chiến lược lập lịch `static`, `dynamic`, `guided`).
- **Bài riêng (A2 — Chủ đề 6):** Thuật toán phân cụm **K-Means song song** ($D$ chiều, khởi tạo `Random` & `K-Means++`, so sánh 3 phương án xử lý tranh chấp `omp_atomic`, `omp_critical`, `omp_local_det`, báo cáo thời gian tách phạm vi và chất lượng hội tụ Inertia/SSE).

## 2. Cấu trúc thư mục
```text
.
├── docs/              # Tài liệu thiết kế theo quy trình PCAM (A1 & A2)
├── src/
│   ├── common/        # Thư viện đo thời gian tách phạm vi, thống kê (median/IQR/std) & ghi CSV
│   ├── dot_product/   # Mã nguồn tuần tự và song song OpenMP cho Bài A1
│   └── kmeans/        # Mã nguồn tuần tự và song song OpenMP cho Chủ đề 6 (K-Means)
├── data/              # Dữ liệu mẫu nhỏ có đáp án kiểm chứng
├── tests/             # Bộ kiểm thử đơn vị và tích hợp (tuần tự vs song song)
├── scripts/           # Script build, chạy test, chạy benchmark, sinh dữ liệu lớn & vẽ biểu đồ
├── results/           # Thông tin môi trường, bảng CSV kết quả thô/tổng hợp & biểu đồ
├── report/            # Mã nguồn LaTeX và bản PDF báo cáo
├── slides/            # Mã nguồn LaTeX Beamer và bản PDF slide trình bày
├── AI_USAGE.md        # Khai báo minh bạch việc sử dụng AI (Mục B.2)
└── CONTRIBUTIONS.md   # Phân công và đóng góp của từng thành viên
```

## 3. Yêu cầu môi trường
- **Trình biên dịch C++:** MinGW-W64 `g++` hỗ trợ C++17 và OpenMP (khuyến nghị `g++ 13.2.0`, cờ chuẩn `-std=c++17 -O3 -fopenmp -Wall -Wextra`).
- **Python 3:** `numpy`, `pandas`, `matplotlib` (để sinh dữ liệu lớn và vẽ biểu đồ từ CSV).
- **LaTeX:** MiKTeX / TeX Live (`pdflatex` / `latexmk`) để biên dịch báo cáo và slide PDF.

## 4. Hướng dẫn tái lập (Đang cập nhật theo tiến độ)
1. **Biên dịch:** `scripts\build.bat` *(sẽ bổ sung ở Commit #8)*
2. **Chạy kiểm thử:** `scripts\run_tests.bat` *(sẽ bổ sung ở Commit #8)*
3. **Chạy thí nghiệm đo hiệu năng:** `scripts\run_benchmarks.bat` *(sẽ bổ sung ở Commit #8)*
4. **Vẽ biểu đồ từ CSV:** `python scripts/plot_charts.py` *(sẽ bổ sung ở Commit #10)*
