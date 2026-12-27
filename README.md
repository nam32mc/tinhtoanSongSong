# Đồ án Lập trình Tính toán Song song (2026-1)

Kho lưu trữ mã nguồn, bộ kiểm thử, dữ liệu thực nghiệm và báo cáo cho đồ án môn học **Lập trình Tính toán Song song (2026-1)**.

## 1. Nội dung đồ án
- **Bài chung (A1):** Tính tích vô hướng của 2 vector (tuần tự & song song OpenMP với các phương án `reduction`, `local_padded`, `atomic` và các chiến lược lập lịch `static`, `dynamic`, `guided`).
- **Bài riêng (A2 — Chủ đề 6):** Thuật toán phân cụm **K-Means song song** ($D$ chiều, khởi tạo `Random` & `K-Means++` song song, gán cụm song song với `reduction`, xử lý race condition ở pha cập nhật tâm bằng tích lũy cục bộ + `#pragma omp critical`, đo thời gian tách pha và chất lượng hội tụ Inertia/SSE).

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
├── scripts/           # Script build, chạy test, chạy benchmark & vẽ biểu đồ từ CSV
├── results/           # Thông tin môi trường, bảng CSV kết quả thô/tổng hợp & biểu đồ 300 DPI
├── report/            # Mã nguồn LaTeX (main.tex, content/*.tex, references.bib) & bản PDF báo cáo
├── slides/            # Slide trình bày báo cáo (dot-product.pdf, slides_KMeans.pdf)
├── AI_USAGE.md        # Khai báo minh bạch việc sử dụng AI (Mục B.2)
└── CONTRIBUTIONS.md   # Phân công và đóng góp của từng thành viên
```

## 3. Yêu cầu môi trường
- **Trình biên dịch C++:** MinGW-W64 `g++` hỗ trợ C++17 và OpenMP (khuyến nghị `g++ 13.2.0`, cờ chuẩn `-std=c++17 -O3 -fopenmp -Wall -Wextra`).
- **Python 3:** `numpy`, `pandas`, `matplotlib` (để vẽ biểu đồ tự động từ CSV).
- **LaTeX:** MiKTeX / TeX Live (`pdflatex` + `bibtex`) để biên dịch báo cáo PDF.

## 4. Hướng dẫn tái lập
1. **Biên dịch toàn bộ (4 file trong `build/`):**
   ```bat
   scripts\build.bat
   ```
2. **Chạy bộ kiểm thử tự động (A1 & A2):**
   ```bat
   scripts\run_tests.bat
   ```
3. **Chạy benchmark đo hiệu năng (thêm `--quick` để chạy nhanh kiểm tra):**
   ```bat
   scripts\run_benchmarks.bat
   ```
4. **Vẽ toàn bộ biểu đồ 300 DPI từ CSV:**
   ```bat
   python scripts\plot_charts.py
   ```
5. **Biên dịch báo cáo LaTeX:**
   ```bat
   cd report
   pdflatex main.tex && bibtex main && pdflatex main.tex && pdflatex main.tex
   ```
