# Phân công & Đóng góp Thành viên (CONTRIBUTIONS)

## 1. Thông tin nhóm
| Vai trò | Họ và tên | MSSV | Tài khoản GitHub | Tỷ lệ đóng góp |
| :---: | :--- | :---: | :--- | :---: |
| **TV1** | Trần Sơn Nam | 20237370 | `nam32mc` | 50% |
| **TV2** | Đỗ Hoàng Lịch | *(cập nhật MSSV)* | *(cập nhật username)* | 50% |

## 2. Phân công theo module & tệp nguồn
- **TV1 (Trần Sơn Nam):**
  - Khung dự án, `.gitignore`, `src/common/timer_stats.hpp`.
  - Bài chung A1: `src/dot_product/dot_product.hpp`, `src/dot_product/dot_product_seq.cpp`.
  - Bài riêng A2 (Chủ đề 6 — K-Means): `src/kmeans/kmeans_omp.cpp` (K-Means++ song song, gán cụm `reduction`, cập nhật tâm cục bộ + `critical`), `src/kmeans/main.cpp` (benchmark 4 trục).
  - Kiểm thử & Script: `data/sample_kmeans_2d.csv`, `tests/test_kmeans.cpp`, `scripts/build.bat`, `scripts/run_tests.bat`, `scripts/run_benchmarks.bat`.
  - Tài liệu & Báo cáo: `docs/pcam_kmeans.md`, Chương 2 Báo cáo (`report/content/chuong2_kmeans.tex`), tổng hợp `report/main.tex`.
- **TV2 (Đỗ Hoàng Lịch):**
  - Bài chung A1: `src/dot_product/dot_product_omp.cpp` (`omp_reduction`, `omp_local_padded`, `omp_atomic`, schedule), `src/dot_product/main.cpp`, `data/sample_dot.csv`, `tests/test_dot_product.cpp`.
  - Bài riêng A2 (Chủ đề 6 — K-Means): `src/kmeans/kmeans.hpp`, `src/kmeans/kmeans_data.cpp`, `src/kmeans/kmeans_seq.cpp` ($D$ chiều, Random & K-Means++, xử lý cụm rỗng, Inertia/SSE).
  - Trực quan hóa: `scripts/plot_charts.py` (đọc CSV tự động, vẽ biểu đồ 300 DPI kèm IQR error bar).
  - Tài liệu & Báo cáo: `docs/pcam_dot_product.md`, Chương 1 Báo cáo (`report/content/chuong1_dot_product.tex`), Kết luận (`report/content/ketluan.tex`) và `report/references.bib`.

## 3. Nhật ký đóng góp theo mốc chính
| Mốc / Commit | Thành viên | Tóm tắt nội dung |
| :--- | :---: | :--- |
| Khởi tạo (`1ff2e31`) | TV1 | Khởi tạo cấu trúc dự án, `.gitignore`, khung tài liệu và `src/common/timer_stats.hpp`. |
| Bài A1 tuần tự & PCAM A2 (`a7d9932`) | TV1 | Cài đặt `dot_product_seq.cpp`, `dot_product.hpp` và viết thiết kế `docs/pcam_kmeans.md`. |
| PCAM A1 & dữ liệu/tuần tự A2 (`5340bd9`, `3354f5e`) | TV2 | Viết `docs/pcam_dot_product.md`, cài đặt `kmeans.hpp`, `kmeans_data.cpp`, `kmeans_seq.cpp`. |
| Bài A1 OpenMP & Test (`dc6412c`, `1f696eb`) | TV2 | Cài đặt `dot_product_omp.cpp`, `src/dot_product/main.cpp` và `tests/test_dot_product.cpp`. |
| Bài A2 OpenMP, Test & Benchmark (`e2552f7`, `822c58a`, `c0d58b1`) | TV1 | Cài đặt `kmeans_omp.cpp`, `src/kmeans/main.cpp`, `tests/test_kmeans.cpp`, các script `.bat` và chạy thực nghiệm. |
| Biểu đồ & Báo cáo Chương 1 (`25d7913`, `a4414c8`) | TV2 | Viết `scripts/plot_charts.py`, sinh biểu đồ 300 DPI, viết Chương 1, Kết luận và `references.bib`. |
| Rút gọn K-Means & Hoàn thiện báo cáo (`ffa1733`, `d87d5dd`, bản cuối) | TV1 | Rút gọn `kmeans_omp.cpp`, dọn `kmeans/main.cpp` & scripts, đồng bộ `plot_charts.py`, chạy lại benchmark K-Means, cập nhật docs và hoàn thiện Chương 2 + `report/main.tex`. |
