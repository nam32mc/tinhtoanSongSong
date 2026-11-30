# Phân công & Đóng góp Thành viên (CONTRIBUTIONS)

## 1. Thông tin nhóm
| Vai trò | Họ và tên | MSSV | Tài khoản GitHub | Tỷ lệ đóng góp dự kiến |
| :---: | :--- | :---: | :--- | :---: |
| **TV1** | Trần Sơn Nam | 20237370 | `nam32mc` | 50% |
| **TV2** | Đỗ Hoàng Lịch | *(cập nhật MSSV)* | *(cập nhật username)* | 50% |

## 2. Phân công theo module & tệp nguồn
- **TV1 (Trần Sơn Nam):**
  - Khung dự án, `.gitignore`, `src/common/timer_stats.hpp`.
  - Bài chung A1: `src/dot_product/dot_product.hpp`, `dot_product_seq.cpp`.
  - Bài riêng A2 (Chủ đề 6 — K-Means): `src/kmeans/kmeans_omp.cpp` (`omp_atomic`, `omp_critical`, `omp_local_det`, song song K-Means++, schedule), `src/kmeans/main.cpp` (benchmark 5 trục).
  - Kiểm thử & Script: `data/sample_kmeans_2d.csv`, `tests/test_kmeans.cpp`, `scripts/generate_data.py`, `scripts/build.bat`, `scripts/run_tests.bat`, `scripts/run_benchmarks.bat`.
  - Tài liệu & Báo cáo: `docs/pcam_kmeans.md`, Chương 2 Báo cáo (K-Means), Slide K-Means & Kết luận.
- **TV2 (Đỗ Hoàng Lịch):**
  - Bài chung A1: `src/dot_product/dot_product_omp.cpp` (`omp_reduction`, `omp_local_padded`, `omp_atomic`, schedule), `src/dot_product/main.cpp`, `data/sample_dot.csv`, `tests/test_dot_product.cpp`.
  - Bài riêng A2 (Chủ đề 6 — K-Means): `src/kmeans/kmeans.hpp`, `src/kmeans/kmeans_data.cpp`, `src/kmeans/kmeans_seq.cpp` ($D$ chiều, Random & K-Means++, xử lý cụm rỗng, Inertia/SSE).
  - Trực quan hóa: `scripts/plot_charts.py` (đọc CSV tự động, vẽ biểu đồ 300 DPI kèm IQR error bar).
  - Tài liệu & Báo cáo: `docs/pcam_dot_product.md`, Chương 1 Báo cáo (Dot Product), Kết luận, Slide Tổng quan & A1.
- **Cả 2 thành viên:**
  - Tự cập nhật phần mình trong `AI_USAGE.md`, `CONTRIBUTIONS.md`, `README.md` và review Pull Request chéo trên GitHub.

## 3. Nhật ký đóng góp thực tế theo Commit / PR
| Commit / PR | Thành viên | Tóm tắt nội dung |
| :--- | :---: | :--- |
| Commit #1 | TV1 | Khởi tạo cấu trúc dự án, `.gitignore`, khung tài liệu và `src/common/timer_stats.hpp`. |
