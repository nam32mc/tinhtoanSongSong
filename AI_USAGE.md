# Khai báo Sử dụng AI (AI_USAGE)

Tài liệu này ghi nhận trung thực việc sử dụng công cụ AI hỗ trợ trong quá trình thực hiện đồ án môn **Lập trình Tính toán Song song (2026-1)** theo yêu cầu Mục B.2.

## Lịch sử sử dụng

### 1. Hỗ trợ xây dựng khung benchmark, bộ kiểm thử và script vẽ biểu đồ
- **Thời gian:** 12/2026
- **Người sử dụng:** Nhóm 21 (TV1: Trần Sơn Nam, TV2: Đỗ Hoàng Lịch)
- **Công cụ/mô hình:** Trợ lý AI lập trình (LLM)
- **Mục đích:** Gợi ý cấu trúc thư mục dự án, khung thư viện đo thời gian (`timer_stats.hpp`), các test case biên cho Dot Product & K-Means và script vẽ biểu đồ matplotlib từ CSV (`scripts/plot_charts.py`).
- **Phần đã sử dụng & chỉnh sửa của nhóm:** Nhóm tự thiết kế thuật toán song song hóa, chủ động rút gọn phần cài đặt OpenMP của K-Means (`src/kmeans/kmeans_omp.cpp`) và `src/kmeans/main.cpp` cho gọn gàng, trực diện, dễ bảo trì; loại bỏ các phần dư thừa không cần thiết.
- **Kiểm chứng:** Biên dịch sạch với `g++ -std=c++17 -O3 -fopenmp -Wall -Wextra`, chạy 100% PASS toàn bộ test tự động (`scripts\run_tests.bat`) và đối chiếu 0 mismatches so với bản tuần tự.

### 2. Hỗ trợ rà soát đồng bộ mã nguồn, thực nghiệm và định dạng báo cáo LaTeX
- **Thời gian:** 12/2026
- **Người sử dụng:** TV1 (Trần Sơn Nam)
- **Công cụ/mô hình:** Trợ lý AI lập trình (LLM)
- **Mục đích:** Rà soát sự nhất quán giữa mã nguồn K-Means sau khi rút gọn với `scripts/plot_charts.py`, chạy lại thực nghiệm K-Means, biên soạn khung LaTeX Chương 2 (`report/content/chuong2_kmeans.tex`), `report/main.tex` và cập nhật lại tài liệu cho khớp số liệu thực đo.
- **Kiểm chứng:** Toàn bộ số liệu trong bảng và văn bản báo cáo được đối chiếu 100% từ file `results/dot_product_summary.csv` và `results/kmeans_summary.csv` chạy trực tiếp trên máy; biên dịch thành công ra `report/main.pdf` không có lỗi hay cảnh báo thiếu tham chiếu.

## Tuyên bố
Nhóm chịu trách nhiệm hoàn toàn về tính đúng đắn của mã nguồn, kết quả thực nghiệm thực đo trên phần cứng, bản quyền và mọi nội dung đã nộp.
