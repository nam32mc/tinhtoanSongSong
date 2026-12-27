# Khai báo Sử dụng AI (AI_USAGE)

## 1. Đoạn chat tìm hiểu đề & chia việc — Đỗ Hoàng Lịch (Nhóm trưởng)

- **Thời gian:** 28/11/2026 – 30/11/2026 | **Công cụ:** ChatGPT
- **Prompt:** Yêu cầu AI đọc đề bài (A1: tích vô hướng 2 vector, A2 Chủ đề 6: K-Means song song) và nêu các kiến thức cần nắm về OpenMP, PCAM và thuật toán.
- **AI:** Tóm tắt các khái niệm chính (4 bước PCAM, `omp parallel for`, `reduction`, false sharing, tránh race condition ở bước cập nhật tâm K-Means, cách đo lặp nhiều lần lấy median/IQR) rồi hỏi đã sẵn sàng làm dự án chưa.
- **Prompt:** Yêu cầu gợi ý khung thư mục dự án và phân chia công việc hợp lý cho 2 thành viên.
- **AI:** Đề xuất cấu trúc thư mục (`src/`, `docs/`, `tests/`, `scripts/`, `results/`, `report/`) và chia module cho 2 người.
- **Áp dụng & kiểm chứng:** Nhóm giữ khung thư mục, tự điều chỉnh lại phân công theo thế mạnh từng người và đối chiếu đủ đầu mục theo yêu cầu Mục B.1.

---

## 2. Đoạn chat hỗ trợ code & biểu đồ — Đỗ Hoàng Lịch

- **Công cụ:** Gemini (Antigravity — trình soạn thảo tích hợp agent)

### Ngày 01/12/2026 – 02/12/2026

- **Prompt:** Gửi khung `kmeans.hpp`, `kmeans_data.cpp`, `kmeans_seq.cpp` vừa viết hỏi tổ chức mảng phẳng `N * D` và cách xử lý cụm rỗng như vậy đã ổn chưa.
- **AI:** Góp ý giữ mảng phẳng, khi cụm rỗng thì chọn điểm xa tâm nhất làm tâm mới để tránh `NaN`.
- **Prompt:** Chạy thử `dot_product_omp.cpp` thấy kết quả bị lệch rất nhỏ so với bản tuần tự, hỏi nguyên nhân và cách khắc phục false sharing ở `local_padded`.
- **AI:** Giải thích sai số làm tròn dấu phẩy động IEEE 754 khi cộng khác thứ tự, gợi ý kiểm tra theo sai số tương đối `< 1e-9` và thêm `alignas(64)`.
- **Prompt:** Nhờ viết khung benchmark (`src/dot_product/main.cpp`) và bộ test (`tests/test_dot_product.cpp`) dựa trên các hàm `dot_product_seq`, `dot_product_omp` đã có sẵn.
- **AI:** Sinh khung benchmark chạy lặp 7 lần xuất CSV và các test biên / đối chiếu tuần tự với song song.
- **Áp dụng & kiểm chứng:** Tự chỉnh các cỡ $N \in \{1\text{M}, 10\text{M}, 50\text{M}, 100\text{M}\}$, biên dịch `-Wall -Wextra` sạch và chạy `test_dot_product.exe` PASS 100%.

### Ngày 04/12/2026

- **Prompt:** Đưa file CSV kết quả thực đo nhờ viết script `scripts/plot_charts.py` vẽ biểu đồ và hỗ trợ dựng bảng LaTeX Chương 1.
- **AI:** Viết script `matplotlib` đọc trực tiếp CSV và khung bảng `booktabs`.
- **Áp dụng & kiểm chứng:** Tự chỉnh nhãn tiếng Việt, thang log cho `omp_atomic` và đối chiếu từng con số với file CSV thực đo.

---

## 3. Đoạn chat hỗ trợ code & báo cáo — Trần Sơn Nam

- **Công cụ:** Gemini (Antigravity — trình soạn thảo tích hợp agent)

### Ngày 30/11/2026 – 03/12/2026

- **Prompt:** Nhờ gợi ý khung `timer_stats.hpp` dùng `std::chrono` để đo thời gian và tính median, min, max, IQR, std.
- **AI:** Đưa khung helper đo thời gian và các hàm thống kê cơ bản.
- **Prompt:** Chạy `kmeans_omp.cpp` bản đầu bị sai kết quả so với tuần tự, hỏi sao chạy song song lại báo lệch nhãn và lỗi ở đâu.
- **AI:** Chỉ ra lỗi race condition do nhiều luồng cộng trực tiếp vào `new_centroids` và `counts`, gợi ý mỗi luồng cộng vào mảng cục bộ rồi gộp lại.
- **Prompt:** Nhờ viết khung benchmark 4 trục (`src/kmeans/main.cpp`), bộ test (`tests/test_kmeans.cpp`) và các file `.bat` dựa trên các hàm K-Means đã có sẵn.
- **AI:** Sinh khung benchmark tách pha (`init`, `assign`, `update`), xuất CSV và script `.bat`.
- **Áp dụng & kiểm chứng:** Tự chọn cấu hình khảo sát ($N, D, K$, Random vs K-Means++), chạy thực nghiệm trên máy và xác nhận `test_kmeans.exe` PASS 100%, `0 mismatches`.

### Ngày 07/12/2026 & 27/12/2026

- **Prompt:** Nhờ chỉnh benchmark thêm mốc 24 và 32 luồng để quan sát điểm bão hòa, cập nhật `plot_charts.py` và dựng khung LaTeX `report/main.tex` cùng bảng số liệu Chương 2 từ CSV mới đo.
- **AI:** Cập nhật mốc luồng trong benchmark/biểu đồ và dựng khung trang bìa, mục lục, bảng số liệu.
- **Áp dụng & kiểm chứng:** Tự rút gọn `kmeans_omp.cpp` (mảng cục bộ + `#pragma omp critical`), chạy lại toàn bộ benchmark, đối chiếu số liệu bảng khớp 100% CSV và biên dịch `report/main.pdf` không lỗi.

---

## 4. Kiểm tra đối chiếu toàn bộ dự án với yêu cầu đề bài — Sơn Nam

- **Thời gian:** 27/12/2026 | **Công cụ:** Gemini (Antigravity — trình soạn thảo tích hợp agent)
- **Prompt:** Đưa file PDF yêu cầu đồ án nhờ kiểm tra lại toàn bộ repo Git và báo cáo `report/main.pdf` xem đã đầy đủ chưa, còn sai sót hay thiếu mục nào không.
- **AI:** Đối chiếu từng mục trong đề với repo và báo cáo, chỉ ra các chỗ còn thiếu/lỗi cần hoàn thiện (slide trình bày, điền MSSV/username TV2, bổ sung chi tiết `AI_USAGE.md`, sửa tràn lề Bảng 1 trong `report/main.tex`, cập nhật phiên bản thư viện trong `environment.txt`).
- **Áp dụng & kiểm chứng:** Nhóm rà soát lại danh sách các điểm thiếu và tiến hành bổ sung, chỉnh sửa trước khi hoàn thiện bản nộp cuối.

---

## Tuyên bố

Nhóm chịu trách nhiệm về tính đúng đắn, bản quyền, số liệu thực nghiệm và mọi nội dung đã nộp.
