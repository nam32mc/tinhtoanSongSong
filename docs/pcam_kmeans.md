# Thiết kế Song song hóa theo Quy trình PCAM — Chủ đề 6: K-Means Song song

## 1. Mô tả Bài toán & Mô hình Toán học
Cho tập dữ liệu $X = \{x_0, x_1, \dots, x_{N-1}\} \subset \mathbb{R}^D$ gồm $N$ điểm trong không gian $D$ chiều và số cụm $K$ ($1 \le K \le N$). Thuật toán phân cụm **K-Means (Lloyd's Algorithm)** tìm tập $K$ tâm cụm $C = \{c_0, c_1, \dots, c_{K-1}\}$ và phép gán nhãn $y_i \in \{0, \dots, K-1\}$ sao cho cực tiểu hóa hàm mục tiêu **Inertia / WCSS (Within-Cluster Sum of Squares / SSE)**:

$$J = \sum_{j=0}^{K-1} \sum_{y_i = j} \|x_i - c_j\|_2^2 = \sum_{i=0}^{N-1} \sum_{d=0}^{D-1} (x_{i,d} - c_{y_i, d})^2$$

> **Tối ưu tính toán:** Sử dụng trực tiếp khoảng cách bình phương Euclid $\|x_i - c_j\|_2^2$ thay vì khai căn `std::sqrt()` vì hàm $f(u) = \sqrt{u}$ đồng biến trên $[0, +\infty)$, giúp giảm đáng kể chi phí phép toán dấu phẩy động mà vẫn giữ nguyên kết quả gán cụm.

Cấu trúc lưu trữ dữ liệu được thiết kế dạng **mảng phẳng liền kề (Flat Contiguous Array)** `data[i * D + d]` kích thước $N \times D$ thay vì `vector<vector<double>>` để tối ưu tính cục bộ bộ nhớ đệm (*spatial cache locality*) và giảm chi phí cấp phát bộ nhớ động.

---

## 2. Thiết kế theo Quy trình 4 Bước PCAM (Ian Foster)

### Bước 1: Partitioning (Phân rã bài toán)
Áp dụng kỹ thuật **Phân rã miền dữ liệu (Domain Decomposition)** theo chỉ số điểm dữ liệu $i \in \{0, \dots, N-1\}$ (do $N \gg K, D$):

1. **Pha 0 — Khởi tạo tâm cụm (`init_centroids`):**
   - Với **Random (Forgy):** Chọn ngẫu nhiên $K$ chỉ số phân biệt bằng bộ sinh xác định `std::mt19937_64` (chi phí $O(K \cdot D)$, chạy tuần tự rất nhanh).
   - Với **K-Means++:** Lặp $K-1$ bước, mỗi bước tính khoảng cách bình phương nhỏ nhất $D(x_i)^2 = \min_{0 \le m < c} \|x_i - c_m\|_2^2$ cho từng điểm $i \in [0, N-1]$ — đây là **$N$ tác vụ độc lập hoàn toàn**, có thể phân rã song song trực tiếp.
2. **Pha 1 — Gán cụm (`Assignment Phase`, chiếm ~85–95% thời gian):**
   - Mỗi điểm $x_i$ ($i = 0 \dots N-1$) tạo thành một tác vụ mịn độc lập: tính $K$ khoảng cách tới $C$, chọn nhãn $best\_cluster = \arg\min_j \|x_i - c_j\|_2^2$, cập nhật `labels[i]`, ghi nhận `changed_i ∈ {0, 1}` và đóng góp `min_dist_i` vào Inertia $J$.
   - Độ phức tạp một vòng lặp: $O(N \cdot K \cdot D)$.
3. **Pha 2 — Cập nhật tâm cụm (`Update Phase`):**
   - Mỗi điểm $x_i$ với nhãn $c = y_i$ đóng góp tọa độ vào tổng cụm `sum[c][0..D-1]` và tăng bộ đếm `count[c]`.
   - Sau khi cộng dồn xong, cập nhật $K$ tâm mới $c_j = \text{sum}[j] / \text{count}[j]$ (với trường hợp cụm rỗng `count[j] == 0`, giữ nguyên vị trí tâm cũ để tránh chia cho 0 / `NaN`).

---

### Bước 2: Communication (Phân tích giao tiếp & tranh chấp dữ liệu)
Trên mô hình bộ nhớ chia sẻ (**Shared Memory — OpenMP**), giao tiếp diễn ra thông qua vùng nhớ chung và đồng bộ hóa:

| Pha | Dữ liệu đọc chung (Read-Only) | Dữ liệu ghi / Xung đột (Race Condition) | Cơ chế đồng bộ |
| :--- | :--- | :--- | :--- |
| **K-Means++** | Tập điểm `data`, tâm mới nhất `c_last` | Tổng trọng số $\sum D(x_i)^2$ | `reduction(+:total_dist)` |
| **Pha 1: Gán cụm** | Tập điểm `data`, mảng tâm `centroids` ($K \times D$) | Ghi `labels[i]` (độc lập theo $i$); cộng biến `changed` và `inertia` | `reduction(+:changed, inertia)` |
| **Pha 2: Cập nhật tâm** | Tập điểm `data`, mảng `labels` | **Tranh chấp ghi nghiêm trọng** vào `global_sums[K*D]` và `global_counts[K]` | So sánh **3 phương án** bên dưới |

**So sánh 3 phương án xử lý tranh chấp ở Pha 2 (trọng tâm Chủ đề 6):**
1. **`omp_atomic` (Đối chứng tranh chấp cao):** Mỗi luồng cập nhật trực tiếp vào `global_sums[c * D + d]` và `global_counts[c]` bằng `#pragma omp atomic`. Khi nhiều luồng cùng cập nhật $K$ cụm nhỏ, xảy ra tranh chấp cache-line (*cache coherence traffic*) rất nặng.
2. **`omp_critical` (Local accumulation + khóa vùng găng):** Mỗi luồng cộng vào mảng cục bộ `local_sums`, `local_counts`, sau đó dùng `#pragma omp critical` gộp vào `global`. Giảm khóa từ $N \cdot D$ lần xuống còn $T$ lần, nhưng thứ tự luồng vào `critical` không cố định nên phép cộng `double` có thể lệch nhỏ giữa các lần chạy.
3. **`omp_local_det` (Phương án tối ưu chính — Lock-free & Xác định 100%):** Cấp phát mảng cục bộ theo từng luồng `thread_sums[tid]` và `thread_counts[tid]` **một lần duy nhất bên ngoài vòng lặp `iter`**, mỗi luồng cộng độc lập hoàn toàn không khóa, sau rào chắn đồng bộ tiến hành cộng gộp tuần tự theo đúng thứ tự `tid = 0, 1, ..., T-1`. Kết quả đảm bảo **xác định 100% (deterministic)** và tránh hoàn toàn chi phí cấp phát heap lặp lại.

---

### Bước 3: Agglomeration (Gộp tác vụ & Tối ưu bộ nhớ)
* **Gộp theo khối (Chunking):** Thay vì quản lý $N$ tác vụ nhỏ lẻ, OpenMP gộp thành các khối liên tiếp giao cho $T$ luồng thông qua các chiến lược lập lịch:
  - `schedule(static)`: Chia đều $N / T$ phần tử liên tiếp cho mỗi luồng → tối đa hóa cache locality và chi phí điều phối nhỏ nhất.
  - `schedule(dynamic, chunk)` và `schedule(guided)`: Khảo sát đối chứng khả năng cân bằng tải động (đặc biệt hữu ích trên kiến trúc CPU không đồng nhất P-core / E-core).
* **Chống False Sharing (Chia sẻ giả):** Trong phương án `omp_local_det`, cấu trúc bộ đệm cục bộ của từng luồng được căn chỉnh theo đường cache **64 bytes (`alignas(64)`)** để hai luồng chạy trên hai nhân khác nhau không bao giờ ghi đè chung một cache line.
* **Hợp nhất pha / Giảm overhead đồng bộ:** Tái sử dụng bộ nhớ đệm đã cấp phát trước vòng lặp `iter` để loại bỏ chi phí cấp phát/giải phóng `std::vector` ở mỗi bước lặp.

---

### Bước 4: Mapping (Ánh xạ lên phần cứng thực tế)
* **Phần cứng thực nghiệm:** CPU **12th Gen Intel Core i5-12500H** gồm **12 nhân vật lý** (kiến trúc lai Alder Lake: **4 P-cores** hiệu năng cao hỗ trợ Hyper-Threading + **8 E-cores** tiết kiệm điện) = **16 luồng logic**, RAM 32 GB, Windows 11, biên dịch `g++ 13.2.0` với `-std=c++17 -O3 -fopenmp`.
* **Phân tích ánh xạ theo số luồng $T \in \{1, 2, 4, 8, 12, 16\}$:**
  - $T \in \{1, 2, 4\}$: Các luồng được OS ưu tiên ánh xạ lên **4 P-cores** → tốc độ tăng gần tuyến tính (*near-linear speedup*).
  - $T \in \{8, 12\}$: Các luồng tràn sang **8 E-cores** (IPC và xung nhịp thấp hơn P-core) → tốc độ vẫn tăng mạnh nhưng hiệu suất $E_p = S_p / T$ bắt đầu giảm do tính không đồng nhất (*heterogeneity*); chiến lược `guided`/`dynamic` có thể giảm hiện tượng luồng trên P-core phải chờ luồng trên E-core tại barrier.
  - $T = 16$: Bão hòa toàn bộ 16 luồng logic (Hyper-Threading trên 4 P-cores + 8 E-cores), hiệu suất bị giới hạn bởi tài nguyên thực thi chia sẻ và băng thông bộ nhớ khi $D$ nhỏ.
* **Ảnh hưởng của $D$ và $K$:** Khi $D$ tăng ($2 \to 8 \to 32$) hoặc $K$ tăng ($8 \to 16 \to 64$), mật độ tính toán (*compute-to-memory ratio*) của Pha 1 tăng theo $O(N \cdot K \cdot D)$ trong khi chi phí đồng bộ chỉ tăng nhẹ theo $O(T \cdot K \cdot D)$, giúp Speedup cải thiện rõ rệt.
