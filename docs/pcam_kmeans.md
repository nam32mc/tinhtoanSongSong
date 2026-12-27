# Thiết kế Song song hóa theo Quy trình PCAM — Chủ đề 6: K-Means Song song

## 1. Mô tả Bài toán & Mô hình Toán học
Cho tập dữ liệu $X = \{x_0, x_1, \dots, x_{N-1}\} \subset \mathbb{R}^D$ gồm $N$ điểm trong không gian $D$ chiều và số cụm $K$ ($1 \le K \le N$). Thuật toán phân cụm **K-Means (Lloyd's Algorithm)** tìm tập $K$ tâm cụm $C = \{c_0, c_1, \dots, c_{K-1}\}$ và phép gán nhãn $y_i \in \{0, \dots, K-1\}$ sao cho cực tiểu hóa hàm mục tiêu **Inertia / WCSS (Within-Cluster Sum of Squares / SSE)**:

$$J = \sum_{j=0}^{K-1} \sum_{y_i = j} \|x_i - c_j\|_2^2 = \sum_{i=0}^{N-1} \sum_{d=0}^{D-1} (x_{i,d} - c_{y_i, d})^2$$

> **Tối ưu tính toán:** Sử dụng trực tiếp khoảng cách bình phương Euclid $\|x_i - c_j\|_2^2$ thay vì khai căn `std::sqrt()` vì hàm $f(u) = \sqrt{u}$ đồng biến trên $[0, +\infty)$, giúp giảm chi phí phép toán dấu phẩy động mà vẫn giữ nguyên kết quả gán cụm.

Cấu trúc lưu trữ dữ liệu được thiết kế dạng **mảng phẳng liền kề (Flat Contiguous Array)** `data[i * D + d]` kích thước $N \times D$ thay vì `vector<vector<double>>` để tối ưu tính cục bộ bộ nhớ đệm (*spatial cache locality*) và giảm chi phí cấp phát bộ nhớ động.

---

## 2. Thiết kế theo Quy trình 4 Bước PCAM (Ian Foster)

### Bước 1: Partitioning (Phân rã bài toán)
Áp dụng kỹ thuật **Phân rã miền dữ liệu (Domain Decomposition)** theo chỉ số điểm dữ liệu $i \in \{0, \dots, N-1\}$ (do $N \gg K, D$):

1. **Pha 0 — Khởi tạo tâm cụm (`init_random` / `init_kmeans_pp`):**
   - Với **Random (Forgy):** Chọn ngẫu nhiên $K$ chỉ số phân biệt bằng bộ sinh xác định `std::mt19937_64` (Fisher-Yates partial shuffle, chi phí nhỏ, chạy tuần tự).
   - Với **K-Means++:** Lặp $K-1$ bước, mỗi bước tính khoảng cách bình phương nhỏ nhất $D(x_i)^2 = \min_{0 \le m < c} \|x_i - c_m\|_2^2$ cho từng điểm $i \in [0, N-1]$ — đây là **$N$ tác vụ độc lập hoàn toàn**, được phân rã song song trực tiếp bằng OpenMP.
2. **Pha 1 — Gán cụm (`Assignment Phase`, chiếm ~85–90% thời gian):**
   - Mỗi điểm $x_i$ ($i = 0 \dots N-1$) tạo thành một tác vụ độc lập: tính $K$ khoảng cách bình phương tới $C$, chọn nhãn $best\_cluster = \arg\min_j \|x_i - c_j\|_2^2$, ghi `labels[i]`, lưu `point_dist_sq[i]` và cộng dồn `best_dist` vào Inertia $J$.
   - Độ phức tạp mỗi vòng lặp: $O(N \cdot K \cdot D)$.
3. **Pha 2 — Cập nhật tâm cụm (`Update Phase`):**
   - Mỗi điểm $x_i$ với nhãn $c = y_i$ đóng góp tọa độ vào tổng cụm `new_centroids[c * D + j]` và tăng bộ đếm `counts[c]`.
   - Sau khi cộng dồn xong, chia trung bình để lấy tâm mới $c_j = \text{sum}[j] / \text{count}[j]$ và kiểm tra điều kiện dừng hội tụ $\max_j \|c_j^{\text{new}} - c_j^{\text{old}}\|_2^2 \le \text{tol}^2$. Nếu cụm bị rỗng (`counts[c] == 0`), chọn điểm xa tâm nhất (theo `point_dist_sq`) làm tâm mới để tránh lỗi chia cho 0 / `NaN`.

---

### Bước 2: Communication (Phân tích giao tiếp & xử lý Race Condition)
Trên mô hình bộ nhớ chia sẻ (**Shared Memory — OpenMP**), giao tiếp diễn ra thông qua vùng nhớ chung và các cơ chế đồng bộ hóa:

| Pha | Dữ liệu đọc chung (Read-Only) | Dữ liệu ghi / Nguy cơ Race Condition | Cơ chế đồng bộ OpenMP |
| :--- | :--- | :--- | :--- |
| **K-Means++** | Tập điểm `data`, tâm mới nhất `last_center` | Ghi độc lập `min_dist_sq[i]`; cộng tổng `sum_dist_sq` | `#pragma omp parallel for reduction(+:sum_dist_sq)` |
| **Pha 1: Gán cụm** | Tập điểm `data`, mảng tâm `centroids` ($K \times D$) | Ghi độc lập `labels[i]`, `point_dist_sq[i]`; cộng `inertia` | `#pragma omp parallel for reduction(+:inertia)` |
| **Pha 2: Cập nhật tâm** | Tập điểm `data`, mảng `labels` | **Tranh chấp ghi trực tiếp** vào `new_centroids[K*D]` và `counts[K]` | **Local Accumulation + `#pragma omp critical`** |
| **Đánh giá Inertia cuối** | Tập điểm `data`, `centroids`, `labels` | Cộng dồn `final_inertia` | `#pragma omp parallel for reduction(+:final_inertia)` |

**Xử lý Race Condition ở Pha 2 (trọng tâm song song hóa K-Means):**
- Nếu nhiều luồng cùng cộng trực tiếp vào mảng chung `new_centroids` và `counts`, sẽ xảy ra xung đột dữ liệu (*race condition*); còn nếu đặt khóa bên trong vòng lặp $N$ điểm thì các luồng phải xếp hàng chờ liên tục, làm mất hiệu quả song song.
- **Giải pháp áp dụng (`Local Accumulation + Critical Merge`):**
  1. Trong vùng `#pragma omp parallel`, mỗi luồng tự khởi tạo mảng cục bộ `local_sums(k * d)` và `local_counts(k)`.
  2. Mỗi luồng quét phần điểm dữ liệu được chia qua `#pragma omp for` và cộng dồn hoàn toàn độc lập trên mảng cục bộ của riêng mình (không khóa, không tranh chấp).
  3. Sau khi quét xong, mỗi luồng gộp mảng cục bộ vào mảng chung `new_centroids` và `counts` trong một khối `#pragma omp critical`. Số lần vào vùng găng giảm từ $O(N \cdot D)$ xuống chỉ còn đúng **$T$ lần** (với kích thước gộp $K \cdot D$ rất nhỏ), giữ mã nguồn gọn gàng, dễ đọc mà vẫn đạt hiệu năng cao.

---

### Bước 3: Agglomeration (Gộp tác vụ & Tối ưu bộ nhớ)
* **Gộp theo khối liên tiếp:** OpenMP tự động gom $N$ phần tử thành các khối liên tiếp (mặc định `static`) giao cho $T$ luồng, đảm bảo mỗi luồng truy cập tuần tự trên mảng phẳng `data[i * D + j]`, tối đa hóa *spatial cache locality* và giảm tối thiểu chi phí điều phối vòng lặp.
* **Tách mảng tổng cục bộ theo luồng:** Trong Pha 2, mỗi luồng thao tác trên `std::vector` riêng ở heap cho toàn bộ $N / T$ điểm của mình trước khi gộp đúng 1 lần vào mảng chung, tránh ghi xen kẽ vào cùng vùng nhớ chia sẻ trong vòng lặp nóng.

---

### Bước 4: Mapping (Ánh xạ lên phần cứng thực tế)
* **Phần cứng thực nghiệm:** CPU **12th Gen Intel Core i5-12500H** gồm **12 nhân vật lý** (kiến trúc lai: **4 P-cores** hiệu năng cao có Hyper-Threading + **8 E-cores** tiết kiệm điện) = **16 luồng logic**, RAM 32 GB, Windows 11, biên dịch `g++ 13.2.0` với `-std=c++17 -O3 -fopenmp`.
* **Phân tích ánh xạ theo số luồng $T \in \{1, 2, 4, 8, 12, 16, 24, 32\}$ (khảo sát điểm bão hòa & quá tải luồng):**
  - $T \in \{1, 2, 4\}$: Các luồng chạy chủ yếu trên 4 P-cores, tăng tốc gần tuyến tính (Efficiency ~87–94% với $N \ge 500\text{k}$).
  - $T \in \{8, 12, 16\}$: Tận dụng thêm 8 E-cores và Hyper-Threading, đạt **điểm bão hòa tối ưu (Saturation Point)** quanh ngưỡng phần cứng $T = 16$ ($7{,}65\times$ ở $N=500\text{k}$, $7{,}90\times$ ở $N=2\text{M}$, $8{,}00\times$ ở $D=32$, và $9{,}50\times$ ở $K=64$).
  - $T \in \{24, 32\}$ (**Vùng quá tải luồng — Thread Oversubscription**, $1{,}5\times$--$2\times$ số luồng phần cứng): Do số luồng phần mềm vượt quá 16 luồng phần cứng, phát sinh chi phí chuyển ngữ cảnh (*context switching*), tăng số mảng `local_sums`/`local_counts` phải cấp phát và số lần chờ `#pragma omp critical` mỗi vòng lặp, khiến Speedup **tụt giảm** ($N=2\text{M}: 7{,}90\times \to 7{,}64\times \to 7{,}19\times$; $D=32: 8{,}00\times \to 7{,}31\times$; $N=100\text{k}$ tụt từ đỉnh $12\text{T}$ $2{,}77\times \to 2{,}24\times$) và Efficiency giảm mạnh. Riêng trường hợp tải cực nặng $K=64$, chia 32 mảnh nhỏ giúp hệ điều hành cân bằng tốt hơn giữa P-core và E-core nên Speedup tăng nhẹ lên $10{,}35\times$, nhưng Efficiency vẫn giảm mạnh từ $59{,}4\%$ xuống $32{,}3\%$.
* **Ảnh hưởng của $D$ và $K$:** Khi $D$ tăng ($2 \to 8 \to 32$) hoặc $K$ tăng ($8 \to 16 \to 64$), khối lượng tính toán ở Pha 1 tăng theo $O(N \cdot K \cdot D)$ làm tỷ trọng phần song song hóa được lớn hơn nhiều so với overhead đồng bộ, giúp Speedup cải thiện rõ rệt.
