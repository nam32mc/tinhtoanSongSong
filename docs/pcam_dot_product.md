# Thiết Kế Song Song Theo Phương Pháp PCAM — Bài Chung A1: Tích Vô Hướng (Dot Product)

## 1. Phát biểu bài toán

Cho hai vector số thực chính xác kép (`double`) $\mathbf{a}, \mathbf{b} \in \mathbb{R}^N$. Cần tính tích vô hướng:
$$S = \mathbf{a} \cdot \mathbf{b} = \sum_{i=0}^{N-1} a_i \cdot b_i$$

- **Độ phức tạp tính toán tuần tự:** $O(N)$ với $N$ phép nhân và $N - 1$ phép cộng ($2N$ FLOPs).
- **Độ phức tạp bộ nhớ:** Cần đọc $2N \times 8 = 16N$ bytes dữ liệu từ bộ nhớ chính.
- **Cường độ tính toán (Arithmetic Intensity):**
  $$I = \frac{2N\text{ FLOPs}}{16N\text{ bytes}} = 0.125\text{ FLOP/byte}$$
  $\Rightarrow$ Bài toán mang bản chất **Memory-Bound** (nghẽn băng thông bộ nhớ) khi $N$ lớn vượt quá dung lượng bộ nhớ đệm L3 Cache.

---

## 2. Thiết kế 4 bước PCAM (Ian Foster)

### Bước 1: Partitioning (Phân rã)

Áp dụng **phân rã theo dữ liệu (Data Decomposition)** mức mịn nhất:

- Chia không gian chỉ số $[0, N-1]$ thành $N$ tác vụ cơ sở $T_i$ ($i = 0, \dots, N-1$).
- Mỗi tác vụ $T_i$ đọc đúng cặp phần tử $(a_i, b_i)$ và tính tích cục bộ $p_i = a_i \cdot b_i$.
- Các tác vụ $T_i$ hoàn toàn độc lập về dữ liệu ở pha tính tích.

### Bước 2: Communication (Giao tiếp & Đồng bộ)

- **Pha tính tích:** Không có giao tiếp giữa các tác vụ.
- **Pha tổng hợp (Reduction):** Cần gộp toàn bộ $p_i$ về một giá trị duy nhất $S$ thông qua phép cộng (có tính kết hợp về mặt toán học).
- Trên kiến trúc bộ nhớ chia sẻ (OpenMP), ta khảo sát và đối chiếu **3 cơ chế xử lý giao tiếp / tranh chấp ghi**:
  1. `OMP_REDUCTION` (`#pragma omp parallel for reduction(+:sum)`): Mỗi luồng tự duy trì bản sao cục bộ và OpenMP tự gộp bằng cây rút gọn (tree reduction) ở cuối vùng song song. Chi phí đồng bộ $O(\log P)$, không tranh chấp ghi.
  2. `OMP_LOCAL_PADDED`: Cấp phát mảng tổng cục bộ kích thước $P$, mỗi phần tử được căn chỉnh biên bộ nhớ đệm `alignas(64)` (64 bytes = 1 cache line) để triệt tiêu hoàn toàn hiện tượng **False Sharing**, sau đó luồng chính cộng gộp tuần tự theo thứ tự cố định `tid = 0..P-1`.
  3. `OMP_ATOMIC` (`#pragma omp atomic`): Các luồng cộng trực tiếp vào biến dùng chung. Dùng làm đối chứng để thấy rõ chi phí tranh chấp bộ nhớ (cache-line bouncing / contention) khi nhiều luồng ghi đồng thời.

### Bước 3: Agglomeration (Gộp tác vụ)

Với $N \in \{10^6, 10^7, 5\cdot 10^7, 10^8\}$, việc lập lịch cho từng phần tử riêng lẻ gây overhead cực lớn. Ta gộp các tác vụ liền kề thành khối (chunk):

- **Mặc định (`schedule(static)`):** Chia đều thành $P$ đoạn liên tiếp, mỗi đoạn có kích thước $\approx \lceil N / P \rceil$. Cách gộp này tận dụng tối đa **tính cục bộ không gian (Spatial Locality)** và bộ nạp trước phần cứng (hardware prefetcher), đồng thời giảm chi phí đồng bộ xuống đúng 1 lần/luồng.
- **Đối chứng lập lịch (`dynamic(4096)` và `guided`):** Đánh giá tác động của overhead hàng đợi tác vụ động trên bài toán có tải mỗi phần tử đồng đều như Dot Product.

### Bước 4: Mapping (Ánh xạ lên phần cứng)

- **Môi trường thực nghiệm:** CPU lai (Hybrid Architecture) Intel Core i5-12500H gồm **12 nhân vật lý** (4 P-cores hiệu năng cao + 8 E-cores tiết kiệm điện) và **16 luồng logic**.
- **Ánh xạ luồng:** Khảo sát với $T \in \{1, 2, 4, 8, 12, 16, 24, 32\}$ luồng OpenMP (bao gồm vùng quá tải luồng $T > 16$ để xác định rõ **điểm bão hòa — Saturation Point** và hiện tượng **Thread Oversubscription**).
- **Dự đoán hiệu năng:**
  - Với $N$ nhỏ (dữ liệu nằm trong cache), overhead khởi tạo/đồng bộ luồng OpenMP làm giảm Speedup và hiệu suất.
  - Với $N$ lớn ($50\text{M} - 100\text{M}$, vượt L3 Cache), tốc độ tăng nhanh ở $T = 2, 4$ nhưng sẽ **bão hòa sớm** quanh $T = 8..16$ khi băng thông RAM đạt trần; khi tăng tiếp lên $T = 24, 32$ vượt ngưỡng 16 luồng phần cứng, Speedup đi ngang hoặc tụt nhẹ kèm độ biến động tăng (oversubscription) và Efficiency giảm mạnh xuống dưới 10%.

---

## 3. Phân tích sai số dấu phẩy động & Tiêu chí kiểm chứng

- Do phép cộng số thực `double` theo chuẩn IEEE 754 **không có tính kết hợp tuyệt đối** ($(x+y)+z \neq x+(y+z)$), thứ tự cộng gộp khác nhau giữa bản tuần tự và OpenMP sẽ tạo ra sai số làm tròn rất nhỏ.
- **Tiêu chí nghiệm thu:** Mọi biến thể OpenMP ở mọi mức luồng phải thỏa mãn sai số tương đối:
  $$\text{max\_rel\_err} = \frac{|S_{\text{omp}} - S_{\text{seq}}|}{\max(|S_{\text{seq}}|, 10^{-12})} < 10^{-9}$$
