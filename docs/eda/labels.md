### Mục đích

Mô tả ba trường phân loại `cell_type`, `DonorID`, `Site` (proposal §5.1) và tính phạm vi lớp theo số người hiến (§4, Bảng 1).
Thiếu giá trị và tập donor được kiểm ở bước `integrity`.

### Phương pháp

| Đầu ra | Cách tính | Nguồn yêu cầu |
|---|---|---|
| Số lượng, %, số giá trị phân biệt mỗi trường | `value_counts`; $p_v=n_v/n$ | §5.1 “số lượng, tỷ lệ, số giá trị phân biệt” |
| Bảng chéo donor–site, lớp–donor, lớp–site (số tế bào) | `pandas.crosstab` | §5.1, Bảng 3 TN1, GĐ1 |
| Số donor có mặt mỗi lớp | $D_c=\lvert\{d: n_{d,c}\ge1\}\rvert$ trên **cả 9 donor** | §4 |
| Phạm vi chính | $\{c: D_c\ge7\}$ (`min_donors` = 7) | §4 Bảng 1 (kỳ vọng 33 lớp; 85.787 tế bào; ≈95,0%) |
| Đối chứng | mọi lớp (45; 100%) và $\{c: D_c=9\}$ (21; 80,8%) | §4 Bảng 1 |

Mỗi phạm vi báo cáo số lớp, số tế bào $\sum_{c}n_c$ và % trên tổng $n$.

### Bảng

- `summary_categorical`: số giá trị phân biệt mỗi trường.
- `counts_cell_type`, `counts_DonorID`, `counts_Site`: số lượng và %.
- `crosstab_DonorID_Site`, `crosstab_cell_type_DonorID`, `crosstab_cell_type_Site`.
- `class_n_donors`: $n_c$, %, $D_c$, cờ $D_c\ge7$.
- `class_scope_summary`: ba phạm vi lớp.

### Hình

| Hình | Loại (§5.1) | Đọc |
|---|---|---|
| `fig_class_distribution` | cột | trục log; xanh = $D_c\ge7$, xám = ngoài phạm vi; nhãn = số tế bào ($D_c$) |
| `fig_counts_donor_site` | cột | số tế bào và % theo DonorID, Site |
| `fig_heatmap_*` | bản đồ nhiệt | màu log, ô xám = 0 |

### Cách đọc kết quả

Tỷ số mất cân bằng IR = số tế bào lớp lớn nhất / lớp nhỏ nhất trong phạm vi chính; IR > 9 là mất cân bằng cao
(Fernández, García, del Jesus & Herrera, 2008, *Fuzzy Sets and Systems* 159(18)).

### Hạn chế

- Phạm vi lớp dùng nhãn của toàn bộ dữ liệu (§4: benchmark khám phá trên tập lớp được tuyển chọn).
- Nhãn do nhà cung cấp chú thích.
