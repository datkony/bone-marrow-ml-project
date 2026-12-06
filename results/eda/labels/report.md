# Phân bố nhãn, donor, site và bảng chéo

Bước `labels` · 90,261 tế bào × 14,087 đặc trưng · seed 30
· tham số: `{'min_donors': 7}`

## Lý thuyết và phương pháp

### Mục đích

Mô tả ba trường phân loại `cell_type`, `DonorID`, `Site` (`Proposal_do_an_hoc_may_ban_cuoi_cung.md` §5.1) và tính phạm vi lớp theo số người hiến trên cả 9 donor để **đối chiếu** với dòng "quy tắc tuyển chọn cũ" của §4 Bảng 1. Benchmark chính thức $C_{train}$ chỉ dùng nhãn 7 donor train và do bước `splits` tính (§4 dòng 50–58).
Thiếu giá trị và tập donor được kiểm ở bước `integrity`.

### Phương pháp

| Đầu ra | Cách tính | Nguồn yêu cầu |
|---|---|---|
| Số lượng, %, số giá trị phân biệt mỗi trường | `value_counts`; $p_v=n_v/n$ | §5.1 “số lượng, tỷ lệ, số giá trị phân biệt” |
| Bảng chéo donor–site, lớp–donor, lớp–site (số tế bào) | `pandas.crosstab` | §5.1, Bảng 3 TN1, GĐ1 |
| Số donor có mặt mỗi lớp | $D_c=\lvert\{d: n_{d,c}\ge1\}\rvert$ trên **cả 9 donor** | §4 |
| Tham chiếu quy tắc cũ | $\{c: D_c\ge7\}$ (`min_donors` = 7) | §4 Bảng 1 (33 lớp; 85.787 tế bào; ≈95,0%; không phải benchmark) |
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
| `fig_class_distribution` | cột | trục log; xanh = $D_c\ge7$ (quy tắc cũ), xám = còn lại; nhãn = số tế bào ($D_c$) |
| `fig_counts_donor_site` | cột | số tế bào và % theo DonorID, Site |
| `fig_heatmap_*` | bản đồ nhiệt | màu log, ô xám = 0 |

### Cách đọc kết quả

Tỷ số mất cân bằng IR = số tế bào lớp lớn nhất / lớp nhỏ nhất trong phạm vi ≥7 donor; IR > 9 là mất cân bằng cao
(Fernández, García, del Jesus & Herrera, 2008, *Fuzzy Sets and Systems* 159(18)).

### Hạn chế

- Phạm vi ≥7/9 donor dùng nhãn của cả donor validation/test nên chỉ để đối chiếu; không dùng cho mô hình (§4).
- Nhãn do nhà cung cấp chú thích.

## Kiểm chứng tự động (0/0 đạt)

| Kiểm tra | Kết quả | Chi tiết |
|---|---|---|

## Phát hiện

- Số giá trị phân biệt: cell_type = 45, DonorID = 9, Site = 4.
- Phạm vi lớp: tất cả lớp: 45 lớp, 90,261 tế bào (100.0%); có mặt ở ≥7 donor: 33 lớp, 85,787 tế bào (95.0%); có mặt ở cả 9 donor: 21 lớp, 72,966 tế bào (80.8%).

## Diễn giải kết quả

- Quy tắc cũ ≥7/9 donor (§4 Bảng 1, dùng nhãn cả donor validation/test) giữ 33/45 lớp với 95.0% tế bào; chỉ là số đối chiếu, KHÔNG phải benchmark — C_train train-only ở bước splits (§4).
- Trong 33 lớp, lớn nhất/nhỏ nhất = 91 lần (lớp nhỏ nhất `Plasma cell IGKC-`: 239 tế bào) ⇒ mất cân bằng cao (IR > 9), Macro-F1 (trọng số lớp bằng nhau) làm chỉ số chính là hợp lý, Accuracy sẽ bị lớp lớn chi phối (§6).
- Ở donor validation 13272, lớp ít nhất `Plasma cell IGKC-` chỉ có 5 tế bào ⇒ F1 lớp hiếm dựa trên rất ít mẫu, Macro-F1 trên donor này dễ biến động (§6).
- Ở donor test 28045, lớp ít nhất `Plasma cell IGKC-` chỉ có 29 tế bào ⇒ F1 lớp hiếm dựa trên rất ít mẫu, Macro-F1 trên donor này dễ biến động (§6).
- 8/9 donor chỉ ở một site (nhiều site: 15078 (4)) ⇒ hiệu ứng donor và site trộn lẫn; điểm chia theo donor phản ánh cả hai (§6).
- Site của donor validation/test đều có trong train. Mô tả thuần; totalVI không dùng biến batch (`batch_key=None`, §5.1).

## Hình

### fig_class_distribution

![fig_class_distribution](figures/fig_class_distribution.png)

Số tế bào mỗi lớp; màu theo số donor có mặt, n = 90,261 tế bào.

### fig_counts_donor_site

![fig_counts_donor_site](figures/fig_counts_donor_site.png)

Số tế bào theo DonorID và Site, n = 90,261 tế bào.

### fig_heatmap_DonorID_Site

![fig_heatmap_DonorID_Site](figures/fig_heatmap_DonorID_Site.png)

Số tế bào theo DonorID × Site, n = 90,261 tế bào.

### fig_heatmap_cell_type_DonorID

![fig_heatmap_cell_type_DonorID](figures/fig_heatmap_cell_type_DonorID.png)

Số tế bào theo cell_type × DonorID, n = 90,261 tế bào.

### fig_heatmap_cell_type_Site

![fig_heatmap_cell_type_Site](figures/fig_heatmap_cell_type_Site.png)

Số tế bào theo cell_type × Site, n = 90,261 tế bào.

## Bảng

- [`summary_categorical.csv`](tables/summary_categorical.csv)
- [`counts_cell_type.csv`](tables/counts_cell_type.csv)
- [`counts_DonorID.csv`](tables/counts_DonorID.csv)
- [`counts_Site.csv`](tables/counts_Site.csv)
- [`crosstab_DonorID_Site.csv`](tables/crosstab_DonorID_Site.csv)
- [`crosstab_cell_type_DonorID.csv`](tables/crosstab_cell_type_DonorID.csv)
- [`crosstab_cell_type_Site.csv`](tables/crosstab_cell_type_Site.csv)
- [`class_n_donors.csv`](tables/class_n_donors.csv)
- [`class_scope_summary.csv`](tables/class_scope_summary.csv)
