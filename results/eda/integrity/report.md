# Kiểm tra toàn vẹn và nguồn gốc dữ liệu

Bước `integrity` · 90,261 tế bào × 14,087 đặc trưng · seed 30
· tham số: `{'scope': 'train', 'rtol': 1e-05, 'n_plot_points': 20000, 'chunk_rows': 10000}`

## Lý thuyết và phương pháp

### Mục đích

Xác nhận tệp AnnData đúng mô tả trước mọi thống kê:

1. Schema đầy đủ, kích thước khớp nhau.
2. Giá trị thiếu trong `obs` (quy tắc iii của proposal).
3. `layers['counts']` là số đếm hợp lệ (quy tắc i–ii).
4. Định danh feature duy nhất theo khóa (modality, tên) (quy tắc iv–v).
5. Truy nguyên `adata.X` của nhà cung cấp ⇒ vì sao pipeline phải bắt đầu từ `layers['counts']` (quy tắc vii).

### Lý thuyết và công thức

Ký hiệu: $C$ = counts, $X$ = `adata.X`, $i$ = tế bào, $j$ = feature, $\mathcal{G}$ = gene (GEX), $\mathcal{A}$ = 134 protein (ADT).

**Counts hợp lệ.** $C_{ij}\in\mathbb{Z}_{\ge0}$: hữu hạn, $\ge 0$, $C_{ij}=\operatorname{round}(C_{ij})$. Ma trận thưa chỉ lưu
nnz; ô không lưu = 0 là quan sát hợp lệ, không phải thiếu. "Số 0 tường minh" (lưu nhưng bằng 0) làm sai mọi thống kê đếm
từ nnz (ví dụ số gene phát hiện).

**Giá trị thiếu.** NaN và "giả-thiếu" (`""`, `"nan"`, `"NA"`, `"unknown"`, …). Quy tắc (iii) cho ba cột khóa:

| Cột thiếu | Xử lý |
|---|---|
| `cell_type` | không vào học/đánh giá có giám sát |
| `DonorID` | không vào donor-held-out split |
| `Site` | chỉ loại khỏi phân tích cần Site |

**Định danh feature.** Tên trùng *trong cùng modality* là lỗi; trùng *GEX↔ADT* là hai phép đo khác nhau (mRNA vs protein).
Khóa $(\text{feature\_types}, \text{tên})$ phải duy nhất.

**Nguồn gốc $X_{GEX}$.** Giả thuyết $X_{ij}=C_{ij}/s_i$ ($s_i$ = `GEX_size_factors`), sai số tương đối
$\varepsilon_{ij}=|X_{ij}-C_{ij}/s_i|/(C_{ij}/s_i)$, chấp nhận khi mọi nnz thỏa `np.isclose(rtol)` (float32 ≈ $1{,}2\times10^{-7}$).
Đối chứng "đã log": nếu $X=\log(1+C/s)$ thì $\max X\lesssim 20$ ⇒ $\max X>20$ bác bỏ. So $s_i$ với kích thước thư viện
$N_i=\sum_{j\in\mathcal G}C_{ij}$ bằng $r=\operatorname{corr}(\log s_i,\log N_i)$ (chuẩn hóa theo tổng thư viện ⇒ $r\approx1$).

**Nguồn gốc $X_{ADT}$.** So với các ứng viên $T_{ij}$ (Pearson $r$, $\max|X-T|$):

| Ứng viên | Công thức |
|---|---|
| CLR theo tế bào (proposal, `base.clr`) | $\log(1+C_{ij})-\frac1P\sum_k\log(1+C_{ik})$ |
| CLR theo protein | $\log(1+C_{ij})-\frac1n\sum_{i'}\log(1+C_{i'j})$ |
| log1p | $\log(1+C_{ij})$ |
| arcsinh | $\operatorname{arcsinh}(C_{ij}/5)$ |
| CLR trung bình nhân | $\log(1+C_{ij}/g_i)$, $g_i=\operatorname{gmean}_k(1+C_{ik})$, với $P=134$ và $P=140$ (+6 isotype) |

Kiểm dạng hàm không cần biết $g_i$: nếu $X=\log(1+C/g_i)$ thì $\hat g_{ij}=C_{ij}/(e^{X_{ij}}-1)$ hằng theo $j$, đo bằng
$\mathrm{CV}_i=\mathrm{sd}_j/\mathrm{mean}_j$. Với $\hat g_i=\operatorname{median}_j\hat g_{ij}$, count isotype khôi phục
$\hat c_{il}=\hat g_i(e^{I_{il}}-1)$ phải nguyên và $\sum_l\hat c_{il}$ = `ADT_iso_count` (cột độc lập).

### Cách thực hiện

| Mục | Phạm vi | Cách tính |
|---|---|---|
| 1. Schema | mọi tế bào | shape/dtype của `X`, `layers`, `obsm`; `nunique`, `isna` cả khung cho `obs`/`var` |
| 2. Thiếu | mọi tế bào | `isna` + đếm chuỗi giả-thiếu; tập `DonorID` so với 9 donor protocol |
| 3. Counts | mọi tế bào | trên mảng `data` (nnz) tách modality theo chỉ số cột, không làm dày; `np.array_equal(indptr, indices)` cho mẫu thưa |
| 4. Feature | mọi feature | `duplicated`, phân loại tên trùng; bảng ánh xạ `modality:tên` |
| 5. Nguồn gốc X | `scope` (mặc định train) | GEX theo khối hàng `chunk_rows` (`tocoo().row` ánh xạ nnz → tế bào); ADT làm dày 134 cột; `scipy.stats.gmean`; $N_i$ từ `ctx.qc_metrics` |

Mục 1–4 là kiểm tra mô tả, phải chạy trên mọi tế bào. Mục 5 chỉ dùng `scope` để kết luận "không dùng X" không phụ thuộc
donor validation/test. Đối chiếu cột QC của nhà cung cấp nằm ở bước `qc`.

### Cách kiểm chứng

- Shape X = counts; mọi `obsm` có $n$ hàng; `feature_types` ⊆ {GEX, ADT} và phủ mọi feature; `obs_names` duy nhất.
- `cell_type`/`DonorID`/`Site` không thiếu; tập `DonorID` = 7 train + 1 val + 1 test.
- Counts mỗi modality: hữu hạn, không âm, nguyên; không lưu số 0 tường minh.
- X hữu hạn; X và counts cùng mẫu thưa.
- Khóa (feature_types, tên) duy nhất; `gene_id` GEX đủ và duy nhất.
- $X_{GEX}=C/s$ trên mọi nnz; $X_{GEX}$ không phải log1p; `GEX_size_factors` hữu hạn, > 0.
- $\max_i \mathrm{CV}_i<10^{-5}$; count isotype khôi phục nguyên (lệch < $10^{-3}$) và tổng = `ADT_iso_count`.

Kết luận trong "Phát hiện" chỉ in khi các kiểm chứng tương ứng đạt.

### Cách đọc hình

| Hình | Đọc |
|---|---|
| a. Bảng kiểm chứng | xanh = ĐẠT, cam đỏ = KHÔNG ĐẠT |
| b. $X_{GEX}$ vs $C/s$ | log–log; giả thuyết đúng ⇔ mọi điểm trên $y=x$; X đã log sẽ cong xuống |
| c. $X_{ADT}$ vs ứng viên | ứng viên đúng nằm trên $y=x$, $r\approx1$, $\max|\Delta|\approx0$ |
| d. $s_i$ vs $N_i$ | dải hẹp độ dốc 1 = chuẩn hóa theo thư viện; tỏa rộng/tách theo Site = cách khác |
| e. Giá trị thiếu | ba cột khóa (cam đỏ) phải 0%; cột thiếu do thiết kế (pseudotime) không phải lỗi |

### Hạn chế

- Khớp số học chỉ chứng minh $X$ *tương thích* với công thức; cách nhà cung cấp tính $s_i$ không được ghi lại.
- Kiểm số nguyên trên float32 sai với count > $2^{24}$ (không xảy ra với UMI đơn bào).
- Giả-thiếu chỉ bắt chuỗi quen thuộc; mã riêng (ví dụ `-1`) cần đối chiếu tay.

## Kiểm chứng tự động (19/19 đạt)

| Kiểm tra | Kết quả | Chi tiết |
|---|---|---|
| Shape X khớp layers['counts'] | ĐẠT | X (90261, 14087), counts (90261, 14087) |
| Mọi obsm có đúng n_obs hàng | ĐẠT | 5 khóa obsm; lệch: không |
| feature_types chỉ gồm GEX/ADT và phủ mọi feature | ĐẠT | GEX=13,953, ADT=134, tổng=14,087 |
| obs_names duy nhất | ĐẠT | 0 tên trùng |
| cell_type, DonorID, Site không thiếu (NaN hoặc giả-thiếu) | ĐẠT | cell_type=0, DonorID=0, Site=0; nếu >0 áp dụng quy tắc (iii) |
| Tập DonorID khớp 9 donor của protocol (7 train + 1 val + 1 test) | ĐẠT | thiếu không; thừa không |
| Counts GEX: hữu hạn, không âm, nguyên (quy tắc i) | ĐẠT | 131,353,640 nnz; không hữu hạn=0, âm=0, không nguyên=0 |
| Counts GEX: không lưu số 0 tường minh | ĐẠT | 0 số 0 tường minh; nếu >0 thì số feature phát hiện đếm từ nnz bị sai |
| Counts ADT: hữu hạn, không âm, nguyên (quy tắc i) | ĐẠT | 10,141,612 nnz; không hữu hạn=0, âm=0, không nguyên=0 |
| Counts ADT: không lưu số 0 tường minh | ĐẠT | 0 số 0 tường minh; nếu >0 thì số feature phát hiện đếm từ nnz bị sai |
| X hữu hạn ở cả hai modality | ĐẠT | GEX: 0, ADT: 0 |
| X và counts có cùng mẫu thưa (cùng vị trí nnz) | ĐẠT | nnz X=141,495,252, nnz counts=141,495,252 |
| Khóa (feature_types, tên) duy nhất (quy tắc iv) | ĐẠT | 36 tên trùng: 36 khác modality, 0 trong cùng modality |
| gene_id GEX đầy đủ và duy nhất | ĐẠT | 13,953 gene; thiếu 0, trùng 0 |
| X_GEX = counts / GEX_size_factors trên mọi nnz (train) | ĐẠT | 102,759,953 nnz; max sai số tương đối = 5.95e-08 (rtol 1e-05); vượt rtol: 0 |
| X_GEX KHÔNG phải log1p-normalized | ĐẠT | max X_GEX = 2.108e+07 (> 20?); max |X − log1p(C/s)| = 2.108e+07 |
| GEX_size_factors hữu hạn và > 0 (mọi tế bào) | ĐẠT | min=0.0001965, max=9.589, NaN=0 |
| X_ADT có dạng log1p(C/g_i): ĝ_ij hằng trong mỗi tế bào | ĐẠT | max CV_i của ĝ = 6.2e-08 trên 71,861 tế bào (train) |
| Count isotype khôi phục từ obsm là số nguyên và tổng = ADT_iso_count | ĐẠT | max |ĉ − round(ĉ)| = 5.6e-06; max |Σĉ − ADT_iso_count| = 0 |

## Phát hiện

- 90,261 tế bào × 14,087 feature (GEX 13,953, ADT 134); layers ['counts']; obsm ['ADT_X_pca', 'ADT_X_umap', 'ADT_isotype_controls', 'GEX_X_pca', 'GEX_X_umap'].
- Cột obs có NaN: `ADT_pseudotime_order` 85.0%; `GEX_pseudotime_order` 84.9%; giả-thiếu: 0 giá trị.
- Counts GEX: mật độ khác 0 10.43%, giá trị trong [1, 35451]; số 0 còn lại là quan sát hợp lệ (quy tắc ii).
- Counts ADT: mật độ khác 0 83.85%, giá trị trong [1, 32452]; số 0 còn lại là quan sát hợp lệ (quy tắc ii).
- 36 var_names trùng (36 va chạm GEX↔ADT, ví dụ CD101, CD14, CD163, CD19): hai phép đo khác nhau, dùng khóa `modality:tên` (bảng `anh_xa_ten_feature`).
- ⇒ X_GEX = C/s (chưa log, chưa z-score); pipeline phải bắt đầu từ layers['counts'] (quy tắc vii).
- Size factor vs tổng counts RNA (train): Pearson log–log r = 0.237; tỷ số s_i/(N_i/mean N) phân vị 1–50–99% = 0.0131/1.14/4.49. Size factor KHÔNG tương đương chuẩn hóa theo tổng thư viện.
- X_ADT khớp tốt nhất 'log1p(x/g), g = TB nhân 134 ADT + 6 isotype' (max sai số 2.4e-07); CLR của proposal: r = 0.952, max sai số 4.3; min X_ADT = 0.
- ⇒ X_ADT = log1p(C/g_i), g_i = trung bình nhân trên 134 ADT + isotype — khác CLR của proposal, nên phải tính lại từ counts.

## Hình

### a_bang_tong_hop_kiem_chung

![a_bang_tong_hop_kiem_chung](figures/a_bang_tong_hop_kiem_chung.png)

Kết quả 19/19 kiểm chứng tự động, n = 90,261 tế bào.

### b_x_gex_vs_counts_chia_size_factor

![b_x_gex_vs_counts_chia_size_factor](figures/b_x_gex_vs_counts_chia_size_factor.png)

X_GEX vs C/s trên 20,098/102,759,953 nnz lấy mẫu, n = 71,861 tế bào · scope = train.

### c_x_adt_vs_ung_vien

![c_x_adt_vs_ung_vien](figures/c_x_adt_vs_ung_vien.png)

X_ADT vs 6 biến đổi ứng viên, 20,000 phần tử lấy mẫu, n = 71,861 tế bào · scope = train.

### d_size_factor_vs_tong_counts_rna

![d_size_factor_vs_tong_counts_rna](figures/d_size_factor_vs_tong_counts_rna.png)

GEX_size_factors vs tổng counts RNA theo Site, n = 71,861 tế bào · scope = train.

### e_gia_tri_thieu_theo_cot_obs

![e_gia_tri_thieu_theo_cot_obs](figures/e_gia_tri_thieu_theo_cot_obs.png)

% NaN theo cột obs, n = 90,261 tế bào.

## Bảng

- [`schema_tong_quan.csv`](tables/schema_tong_quan.csv)
- [`schema_obs.csv`](tables/schema_obs.csv)
- [`schema_var.csv`](tables/schema_var.csv)
- [`so_feature_theo_modality.csv`](tables/so_feature_theo_modality.csv)
- [`tinh_hop_le_counts.csv`](tables/tinh_hop_le_counts.csv)
- [`ten_feature_trung.csv`](tables/ten_feature_trung.csv)
- [`anh_xa_ten_feature.csv`](tables/anh_xa_ten_feature.csv)
- [`adt_x_so_voi_ung_vien.csv`](tables/adt_x_so_voi_ung_vien.csv)
