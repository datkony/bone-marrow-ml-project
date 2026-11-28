# Kiểm tra toàn vẹn và nguồn gốc dữ liệu

Bước `integrity` · 90,261 tế bào × 14,087 đặc trưng · seed 30
· tham số: `{'scope': 'all', 'rtol': 1e-05, 'n_plot_points': 20000, 'chunk_rows': 10000}`

## Lý thuyết và phương pháp

### Mục đích

Audit dữ liệu của Giai đoạn 1 (proposal §8.4 GĐ1: “audit counts/metadata, kiểm tra giá trị thiếu/không hữu hạn, mapping
feature type, DonorID/Site/cell_type … không suy diễn phép biến đổi của `X` khi chưa xác minh”):

1. Schema đầy đủ, kích thước khớp nhau; số tế bào/đặc trưng, số GEX/ADT (§4 Bảng 1).
2. Giá trị thiếu trong `obs`, đặc biệt `cell_type`, `DonorID`, `Site` (§4 Bảng 1, §5.1).
3. `layers['counts']` là số đếm hợp lệ; `X` hữu hạn (§5.1 “không hữu hạn”).
4. Mã đặc trưng duy nhất kèm phương thức đo, bảng ánh xạ tên gốc; tên trùng (§4 Bảng 1: 36; §5.1).
5. Xác minh dạng biến đổi của `adata.X` từ counts (GĐ1; §4 “X khác counts … không đủ để suy ra chính xác phép biến đổi”).

### Lý thuyết và công thức

Ký hiệu: $C$ = counts, $X$ = `adata.X`, $i$ = tế bào, $j$ = feature, $\mathcal{G}$ = gene (GEX), $\mathcal{A}$ = 134 protein (ADT).

**Counts hợp lệ.** $C_{ij}\in\mathbb{Z}_{\ge0}$: hữu hạn, $\ge 0$, $C_{ij}=\operatorname{round}(C_{ij})$. Ma trận thưa chỉ lưu
nnz; ô không lưu = 0 là quan sát hợp lệ, không phải thiếu. "Số 0 tường minh" (lưu nhưng bằng 0) làm sai mọi thống kê đếm
từ nnz (ví dụ số gene phát hiện).

**Giá trị thiếu.** NaN và "giả-thiếu" (`""`, `"nan"`, `"NA"`, `"unknown"`, …) trên mọi cột `obs`; ba cột khóa phải 0.

**Định danh feature.** Tên trùng *trong cùng modality* là lỗi; trùng *GEX↔ADT* là hai phép đo khác nhau (mRNA vs protein).
Khóa $(\text{feature\_types}, \text{tên})$ phải duy nhất; mã `modality:tên` (§5.1), không cộng cột trùng tên.

**Nguồn gốc $X_{GEX}$.** Giả thuyết $X_{ij}=C_{ij}/s_i$ ($s_i$ = `GEX_size_factors`), sai số tương đối
$\varepsilon_{ij}=|X_{ij}-C_{ij}/s_i|/(C_{ij}/s_i)$, chấp nhận khi mọi nnz thỏa `np.isclose(rtol)` (float32 ≈ $1{,}2\times10^{-7}$).
Đối chứng "đã log": nếu $X=\log(1+C/s)$ thì $\max X\lesssim 20$ ⇒ $\max X>20$ bác bỏ. So $s_i$ với kích thước thư viện
$N_i=\sum_{j\in\mathcal G}C_{ij}$ bằng $r=\operatorname{corr}(\log s_i,\log N_i)$ (chuẩn hóa theo tổng thư viện ⇒ $r\approx1$).

**Nguồn gốc $X_{ADT}$.** So với các ứng viên $T_{ij}$ (Pearson $r$, $\max|X-T|$):

| Ứng viên | Công thức |
|---|---|
| CLR theo tế bào (proposal §5.1, `base.clr`) | $\log(1+C_{ij})-\frac1P\sum_k\log(1+C_{ik})$ |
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
| 2. Thiếu | mọi tế bào | `isna` + đếm chuỗi giả-thiếu; tập `DonorID` so với 9 donor trong `configs/splits.yaml` |
| 3. Counts | mọi tế bào | trên mảng `data` (nnz) tách modality theo chỉ số cột, không làm dày; `np.array_equal(indptr, indices)` cho mẫu thưa |
| 4. Feature | mọi feature | `duplicated`, phân loại tên trùng; bảng ánh xạ `modality:tên` |
| 5. Nguồn gốc X | `scope` (mặc định all) | GEX theo khối hàng `chunk_rows` (`tocoo().row` ánh xạ nnz → tế bào); ADT làm dày 134 cột; `scipy.stats.gmean`; $N_i$ = tổng hàng counts GEX |

Mục 1–4 luôn chạy trên mọi tế bào; mục 5 theo `scope`.

### Cách kiểm chứng

- Shape X = counts; mọi `obsm` có $n$ hàng; `feature_types` ⊆ {GEX, ADT} và phủ mọi feature; `obs_names` duy nhất.
- `cell_type`/`DonorID`/`Site` không thiếu; tập `DonorID` = 9 donor.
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
| cell_type, DonorID, Site không thiếu (NaN hoặc giả-thiếu) | ĐẠT | cell_type=0, DonorID=0, Site=0 |
| Tập DonorID khớp 9 donor (configs/splits.yaml) | ĐẠT | thiếu không; thừa không |
| Counts GEX: hữu hạn, không âm, nguyên | ĐẠT | 131,353,640 nnz; không hữu hạn=0, âm=0, không nguyên=0 |
| Counts GEX: không lưu số 0 tường minh | ĐẠT | 0 số 0 tường minh; nếu >0 thì số feature phát hiện đếm từ nnz bị sai |
| Counts ADT: hữu hạn, không âm, nguyên | ĐẠT | 10,141,612 nnz; không hữu hạn=0, âm=0, không nguyên=0 |
| Counts ADT: không lưu số 0 tường minh | ĐẠT | 0 số 0 tường minh; nếu >0 thì số feature phát hiện đếm từ nnz bị sai |
| X hữu hạn ở cả hai modality | ĐẠT | GEX: 0, ADT: 0 |
| X và counts có cùng mẫu thưa (cùng vị trí nnz) | ĐẠT | nnz X=141,495,252, nnz counts=141,495,252 |
| Khóa (feature_types, tên) duy nhất | ĐẠT | 36 tên trùng: 36 khác modality, 0 trong cùng modality |
| gene_id GEX đầy đủ và duy nhất | ĐẠT | 13,953 gene; thiếu 0, trùng 0 |
| X_GEX = counts / GEX_size_factors trên mọi nnz (all) | ĐẠT | 131,353,640 nnz; max sai số tương đối = 5.95e-08 (rtol 1e-05); vượt rtol: 0 |
| X_GEX KHÔNG phải log1p-normalized | ĐẠT | max X_GEX = 2.108e+07 (> 20?); max |X − log1p(C/s)| = 2.108e+07 |
| GEX_size_factors hữu hạn và > 0 (mọi tế bào) | ĐẠT | min=0.0001965, max=9.589, NaN=0 |
| X_ADT có dạng log1p(C/g_i): ĝ_ij hằng trong mỗi tế bào | ĐẠT | max CV_i của ĝ = 6.2e-08 trên 90,261 tế bào (all) |
| Count isotype khôi phục từ obsm là số nguyên và tổng = ADT_iso_count | ĐẠT | max |ĉ − round(ĉ)| = 5.6e-06; max |Σĉ − ADT_iso_count| = 0 |

## Phát hiện

- 90,261 tế bào × 14,087 feature (GEX 13,953, ADT 134); layers ['counts']; obsm ['ADT_X_pca', 'ADT_X_umap', 'ADT_isotype_controls', 'GEX_X_pca', 'GEX_X_umap'].
- Cột obs có NaN: `ADT_pseudotime_order` 85.0%; `GEX_pseudotime_order` 84.9%; giả-thiếu: 0 giá trị.
- Counts GEX: mật độ khác 0 10.43%, giá trị trong [1, 35451]; số 0 còn lại là quan sát hợp lệ.
- Counts ADT: mật độ khác 0 83.85%, giá trị trong [1, 32452]; số 0 còn lại là quan sát hợp lệ.
- 36 var_names trùng (36 va chạm GEX↔ADT, ví dụ CD101, CD14, CD163, CD19): hai phép đo khác nhau, dùng khóa `modality:tên` (bảng `anh_xa_ten_feature`).
- ⇒ X_GEX = C/s (chưa log, chưa z-score); pipeline phải bắt đầu từ layers['counts'].
- Size factor vs tổng counts RNA (all): Pearson log–log r = 0.307; tỷ số s_i/(N_i/mean N) phân vị 1–50–99% = 0.0139/1.13/4.48. Size factor KHÔNG tương đương chuẩn hóa theo tổng thư viện.
- X_ADT khớp tốt nhất 'log1p(x/g), g = TB nhân 134 ADT + 6 isotype' (max sai số 2.4e-07); CLR của proposal: r = 0.952, max sai số 4.3; min X_ADT = 0.
- ⇒ X_ADT = log1p(C/g_i), g_i = trung bình nhân trên 134 ADT + isotype — khác CLR của proposal, nên phải tính lại từ counts.

## Diễn giải kết quả

- Ba trường cell_type/DonorID/Site đủ ở mọi tế bào ⇒ không phải loại tế bào nào trước khi lọc lớp (§4) và chia donor (§6).
- Counts RNA và ADT là số nguyên không âm, hữu hạn ⇒ dùng trực tiếp làm đầu vào số đếm cho totalVI và điểm xuất phát nhánh PCA (§5.1).
- X_GEX chỉ là counts/size factor, chưa log ⇒ không dùng X; nhánh PCA phải bắt đầu từ layers['counts'] (normalize_total 10.000 + log1p, §5.1).
- X_ADT có chuẩn hóa riêng của nhà cung cấp, lệch CLR của proposal tới 4.3 ⇒ CLR phải tính lại từ counts ADT (§5.1).
- 36 tên trùng giữa GEX và ADT là hai phép đo khác nhau ⇒ khi ghép 2.000 HVG + 134 ADT phải giữ khóa `modality:tên`, không cộng cột (§5.1).
- NaN chỉ nằm ở `ADT_pseudotime_order`, `GEX_pseudotime_order` — không thuộc nhãn hay 2.134 đặc trưng đầu vào (§5.1) ⇒ không cần xử lý thiếu cho mô hình.

## Hình

### a_bang_tong_hop_kiem_chung

![a_bang_tong_hop_kiem_chung](figures/a_bang_tong_hop_kiem_chung.png)

Kết quả 19/19 kiểm chứng tự động, n = 90,261 tế bào.

### b_x_gex_vs_counts_chia_size_factor

![b_x_gex_vs_counts_chia_size_factor](figures/b_x_gex_vs_counts_chia_size_factor.png)

X_GEX vs C/s trên 20,059/131,353,640 nnz lấy mẫu, n = 90,261 tế bào · scope = all.

### c_x_adt_vs_ung_vien

![c_x_adt_vs_ung_vien](figures/c_x_adt_vs_ung_vien.png)

X_ADT vs 6 biến đổi ứng viên, 20,000 phần tử lấy mẫu, n = 90,261 tế bào · scope = all.

### d_size_factor_vs_tong_counts_rna

![d_size_factor_vs_tong_counts_rna](figures/d_size_factor_vs_tong_counts_rna.png)

GEX_size_factors vs tổng counts RNA theo Site, n = 90,261 tế bào · scope = all.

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
