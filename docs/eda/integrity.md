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
