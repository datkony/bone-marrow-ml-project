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
