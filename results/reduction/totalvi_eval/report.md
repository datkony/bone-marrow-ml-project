# totalVI: chẩn đoán embedding (tái tạo validation, PCA-latent, scIB)

Bước `totalvi_eval` · 90,261 tế bào × 14,087 đặc trưng · seed 30
· tham số: `{'n_ppc_samples': 150, 'n_latent': [16, 32, 64], 'seed': 30, 'batch_key': None}`

## Lý thuyết và phương pháp

### Mục đích

Chẩn đoán bổ sung cho embedding totalVI ở mọi `n_latent` (tiêu chí chọn là ELBO donor validation ở bước `totalvi`, §5.1): tái tạo trên donor validation, mô tả phương sai latent bằng PCA trên latent (§5.2), liên hệ trục latent với nhãn (§5.2), so sánh với PCA bằng scIB. Dùng toàn bộ chiều latent làm embedding; không xếp hạng hay chọn chiều (quyết định của nhóm). Xuất tham số encoder ra `.pkl`.

### Lý thuyết

- **NLL tái tạo** (§5.1; Gayoso et al. 2021): $-\log p(x_n \mid z_n, \ell_n)$ (gene, nhị thức âm) và $-\log p(y_n \mid z_n)$ (protein, hỗn hợp nền + tín hiệu), trung bình/tế bào. `get_reconstruction_error` của scvi-tools 1.3.3 trả đúng giá trị NLL dương này (thấp hơn tốt hơn, dù docstring ghi "higher is better"; đã đọc mã nguồn); giữ nguyên giá trị API, không gọi là ELBO hay NLL biên. Tính trên donor validation và cùng số tế bào train; chênh lệch là phần mất khi sang donor mới.
- **MAE** giữa số đếm quan sát và trung bình mẫu dự đoán hậu nghiệm; **calibration error** $= \big(1 - \frac{1}{NG}\sum_n\sum_g I_{ng}\big)^2$, $I_{ng}=1$ nếu giá trị quan sát nằm trong [min, max] của các mẫu (Gayoso et al. 2021, công thức 31). Tách gene/protein.
- **PCA trên latent** (§5.2; §8.4 giai đoạn 3): **latent-space EVR** (cột `latent_space_evr`, `latent_space_evr_cum`) của PCA fit trên $Z_{train}$ cho mọi d (16/32/64), không phải EVR của đầu vào; kèm tỷ trọng phương sai từng trục $v_j=\operatorname{Var}(z_j)/\sum_l\operatorname{Var}(z_l)$. Đây là phương sai trong không gian latent, **không phải** phương sai RNA–ADT gốc được giữ, không so trực tiếp với EVR của PCA gốc.
- **scIB** (Luecken et al. 2022): bảo tồn sinh học (isolated labels, NMI/ARI k-means, silhouette label, cLISI) và loại batch (BRAS, iLISI, kBET, graph connectivity); thang 0–1, cao hơn tốt hơn; tổng = 0,6 × sinh học + 0,4 × batch.

### Cách thực hiện

| Nội dung | Thiết lập | Hàm |
|---|---|---|
| NLL gene/protein | Donor validation; train lấy ngẫu nhiên cùng số tế bào (seed 30) | `TOTALVI.get_reconstruction_error` |
| MAE, calibration error | 150 mẫu dự đoán hậu nghiệm/tế bào, chia khối 500 tế bào | `TOTALVI.posterior_predictive_sample`, `sklearn.metrics.mean_absolute_error` |
| Thống kê từng chiều (§5.2) | mean, median, variance, SD, min, max, tứ phân vị; train và validation | `src.reduction.pca.score_stats` |
| PCA-latent (§5.2) | PCA fit trên $Z_{train}$, mọi thành phần; latent-space EVR, tích lũy, $v_j$; vẽ sáu cặp Z-PC1–Z-PC4 tô theo `cell_type`, `DonorID`, `Site` (§5.1 "kiểm tra phân bố latent theo DonorID/Site") và boxplot Z-PC1–Z-PC4 theo `cell_type` (§5.2) bằng đúng hàm vẽ của bước PCA (bảng màu 60 màu phân biệt cho 45 lớp) | `sklearn.decomposition.PCA`, `pca.fig_pairs`, `pca.fig_box` |
| Liên hệ nhãn (§5.2) | MI kNN (`n_neighbors` = 3, 5, 10; `random_state=30`) của Z-PC1–Z-PC4 với `cell_type`/`DonorID`/`Site` | `src.reduction.pca.association` |
| scIB | Tế bào train có trong cả embedding totalVI và `pca/embeddings/pca.npz` (ghép theo `cell_id`); PCA và totalVI cùng d = 16/32/64; batch = `DonorID`, nhãn = `cell_type` | `scib_metrics.benchmark.Benchmarker` (tắt PCR comparison) |
| Tham số encoder | `state_dict` encoder (numpy) + danh sách gene/protein + `init_params` | `pickle` |

- Tắt PCR comparison: metric này so với embedding chưa hiệu chỉnh batch; ở đây không embedding nào được hiệu chỉnh.
- `scvi.criticism.PosteriorPredictiveCheck` không hỗ trợ TOTALVI (scvi-tools 1.3.3), nên MAE/calibration tính trực tiếp từ `posterior_predictive_sample`.
- MI chỉ là phân tích hậu nghiệm, không dùng để fit hay chọn `n_latent`.
- Không hoán vị từng chiều latent qua decoder, không dùng chỉ số tự định nghĩa (§5.2); reconstruction score chỉ là chỉ số bổ sung.

### Cách kiểm chứng

- `.pkl` đọc lại đúng từng tensor.
- Embedding đã lưu khớp kết quả mã hóa lại; mọi d cùng tập tế bào train.
- Mọi metric scIB hữu hạn.

### Đầu ra

`tables/reconstruction.csv`, `latent_stats.csv`, `latent_pca_evr.csv`, `association_zpc_labels.csv`, `scib.csv`; `encoder_params/d<n>.pkl` (không commit); hình tái tạo theo `n_latent`, sáu cặp Z-PC1–Z-PC4 mỗi d × nhãn (`zpc_pairs_d<n>_<cell_type|DonorID|Site>`, mẫu tế bào chung với PCA nếu có `pca/tables/plot_sample_cells.csv`, nếu không 5.000 tế bào seed 30), boxplot `zpc_box_d<n>` (mọi tế bào train), heatmap scIB. PCA trong scIB là `pca/embeddings/pca.npz` (trọng số khối B).

### Cách đọc kết quả

- NLL/MAE thấp hơn, calibration error gần 0: tái tạo tốt. NLL validation gần NLL train: tổng quát hóa tốt sang donor mới.
- Không dùng biến batch khi train, nên điểm loại batch chỉ đo hiệu ứng donor còn lại, không phải hiệu chỉnh.
- Thước đo quyết định cho phân loại là Macro-F1 validation (§6), ở bước phân loại.

### Hạn chế

- Calibration error dùng khoảng [min, max] của 150 mẫu nên khoảng rộng; với RNA (counts thưa, đa số 0) giá trị ≈ 1e-5 ở mọi d: metric suy biến, **không mang thông tin** để so các d; chỉ đọc calibration error của protein.

## Kiểm chứng tự động (7/7 đạt)

| Kiểm tra | Kết quả | Chi tiết |
|---|---|---|
| d=16: encoder_params/d16.pkl đọc lại đúng tham số | ĐẠT | 29 tensor, 1,170,725 tham số |
| d=16: embedding đã lưu khớp mô hình, cùng tế bào train với d=16 | ĐẠT | train (71861, 16), val (7365, 16) |
| d=32: encoder_params/d32.pkl đọc lại đúng tham số | ĐẠT | 29 tensor, 1,178,949 tham số |
| d=32: embedding đã lưu khớp mô hình, cùng tế bào train với d=16 | ĐẠT | train (71861, 32), val (7365, 32) |
| d=64: encoder_params/d64.pkl đọc lại đúng tham số | ĐẠT | 29 tensor, 1,195,397 tham số |
| d=64: embedding đã lưu khớp mô hình, cùng tế bào train với d=16 | ĐẠT | train (71861, 64), val (7365, 64) |
| Mọi metric scIB hữu hạn | ĐẠT | 12 metric × 6 embedding |

## Phát hiện

- scIB và liên hệ nhãn trên 71,861/71,861 tế bào train totalVI có trong embedding PCA (64 thành phần PCA).
- d=16 protein: NLL/tế bào validation 498.1 (train 335.5, +48.5%); MAE 73.011; calibration error 0.0418.
- d=16 rna: NLL/tế bào validation 799.1 (train 612.6, +30.4%); MAE 0.464; calibration error 0.0000.
- d=32 protein: NLL/tế bào validation 504.6 (train 335.9, +50.3%); MAE 79.107; calibration error 0.0451.
- d=32 rna: NLL/tế bào validation 800.1 (train 613.2, +30.5%); MAE 0.465; calibration error 0.0000.
- d=64 protein: NLL/tế bào validation 499.3 (train 336.4, +48.4%); MAE 76.889; calibration error 0.0431.
- d=64 rna: NLL/tế bào validation 799.9 (train 613.8, +30.3%); MAE 0.420; calibration error 0.0000.

## Diễn giải kết quả

- NLL validation theo d: thấp nhất ở d=16 (gene) và d=16 (protein); chênh giữa các d: gene 0.1%, protein 1.3%. Đây là chẩn đoán bổ sung, không thay tiêu chí ELBO (§5.1).
- NLL donor validation so với train cùng số tế bào: gene +30%, protein +49% (dương = donor mới khó tái tạo hơn).
- Latent-space EVR (PCA trên latent Z, không phải EVR của đầu vào): số Z-PC đạt 90% d=16: 14, d=32: 18, d=64: 18; Z-PC1–Z-PC4 giữ d=16: 35%, d=32: 31%, d=64: 32% phương sai latent. Không so trực tiếp với EVR của PCA gốc (§5.2).
- d=16: scIB bảo tồn sinh học totalVI 0.638 vs PCA 0.626; loại batch (DonorID) 0.389 vs 0.342; tổng 0.538 vs 0.512.
- d=32: scIB bảo tồn sinh học totalVI 0.626 vs PCA 0.623; loại batch (DonorID) 0.376 vs 0.357; tổng 0.526 vs 0.517.
- d=64: scIB bảo tồn sinh học totalVI 0.634 vs PCA 0.618; loại batch (DonorID) 0.378 vs 0.373; tổng 0.532 vs 0.520.
- Train không dùng biến batch (`batch_key: null`, §5.1) nên điểm loại batch chỉ đo hiệu ứng donor còn lại trong latent, không phải hiệu chỉnh. Thước đo quyết định cho phân loại là Macro-F1 validation ở bước phân loại (§6).

## Hình

### zpc_pairs_d16_cell_type

![zpc_pairs_d16_cell_type](figures/zpc_pairs_d16_cell_type.png)

6 cặp Z-PC1–Z-PC4 tô theo cell_type, 5,000 tế bào train (mẫu chung với PCA nếu có).

### zpc_pairs_d16_DonorID

![zpc_pairs_d16_DonorID](figures/zpc_pairs_d16_DonorID.png)

6 cặp Z-PC1–Z-PC4 tô theo DonorID, 5,000 tế bào train (mẫu chung với PCA nếu có).

### zpc_pairs_d16_Site

![zpc_pairs_d16_Site](figures/zpc_pairs_d16_Site.png)

6 cặp Z-PC1–Z-PC4 tô theo Site, 5,000 tế bào train (mẫu chung với PCA nếu có).

### zpc_box_d16

![zpc_box_d16](figures/zpc_box_d16.png)

Boxplot điểm Z-PC1–Z-PC4 theo cell_type (sắp theo median Z-PC1, không vẽ outlier), train n = 71,861.

### zpc_pairs_d32_cell_type

![zpc_pairs_d32_cell_type](figures/zpc_pairs_d32_cell_type.png)

6 cặp Z-PC1–Z-PC4 tô theo cell_type, 5,000 tế bào train (mẫu chung với PCA nếu có).

### zpc_pairs_d32_DonorID

![zpc_pairs_d32_DonorID](figures/zpc_pairs_d32_DonorID.png)

6 cặp Z-PC1–Z-PC4 tô theo DonorID, 5,000 tế bào train (mẫu chung với PCA nếu có).

### zpc_pairs_d32_Site

![zpc_pairs_d32_Site](figures/zpc_pairs_d32_Site.png)

6 cặp Z-PC1–Z-PC4 tô theo Site, 5,000 tế bào train (mẫu chung với PCA nếu có).

### zpc_box_d32

![zpc_box_d32](figures/zpc_box_d32.png)

Boxplot điểm Z-PC1–Z-PC4 theo cell_type (sắp theo median Z-PC1, không vẽ outlier), train n = 71,861.

### zpc_pairs_d64_cell_type

![zpc_pairs_d64_cell_type](figures/zpc_pairs_d64_cell_type.png)

6 cặp Z-PC1–Z-PC4 tô theo cell_type, 5,000 tế bào train (mẫu chung với PCA nếu có).

### zpc_pairs_d64_DonorID

![zpc_pairs_d64_DonorID](figures/zpc_pairs_d64_DonorID.png)

6 cặp Z-PC1–Z-PC4 tô theo DonorID, 5,000 tế bào train (mẫu chung với PCA nếu có).

### zpc_pairs_d64_Site

![zpc_pairs_d64_Site](figures/zpc_pairs_d64_Site.png)

6 cặp Z-PC1–Z-PC4 tô theo Site, 5,000 tế bào train (mẫu chung với PCA nếu có).

### zpc_box_d64

![zpc_box_d64](figures/zpc_box_d64.png)

Boxplot điểm Z-PC1–Z-PC4 theo cell_type (sắp theo median Z-PC1, không vẽ outlier), train n = 71,861.

### reconstruction

![reconstruction](figures/reconstruction.png)

NLL, MAE, calibration error theo n_latent, gene và protein, n = 7,365 mỗi tập.

### scib

![scib](figures/scib.png)

Metric scIB (0–1, cao hơn tốt hơn), batch = DonorID, nhãn = cell_type, n = 71,861.

## Bảng

- [`reconstruction.csv`](tables/reconstruction.csv)
- [`latent_stats.csv`](tables/latent_stats.csv)
- [`latent_pca_evr.csv`](tables/latent_pca_evr.csv)
- [`association_zpc_labels.csv`](tables/association_zpc_labels.csv)
- [`scib.csv`](tables/scib.csv)
