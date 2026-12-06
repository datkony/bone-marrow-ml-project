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
