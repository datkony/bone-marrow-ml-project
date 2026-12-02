### Mục đích

Kiểm tra embedding totalVI có ý nghĩa hay không bằng metric chuẩn của thư viện, theo cách các paper đánh giá totalVI và embedding đơn bào. Dùng toàn bộ chiều latent làm embedding; không xếp hạng hay chọn chiều (quyết định của nhóm, lệch khỏi phần ΔNLL hoán vị, chọn 6 chiều, 15 cặp của §5.2). Xuất tham số encoder ra `.pkl`.

### Lý thuyết

- **NLL tái tạo** (Gayoso et al. 2021; §5.2 "Lượng thông tin được bảo tồn"): lấy $z_n$ từ hậu nghiệm, tính trung bình $-\log p(x_n \mid z_n, \ell_n)$ (gene, nhị thức âm) và $-\log p(y_n \mid z_n)$ (protein, hỗn hợp nhị thức âm nền + tín hiệu). Càng thấp càng tốt. Tính trên donor validation (chưa tham gia train) và trên cùng số tế bào train; chênh lệch là phần mất khi sang donor mới.
- **ELBO** $= \mathbb{E}_q[\log p(x, y \mid z)] - \mathrm{KL}(q(z \mid x, y)\,\|\,p(z))$: cận dưới của log-likelihood biên, càng cao càng tốt.
- **MAE** giữa số đếm quan sát và trung bình của mẫu dự đoán hậu nghiệm; **calibration error** $= \big(1 - \frac{1}{NG}\sum_n\sum_g I_{ng}\big)^2$, $I_{ng}=1$ nếu giá trị quan sát nằm trong khoảng [min, max] của các mẫu dự đoán (Gayoso et al. 2021, Methods, công thức 31). Tách gene/protein.
- **scIB** (Luecken et al. 2022; dùng cho nhiệm vụ joint embedding NeurIPS 2021 trên chính bộ dữ liệu này): nhóm bảo tồn sinh học (isolated labels, NMI/ARI theo k-means, silhouette label, cLISI) và nhóm loại batch (BRAS, iLISI, kBET, graph connectivity). Mỗi metric thang 0–1, cao hơn tốt hơn; tổng = 0,6 × sinh học + 0,4 × batch.

### Cách thực hiện

| Nội dung | Thiết lập | Hàm |
|---|---|---|
| NLL gene/protein | Donor validation; train lấy ngẫu nhiên cùng số tế bào (seed 30) | `TOTALVI.get_reconstruction_error` |
| ELBO | Như trên | `TOTALVI.get_elbo` |
| MAE, calibration error | 150 mẫu dự đoán hậu nghiệm mỗi tế bào (như paper), chia khối 500 tế bào | `TOTALVI.posterior_predictive_sample`, `sklearn.metrics.mean_absolute_error` |
| scIB | Toàn bộ tế bào train; embedding PCA và totalVI tại d = 30/50/100; batch = `DonorID`, nhãn = `cell_type` | `scib_metrics.benchmark.Benchmarker` (mặc định, tắt PCR comparison) |
| Thống kê từng chiều (§5.2) | mean, median, variance, SD, min, max, tứ phân vị | `src.reduction.pca.score_stats` |
| Liên hệ nhãn (§5.2) | MI, η², Kruskal–Wallis cho mọi chiều | `src.reduction.pca.association` |
| Tham số encoder | `state_dict` encoder (numpy) + danh sách gene/protein + `init_params` | `pickle` |

- Tắt PCR comparison: metric này so với embedding chưa hiệu chỉnh batch; ở đây không embedding nào được hiệu chỉnh và mốc duy nhất là chính PCA (luôn 0 điểm).
- `scvi.criticism.PosteriorPredictiveCheck` không hỗ trợ TOTALVI (scvi-tools 1.3.3), nên MAE/calibration tính trực tiếp từ `posterior_predictive_sample`.
- `get_reconstruction_error` trả loss (NLL dương) dù docstring ghi "higher is better"; đã đối chiếu với phép tính trực tiếp từ decoder.

### Cách kiểm chứng

- `.pkl` đọc lại đúng từng tensor.
- Embedding đã lưu khớp kết quả mã hóa lại; cùng tế bào train/validation với embedding PCA.
- Mọi metric scIB hữu hạn.

### Đầu ra

`tables/reconstruction.csv`, `scib.csv`, `latent_stats.csv`, `association_latent_labels.csv`; `encoder_params/d<n>.pkl` (không commit); hình tái tạo theo `n_latent`, heatmap scIB.

### Cách đọc kết quả

- NLL/MAE thấp hơn, calibration error gần 0: tái tạo tốt. NLL validation gần NLL train: tổng quát hóa tốt sang donor mới.
- scIB bảo tồn sinh học của totalVI cao hơn PCA cùng d: embedding giữ cấu trúc loại tế bào tốt hơn.
- Không dùng biến batch khi train, nên điểm loại batch chỉ đo hiệu ứng donor còn lại, không phải hiệu chỉnh.
- Thước đo quyết định cho phân loại là Macro-F1 validation của Logistic Regression (§6), ở bước phân loại.

### Hạn chế

- Calibration error dùng khoảng [min, max] của 150 mẫu nên khoảng rộng; RNA thưa thường cho giá trị gần 0.
- Không có cell cycle conservation và trajectory conservation của NeurIPS 2021 (cần danh sách gene chu kỳ tế bào và chú giải quỹ đạo).
