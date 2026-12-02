# totalVI: đánh giá embedding bằng metric chuẩn (tái tạo validation, scIB)

Bước `totalvi_eval` · 90,261 tế bào × 14,087 đặc trưng · seed 30
· tham số: `{'n_ppc_samples': 150, 'n_latent': [30, 50, 100], 'seed': 30, 'batch_key': None}`

## Lý thuyết và phương pháp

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

## Kiểm chứng tự động (7/7 đạt)

| Kiểm tra | Kết quả | Chi tiết |
|---|---|---|
| d=30: encoder_params/d30.pkl đọc lại đúng tham số | ĐẠT | 29 tensor, 1,177,921 tham số |
| d=30: embedding đã lưu khớp encoder và cùng tế bào với PCA | ĐẠT | train (68539, 30), val (6767, 30) |
| d=50: encoder_params/d50.pkl đọc lại đúng tham số | ĐẠT | 29 tensor, 1,188,201 tham số |
| d=50: embedding đã lưu khớp encoder và cùng tế bào với PCA | ĐẠT | train (68539, 50), val (6767, 50) |
| d=100: encoder_params/d100.pkl đọc lại đúng tham số | ĐẠT | 29 tensor, 1,213,901 tham số |
| d=100: embedding đã lưu khớp encoder và cùng tế bào với PCA | ĐẠT | train (68539, 100), val (6767, 100) |
| Mọi metric scIB hữu hạn | ĐẠT | 12 metric × 6 embedding |

## Phát hiện

- d=30 protein: NLL/tế bào validation 498.9 (train 337.4, +47.8%); MAE 74.176; calibration error 0.0447.
- d=30 rna: NLL/tế bào validation 589.3 (train 495.6, +18.9%); MAE 0.365; calibration error 0.0000.
- d=50 protein: NLL/tế bào validation 498.9 (train 338.0, +47.6%); MAE 71.848; calibration error 0.0363.
- d=50 rna: NLL/tế bào validation 590.3 (train 497.1, +18.7%); MAE 0.380; calibration error 0.0000.
- d=100 protein: NLL/tế bào validation 498.8 (train 338.5, +47.4%); MAE 76.072; calibration error 0.0408.
- d=100 rna: NLL/tế bào validation 591.6 (train 497.7, +18.9%); MAE 0.339; calibration error 0.0000.

## Diễn giải kết quả

- NLL validation gần như không đổi theo d (chênh giữa các d: gene 0.4%, protein 0.0%): tăng số chiều latent không cải thiện tái tạo; d nhỏ đủ giữ thông tin.
- Donor validation khó tái tạo hơn train: NLL cao hơn 19% (gene), 48% (protein); MAE protein gấp 2.0 lần. Protein lệch mạnh hơn RNA, khớp với dịch chuyển ADT ở bước tiền xử lý.
- Calibration error RNA ≈ 0 ở mọi d: khoảng [min, max] của các mẫu dự đoán phủ gần hết giá trị RNA thưa, nên metric này không phân biệt cấu hình với RNA; dựa vào NLL và MAE.
- d=30: scIB bảo tồn sinh học totalVI 0.618 vs PCA 0.629; loại batch (DonorID) 0.378 vs 0.411; tổng 0.522 vs 0.542.
- d=50: scIB bảo tồn sinh học totalVI 0.612 vs PCA 0.632; loại batch (DonorID) 0.382 vs 0.420; tổng 0.520 vs 0.547.
- d=100: scIB bảo tồn sinh học totalVI 0.629 vs PCA 0.622; loại batch (DonorID) 0.380 vs 0.407; tổng 0.529 vs 0.536.
- Bảo tồn sinh học của totalVI và PCA tương đương (chênh -0.019 đến +0.007): totalVI không giữ cấu trúc loại tế bào tốt hơn PCA trên dữ liệu này.
- iLISI totalVI 0.001 so với PCA 0.049, kBET 0.049 so với 0.102: láng giềng trong latent totalVI hầu như cùng donor, tức totalVI giữ hiệu ứng donor mạnh hơn PCA. Train không dùng biến batch (`batch_key: null`) nên mô hình tự do mã hóa khác biệt donor; §5.1 cho phép dùng Site làm biến batch.
- Thước đo quyết định là Macro-F1 validation của Logistic Regression trên embedding, ở bước phân loại (§6).

## Hình

### reconstruction

![reconstruction](figures/reconstruction.png)

NLL, MAE, calibration error theo n_latent, gene và protein, n = 6,767 mỗi tập.

### scib

![scib](figures/scib.png)

Metric scIB (0–1, cao hơn tốt hơn), batch = DonorID, nhãn = cell_type, n = 68,539.

## Bảng

- [`reconstruction.csv`](tables/reconstruction.csv)
- [`latent_stats.csv`](tables/latent_stats.csv)
- [`association_latent_labels.csv`](tables/association_latent_labels.csv)
- [`scib.csv`](tables/scib.csv)
