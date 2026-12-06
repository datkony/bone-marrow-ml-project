# Phân loại (mô hình bật trong configs/classification.yaml; raw / PCA-90 / totalVI)

Bước `classification` · 90,261 tế bào × 14,087 đặc trưng · seed 30
· tham số: `{'protocols': ['donor', 'random'], 'representations': ['raw', 'pca', 'totalvi'], 'representations_by_protocol': {'random': ['raw', 'pca']}, 'standardize_latent': False, 'n_jobs': 8, 'seed': 30, 'save_predictions_protocols': ['donor'], 'calibration_models': ['logistic_regression'], 'calibration_bins': 10, 'overfitting': {'gap': 0.05, 'fold_fraction': 0.66}, 'runtime_check': {'factor': 5, 'min_seconds': 10}, 'models': {'dummy': {'enabled': True, 'fixed': {'strategy': 'most_frequent'}}, 'decision_tree': {'enabled': False, 'grid': {'criterion': ['gini', 'entropy'], 'max_depth': [10, 20, None], 'min_samples_leaf': [5, 20], 'class_weight': [None, 'balanced']}, 'fixed': {'splitter': 'best'}}, 'gaussian_nb': {'enabled': True, 'grid': {'var_smoothing': [1e-09, 1e-08, 1e-07]}}, 'logistic_regression': {'enabled': True, 'grid': {'C': [0.1, 1.0, 10.0], 'class_weight': [None, 'balanced']}, 'expand_at_edge': {'C': 10}, 'fixed': {'penalty': 'l2', 'solver': 'lbfgs', 'max_iter': 5000, 'tol': 0.0001, 'multi_class': 'multinomial'}}, 'mlp': {'enabled': False, 'grid': {'hidden_layer_sizes': [[64], [256]], 'alpha': [0.0001, 0.001]}, 'fixed': {'batch_size': 512, 'learning_rate_init': 0.001, 'max_iter': 100, 'early_stopping': True, 'n_iter_no_change': 8, 'validation_fraction': 0.1}}}}`

## Lý thuyết và phương pháp

### Mục đích

So sánh baseline `DummyClassifier` và ba bộ phân loại chính của `Proposal_do_an_hoc_may_ban_cuoi_cung.md` §5.3 (dòng 131–143) — Decision Tree, Gaussian Naïve Bayes, Softmax–Logistic — trên ba biểu diễn: ma trận P = 2.134 đặc trưng, PCA-90 và totalVI; theo hai giao thức chia của §6 (donor-held-out và random cell split). totalVI chỉ chạy giao thức donor (xem Hạn chế).

**Lệch kế hoạch (quyết định của nhóm):** §5.3 và §8.4 (GĐ2, GĐ4) xếp bốn bộ phân loại (Decision Tree, Gaussian NB, Softmax–Logistic, LinearSVC) trước giữa kỳ. Đợt giữa kỳ chỉ bật baseline Dummy + Gaussian NB + Softmax–Logistic (yêu cầu môn học: giảm chiều + trực quan hóa và ≥ 2 mô hình hoàn chỉnh); Decision Tree đã cài đặt nhưng tắt (`enabled: false`), LinearSVC để cuối kỳ (chưa cài đặt), MLP tắt. K-Means bị bỏ khỏi đồ án. Random split chỉ chạy seed 30 (§6 ghi 30/42/52). Random split không chạy totalVI (`representations_by_protocol`, xem Hạn chế).

### Lý thuyết

- **Dummy (most_frequent)**: luôn dự đoán lớp phổ biến nhất ở train; mốc không dùng feature (§5.3).
- **Decision Tree**: chia đệ quy theo ngưỡng một đặc trưng, chọn phép chia giảm nhiều nhất độ vẩn đục Gini $1-\sum_k p_k^2$ hoặc entropy $-\sum_k p_k\log p_k$; `max_depth`, `min_samples_leaf` kiểm soát độ phức tạp (§5.3).
- **Gaussian NB**: $p(y=k\mid x)\propto \pi_k\prod_j \mathcal N(x_j;\mu_{kj},\sigma^2_{kj}+\epsilon)$, $\epsilon$ = `var_smoothing` × phương sai lớn nhất; giả định độc lập có điều kiện là xấp xỉ (§5.3).
- **Softmax–Logistic**: $p(y=k\mid x)=e^{w_k^\top x+b_k}/\sum_r e^{w_r^\top x+b_r}$, tối thiểu log-loss + L2 $\frac{1}{2C}\lVert W\rVert^2$; `class_weight="balanced"` nhân trọng số lớp $k$ với $n/(Kn_k)$ (§5.3).
- **Macro-F1 trên $C_{train}$** = $\frac{1}{|C_{train}|}\sum_{c\in C_{train}} F1_c$ với `labels=C_train`, `zero_division=0` (lớp vắng ở hold-out có F1 = 0, không bị che); **Macro-F1_observed** chỉ trên lớp có mặt; $Coverage=|C_{observed}|/|C_{train}|$ (§6).
- **Generalization gap** $G_{F1,obs}=\text{MacroF1}_{train}(C^{val}_{observed})-\text{MacroF1}_{val}(C^{val}_{observed})$; ngưỡng cảnh báo 0,05 (§6). Tính cho outer split và cho từng fold CV (train = fold-train, val = fold-val).
- **Cờ overfitting (§6)**: gắn cờ khi $G_{F1,obs}$ outer ≥ 0,05 **và** Macro-F1 fold-val thấp hơn fold-train (cùng chiều) ở ≥ 2/3 fold ($\lceil 0{,}66\cdot 3\rceil = 2$). Phản ứng regularization: báo cáo train-CV/CV theo từng mức `C` (gồm mức mở rộng) và `var_smoothing` (bảng `regularization`).
- **Calibration Softmax (§5.3, §6)**: Brier đa lớp $BS=\frac1N\sum_i\sum_{c}(p_{ic}-\mathbb 1[y_i=c])^2$ (`brier_score_loss(labels=classes_)`, sklearn ≥ 1.7 tính đúng tổng theo lớp), log-loss $-\frac1N\sum_i\ln p_{i,y_i}$ (`log_loss(labels=classes_)`; epsilon của sklearn chỉ tránh log 0); reliability one-vs-rest từng lớp, 10 bin đều trên [0, 1] (`calibration_curve`), chỉ bin có mẫu, kèm số mẫu/bin. Danh sách lớp = `classes_` của mô hình ($C_{train}$ ở outer, $C^{(f)}_{train}$ ở fold). Không fit calibrator.

### Cách thực hiện

| Nội dung (mục) | Thiết lập | Hàm |
|---|---|---|
| Split (§6) | Đọc `results/splits/tables/assignments.csv`: donor 7/1/1 + random 4:1, 7:3, 6:4 (seed 30) | `data.build_splits` |
| Tập lớp (§4) | Outer split: $C_{train}$. Fold donor CV: $C^{(f)}_{train}$ ($m_f=2$, chỉ donor fold-train); fold-train/fold-val chỉ giữ tế bào thuộc tập lớp của fold. Fold random: $C_{train}$ | `splits.classes_in_donors` |
| raw (§5.1) | `Preprocessor` (seurat_v3 HVG, normalize/log1p, CLR, z-score) fit trên đúng fold-train/split-train | `RepresentationBuilder.build("raw")` |
| PCA-90 (§5.1, §5.2) | Trọng số khối B (`configs/pca.yaml` `modality_weighting`: mỗi khối × $1/\sqrt{\operatorname{Tr}\hat\Sigma_{m}}$ học trên fold-train/split-train), rồi PCA fit trên chính tập đó, giữ số PC nhỏ nhất đạt 90% EVR | `pca.modality_weights`, `PCA(n_components=0.9)` |
| totalVI (§5.1, §5.2) | Chỉ giao thức donor. Embedding encoder cố định, `n_latent = selected_n_latent()` (ELBO validation); thiếu thì bỏ qua và ghi trong báo cáo | `RepresentationBuilder.build("totalvi")` |
| Lưới (§5.3) | DT `criterion` gini/entropy × `max_depth` 10/20/None × `min_samples_leaf` 5/20 × `class_weight` None/balanced; GNB `var_smoothing` 1e-9/1e-8/1e-7; Logistic L2, `C` 0,1/1/10 × `class_weight` None/balanced, lbfgs, `max_iter` 5000, `tol` 1e-4, `multi_class="multinomial"` | `models.grid`, `make_model` |
| Hội tụ (§5.3) | `ConvergenceWarning` → nhân đôi `max_iter` một lần; vẫn không hội tụ → đánh dấu, loại khỏi chọn | `models.fit_model` |
| Chọn siêu tham số (§5.3, §6) | Macro-F1 CV trung bình cao nhất; chênh ≤ 0,01 coi là hòa → recall trung bình nhóm lớp có số mẫu train < median → SD qua fold nhỏ hơn → thời gian predict thấp hơn | `models.select` |
| Mở rộng lưới (§5.3) | Sau lưới chính, nếu `C` chọn ở biên 0,1/10 → chạy thêm đúng một mức theo hướng biên (0,01 hoặc 100; mọi `class_weight`) trên cùng fold rồi chọn lại; vẫn ở biên → ghi "giới hạn tìm kiếm". GaussianNB `var_smoothing` ở biên chỉ ghi giới hạn tìm kiếm (KH không có quy tắc mở rộng) | `models.expansion`, `models.at_edge` (`expand_at_edge` trong YAML) |
| Đánh giá (§6) | Fit lại cấu hình đã chọn trên toàn bộ split-train; outer validation: Macro-F1 ($C_{train}$), Macro-F1_observed, coverage, Accuracy, Weighted-F1, precision/recall/F1 từng lớp, confusion chuẩn hóa theo nhãn thật, $G_{F1,obs}$, thời gian fit/predict, peak RAM Python | `models.scores`, `per_class` |
| Theo fold (§6) | Mỗi ô lưới × fold: metric fold-val + Macro-F1 fold-train, $G_{F1,obs}$ fold; bảng từng fold donor CV của cấu hình chọn (Macro-F1, coverage, cỡ fold, số lớp) + mean ± SD | `_fit_score`, `donor_cv_selected` |
| Calibration (§5.3, §6) | Softmax–Logistic: Brier/log-loss mọi ô lưới × fold (train-CV) và outer validation; reliability từng lớp cho cấu hình chọn ở donor: OOF train-CV (gộp 3 fold, mỗi lớp chỉ từ fold có lớp đó) và donor validation | `models.calibration`, `models.reliability` |

Lựa chọn của nhóm: biểu diễn fit trên các tế bào dùng để fit bộ phân loại (đã lọc theo tập lớp); không z-score điểm PCA/latent (`standardize_latent: false`); mọi (fold × ô lưới) chạy song song `n_jobs` tiến trình; seed 30. Raw P = 2.134 giữ A (§5.3: "A là baseline cho ma trận kết hợp", B chỉ kiểm tra với PCA); PCA khóa B vì B đạt điều kiện chuyển A → B của §5.1 (bước `modality_weighting`). Ngưỡng kiểm tra thời gian refit (5 × median fit fold, tối thiểu 10 s) là lựa chọn của nhóm.

- Outer validation không tham gia chọn siêu tham số. Donor test `28045` không được đọc ở bất kỳ giao thức nào (random split chỉ lấy 7 donor train).

### Cách kiểm chứng

- Không tế bào nào của donor 28045; train/validation và fold-train/fold-val không giao nhau.
- Macro-F1 ∈ [0, 1]; Softmax–Logistic có `predict_proba` tổng = 1; mô hình cuối hội tụ.
- Brier/log-loss Softmax hữu hạn ở outer validation và mọi fold.
- Thời gian refit không vượt 5 × median thời gian fit fold CV của cùng cấu hình (và > 10 s): phát hiện máy ngủ/tranh chấp CPU làm hỏng cột thời gian (RQ2). Lần chạy chốt dùng `caffeinate -i` (macOS).
- Báo số cấu hình vượt baseline Dummy.

### Đầu ra

`tables/summary.csv` (một dòng/split × biểu diễn × mô hình: tham số chọn, số chiều, metric `val_*`/`train_*`, `gap_f1_obs`, `val_brier`/`val_log_loss` (Softmax), CV mean ± SD, số fold val < train, `overfit_flag`, thời gian, RAM, hội tụ), `cv_results.csv` (mọi ô lưới × fold, gồm mức mở rộng; metric fold-val, `train_macro_f1*`, `gap_f1_obs`, `brier`, `log_loss`), `grid_expansion.csv`, `regularization.csv` (train-CV/CV theo từng cấu hình), `donor_cv_selected.csv` (từng fold donor CV của cấu hình chọn), `reliability.csv`, `folds.csv` (cỡ, số lớp, coverage, số PC của từng fold), `per_class.csv`, `confusion.csv`, `predictions_val.csv` (chỉ donor); `models/*.joblib` (không commit); hình `macro_f1_gap_<protocol>`, `confusion_best_donor`, `reliability_donor_val`, `reliability_donor_cv`.

### Cách đọc kết quả

- So sánh mô hình/biểu diễn trong cùng giao thức; không gộp donor và random vào một bảng như các lần thử tương đương (§6).
- Mô hình không vượt Dummy theo Macro-F1 thì lợi ích dự đoán chưa được chứng minh (§5.3).
- Đọc Macro-F1 trên $C_{train}$ cùng coverage và Macro-F1_observed; F1 của lớp vắng ở hold-out không phải hiệu năng đã kiểm chứng (§6).
- $G_{F1,obs}\ge 0{,}05$ chỉ là cảnh báo; cờ overfitting cần thêm điều kiện ≥ 2/3 fold; donor split thấp hơn random có thể do dịch chuyển phân bố, không chỉ overfitting (§6).
- Donor validation 13272 chỉ có 5 tế bào `Plasma cell IGKC-` (xem `eda/labels`): một lớp hiếm F1 = 0 kéo Macro-F1 donor xuống $1/|C_{train}|$ ≈ 0,03; đọc cùng `per_class.csv`.
- Calibration: `class_weight="balanced"` đẩy xác suất về phía lớp ít mẫu, nên xác suất không đọc như tần suất tự nhiên (§5.3); Brier/log-loss so sánh giữa biểu diễn trong cùng giao thức.

### Hạn chế / chưa làm

- **Random split không chạy totalVI (quyết định của nhóm, B1):** encoder totalVI được train trên toàn bộ 71.861 tế bào của 7 donor train, mà random split cũng lấy tế bào từ chính 7 donor đó, nên tế bào random validation đã đi qua bước train totalVI (không nhãn). §5.1 yêu cầu train totalVI "chỉ trên donor train hoặc train partition tương ứng", nên ô random/totalVI sẽ là transductive, không so được với raw/PCA (fit lại theo split). Train lại totalVI cho từng `RATIO_*` (~3 × 100 phút CPU) để cuối kỳ nếu cần.
- **Donor CV trên totalVI (hạn chế đã công bố):** encoder đã thấy tế bào fold-validation (không nhãn) nên điểm CV totalVI (dùng để chọn siêu tham số) có thể lạc quan hơn raw/PCA; train lại theo từng fold nằm ngoài ngân sách. Outer donor validation 13272 không bị ảnh hưởng (chỉ đi qua encoder cố định).
- GaussianNB: `var_smoothing` ở biên lưới (raw) là giới hạn tìm kiếm; KH không có quy tắc mở rộng cho GNB nên không mở rộng.
- Chưa làm: LinearSVC (cuối kỳ), learning curve, độ nhạy $m_f=3$ theo Macro-F1, seed 42/52, bootstrap theo donor, PSI/TVD dịch chuyển phân bố, chốt cấu hình cuối bằng donor validation, đánh giá donor test.
- Peak RAM đo bằng `tracemalloc` (allocation Python/NumPy, không gồm bộ nhớ native của BLAS).

## Kiểm chứng tự động (7/7 đạt)

| Kiểm tra | Kết quả | Chi tiết |
|---|---|---|
| Không dùng tế bào donor test 28045 (§6) | ĐẠT | donor dùng: ['10886', '11466', '12710', '13272', '15078', '16710', '18303', '19593'] |
| Train/validation và fold-train/fold-val không giao nhau | ĐẠT | 4 split |
| Metric hữu hạn, Macro-F1 ∈ [0, 1] | ĐẠT | 27 cấu hình |
| Softmax–Logistic: predict_proba mỗi mẫu tổng = 1 (§5.3) | ĐẠT | 9 mô hình |
| Mô hình cuối hội tụ (sau tối đa 1 lần nhân đôi max_iter, §5.3) | ĐẠT | tất cả hội tụ |
| Calibration Softmax: Brier/log-loss hữu hạn trên outer validation và mọi fold CV (§5.3, §6) | ĐẠT | 9 mô hình; Brier validation 0.134–0.343 |
| Thời gian refit không bất thường (≤ 5 × median fit fold CV cùng cấu hình hoặc ≤ 10s; I4) | ĐẠT | không ô nào bất thường |

## Phát hiện

- random: không chạy totalvi (`representations_by_protocol`; B1: encoder totalVI train trên cả 7 donor train nên đã thấy tế bào random validation, §5.1).
- donor_7_1_1 / raw (472s): Dummy (most_frequent) {}; Gaussian NB {"var_smoothing": 1e-07} (biên lưới var_smoothing = 1e-07: giới hạn tìm kiếm, §5.3); Softmax–Logistic {"C": 0.01, "class_weight": "balanced"} (biên lưới C = 0.01: giới hạn tìm kiếm, §5.3).
- donor_7_1_1 / pca (171s): Dummy (most_frequent) {}; Gaussian NB {"var_smoothing": 1e-09} (biên lưới var_smoothing = 1e-09: giới hạn tìm kiếm, §5.3); Softmax–Logistic {"C": 0.1, "class_weight": "balanced"}.
- donor_7_1_1 / totalvi (19s): Dummy (most_frequent) {}; Gaussian NB {"var_smoothing": 1e-08}; Softmax–Logistic {"C": 0.01, "class_weight": "balanced"} (biên lưới C = 0.01: giới hạn tìm kiếm, §5.3).
- RATIO_4_1_s30 / raw (251s): Dummy (most_frequent) {}; Gaussian NB {"var_smoothing": 1e-07} (biên lưới var_smoothing = 1e-07: giới hạn tìm kiếm, §5.3); Softmax–Logistic {"C": 0.01, "class_weight": "balanced"} (biên lưới C = 0.01: giới hạn tìm kiếm, §5.3).
- RATIO_4_1_s30 / pca (111s): Dummy (most_frequent) {}; Gaussian NB {"var_smoothing": 1e-08}; Softmax–Logistic {"C": 1.0, "class_weight": "balanced"}.
- RATIO_7_3_s30 / raw (205s): Dummy (most_frequent) {}; Gaussian NB {"var_smoothing": 1e-07} (biên lưới var_smoothing = 1e-07: giới hạn tìm kiếm, §5.3); Softmax–Logistic {"C": 0.01, "class_weight": "balanced"} (biên lưới C = 0.01: giới hạn tìm kiếm, §5.3).
- RATIO_7_3_s30 / pca (101s): Dummy (most_frequent) {}; Gaussian NB {"var_smoothing": 1e-07} (biên lưới var_smoothing = 1e-07: giới hạn tìm kiếm, §5.3); Softmax–Logistic {"C": 1.0, "class_weight": "balanced"}.
- RATIO_6_4_s30 / raw (167s): Dummy (most_frequent) {}; Gaussian NB {"var_smoothing": 1e-07} (biên lưới var_smoothing = 1e-07: giới hạn tìm kiếm, §5.3); Softmax–Logistic {"C": 0.01, "class_weight": "balanced"} (biên lưới C = 0.01: giới hạn tìm kiếm, §5.3).
- RATIO_6_4_s30 / pca (82s): Dummy (most_frequent) {}; Gaussian NB {"var_smoothing": 1e-07} (biên lưới var_smoothing = 1e-07: giới hạn tìm kiếm, §5.3); Softmax–Logistic {"C": 1.0, "class_weight": "balanced"}.
- 18/18 cấu hình vượt baseline Dummy theo Macro-F1 validation (§5.3).
- donor / pca: Macro-F1 validation Softmax–Logistic 0.765, Gaussian NB 0.627, Dummy (most_frequent) 0.001; coverage 100%.
- donor / raw: Macro-F1 validation Softmax–Logistic 0.776, Gaussian NB 0.357, Dummy (most_frequent) 0.001; coverage 100%.
- donor / totalvi: Macro-F1 validation Gaussian NB 0.712, Softmax–Logistic 0.689, Dummy (most_frequent) 0.001; coverage 100%.
- random / pca: Macro-F1 validation Softmax–Logistic 0.838, Gaussian NB 0.665, Dummy (most_frequent) 0.013; coverage 100%.
- random / raw: Macro-F1 validation Softmax–Logistic 0.820, Gaussian NB 0.320, Dummy (most_frequent) 0.013; coverage 100%.
- Donor CV raw / Gaussian NB {"var_smoothing": 1e-07}: fold_0 0.244 (train 0.450, val n = 30,669, 42 lớp, coverage 95%); fold_1 0.233 (train 0.414, val n = 20,921, 41 lớp, coverage 93%); fold_2 0.275 (train 0.415, val n = 19,962, 39 lớp, coverage 100%) → 0.250 ± 0.022.
- Donor CV raw / Softmax–Logistic {"C": 0.01, "class_weight": "balanced"}: fold_0 0.598 (train 0.993, val n = 30,669, 42 lớp, coverage 95%); fold_1 0.606 (train 0.985, val n = 20,921, 41 lớp, coverage 93%); fold_2 0.671 (train 0.990, val n = 19,962, 39 lớp, coverage 100%) → 0.625 ± 0.040.
- Donor CV pca / Gaussian NB {"var_smoothing": 1e-09}: fold_0 0.473 (train 0.749, val n = 30,669, 42 lớp, coverage 95%); fold_1 0.481 (train 0.699, val n = 20,921, 41 lớp, coverage 93%); fold_2 0.545 (train 0.696, val n = 19,962, 39 lớp, coverage 100%) → 0.500 ± 0.039.
- Donor CV pca / Softmax–Logistic {"C": 0.1, "class_weight": "balanced"}: fold_0 0.583 (train 0.839, val n = 30,669, 42 lớp, coverage 95%); fold_1 0.623 (train 0.850, val n = 20,921, 41 lớp, coverage 93%); fold_2 0.690 (train 0.831, val n = 19,962, 39 lớp, coverage 100%) → 0.632 ± 0.054.
- Donor CV totalvi / Gaussian NB {"var_smoothing": 1e-08}: fold_0 0.553 (train 0.717, val n = 30,669, 42 lớp, coverage 95%); fold_1 0.548 (train 0.701, val n = 20,921, 41 lớp, coverage 93%); fold_2 0.617 (train 0.690, val n = 19,962, 39 lớp, coverage 100%) → 0.573 ± 0.039.
- Donor CV totalvi / Softmax–Logistic {"C": 0.01, "class_weight": "balanced"}: fold_0 0.566 (train 0.706, val n = 30,669, 42 lớp, coverage 95%); fold_1 0.543 (train 0.702, val n = 20,921, 41 lớp, coverage 93%); fold_2 0.602 (train 0.694, val n = 19,962, 39 lớp, coverage 100%) → 0.571 ± 0.030.
- Calibration donor_7_1_1/raw Softmax {"C": 0.01, "class_weight": "balanced"}: train-CV Brier 0.240 ± 0.023, log-loss 0.549 ± 0.048; outer validation Brier 0.228, log-loss 0.521.
- Calibration donor_7_1_1/pca Softmax {"C": 0.1, "class_weight": "balanced"}: train-CV Brier 0.301 ± 0.045, log-loss 0.693 ± 0.135; outer validation Brier 0.279, log-loss 0.588.
- Calibration donor_7_1_1/totalvi Softmax {"C": 0.01, "class_weight": "balanced"}: train-CV Brier 0.326 ± 0.015, log-loss 0.733 ± 0.042; outer validation Brier 0.343, log-loss 0.702.
- Calibration RATIO_4_1_s30/raw Softmax {"C": 0.01, "class_weight": "balanced"}: train-CV Brier 0.137 ± 0.003, log-loss 0.286 ± 0.007; outer validation Brier 0.134, log-loss 0.283.
- Calibration RATIO_4_1_s30/pca Softmax {"C": 1.0, "class_weight": "balanced"}: train-CV Brier 0.141 ± 0.003, log-loss 0.300 ± 0.005; outer validation Brier 0.136, log-loss 0.284.
- Calibration RATIO_7_3_s30/raw Softmax {"C": 0.01, "class_weight": "balanced"}: train-CV Brier 0.138 ± 0.001, log-loss 0.288 ± 0.004; outer validation Brier 0.134, log-loss 0.283.
- Calibration RATIO_7_3_s30/pca Softmax {"C": 1.0, "class_weight": "balanced"}: train-CV Brier 0.144 ± 0.003, log-loss 0.307 ± 0.005; outer validation Brier 0.139, log-loss 0.292.
- Calibration RATIO_6_4_s30/raw Softmax {"C": 0.01, "class_weight": "balanced"}: train-CV Brier 0.143 ± 0.003, log-loss 0.299 ± 0.005; outer validation Brier 0.134, log-loss 0.281.
- Calibration RATIO_6_4_s30/pca Softmax {"C": 1.0, "class_weight": "balanced"}: train-CV Brier 0.148 ± 0.003, log-loss 0.319 ± 0.005; outer validation Brier 0.139, log-loss 0.293.
- Mở rộng lưới (§5.3) donor_7_1_1/raw/Softmax–Logistic: C = 0.1 ở biên [0.1, 1.0, 10.0] → thêm 0.01; chọn {"C": 0.01, "class_weight": "balanced"} — vẫn ở biên: giới hạn tìm kiếm, không mở rộng tiếp.
- Mở rộng lưới (§5.3) donor_7_1_1/pca/Softmax–Logistic: C = 0.1 ở biên [0.1, 1.0, 10.0] → thêm 0.01; chọn {"C": 0.1, "class_weight": "balanced"}.
- Mở rộng lưới (§5.3) donor_7_1_1/totalvi/Softmax–Logistic: C = 0.1 ở biên [0.1, 1.0, 10.0] → thêm 0.01; chọn {"C": 0.01, "class_weight": "balanced"} — vẫn ở biên: giới hạn tìm kiếm, không mở rộng tiếp.
- Mở rộng lưới (§5.3) RATIO_4_1_s30/raw/Softmax–Logistic: C = 0.1 ở biên [0.1, 1.0, 10.0] → thêm 0.01; chọn {"C": 0.01, "class_weight": "balanced"} — vẫn ở biên: giới hạn tìm kiếm, không mở rộng tiếp.
- Mở rộng lưới (§5.3) RATIO_7_3_s30/raw/Softmax–Logistic: C = 0.1 ở biên [0.1, 1.0, 10.0] → thêm 0.01; chọn {"C": 0.01, "class_weight": "balanced"} — vẫn ở biên: giới hạn tìm kiếm, không mở rộng tiếp.
- Mở rộng lưới (§5.3) RATIO_6_4_s30/raw/Softmax–Logistic: C = 0.1 ở biên [0.1, 1.0, 10.0] → thêm 0.01; chọn {"C": 0.01, "class_weight": "balanced"} — vẫn ở biên: giới hạn tìm kiếm, không mở rộng tiếp.
- Phản ứng regularization (§6) donor_7_1_1/raw/Softmax–Logistic: train-CV / CV theo mức {"C": 0.01, "class_weight": "balanced"} → 0.989 / 0.625; {"C": 0.1, "class_weight": "balanced"} → 1.000 / 0.615; {"C": 1.0, "class_weight": "balanced"} → 1.000 / 0.614; {"C": 10.0, "class_weight": "balanced"} → 1.000 / 0.611.
- Phản ứng regularization (§6) donor_7_1_1/pca/Softmax–Logistic: train-CV / CV theo mức {"C": 0.01, "class_weight": "balanced"} → 0.729 / 0.586; {"C": 0.1, "class_weight": "balanced"} → 0.840 / 0.632; {"C": 1.0, "class_weight": "balanced"} → 0.925 / 0.636; {"C": 10.0, "class_weight": "balanced"} → 0.978 / 0.626.
- Phản ứng regularization (§6) donor_7_1_1/totalvi/Softmax–Logistic: train-CV / CV theo mức {"C": 0.01, "class_weight": "balanced"} → 0.700 / 0.571; {"C": 0.1, "class_weight": "balanced"} → 0.724 / 0.571; {"C": 1.0, "class_weight": "balanced"} → 0.734 / 0.566; {"C": 10.0, "class_weight": "balanced"} → 0.736 / 0.563.
- Phản ứng regularization (§6) RATIO_4_1_s30/raw/Softmax–Logistic: train-CV / CV theo mức {"C": 0.01, "class_weight": "balanced"} → 0.991 / 0.816; {"C": 0.1, "class_weight": "balanced"} → 1.000 / 0.809; {"C": 1.0, "class_weight": "balanced"} → 1.000 / 0.807; {"C": 10.0, "class_weight": "balanced"} → 1.000 / 0.801.
- Phản ứng regularization (§6) RATIO_4_1_s30/pca/Softmax–Logistic: train-CV / CV theo mức {"C": 0.1, "class_weight": "balanced"} → 0.860 / 0.815; {"C": 1.0, "class_weight": "balanced"} → 0.934 / 0.835; {"C": 10.0, "class_weight": "balanced"} → 0.982 / 0.831.
- Phản ứng regularization (§6) RATIO_7_3_s30/raw/Softmax–Logistic: train-CV / CV theo mức {"C": 0.01, "class_weight": "balanced"} → 0.992 / 0.815; {"C": 0.1, "class_weight": "balanced"} → 1.000 / 0.807; {"C": 1.0, "class_weight": "balanced"} → 1.000 / 0.807; {"C": 10.0, "class_weight": "balanced"} → 1.000 / 0.801.
- Phản ứng regularization (§6) RATIO_7_3_s30/pca/Softmax–Logistic: train-CV / CV theo mức {"C": 0.1, "class_weight": "balanced"} → 0.861 / 0.813; {"C": 1.0, "class_weight": "balanced"} → 0.936 / 0.832; {"C": 10.0, "class_weight": "balanced"} → 0.982 / 0.830.
- Phản ứng regularization (§6) RATIO_6_4_s30/raw/Softmax–Logistic: train-CV / CV theo mức {"C": 0.01, "class_weight": "balanced"} → 0.993 / 0.806; {"C": 0.1, "class_weight": "balanced"} → 1.000 / 0.800; {"C": 1.0, "class_weight": "balanced"} → 1.000 / 0.801; {"C": 10.0, "class_weight": "balanced"} → 1.000 / 0.792.
- Phản ứng regularization (§6) RATIO_6_4_s30/pca/Softmax–Logistic: train-CV / CV theo mức {"C": 0.1, "class_weight": "balanced"} → 0.859 / 0.806; {"C": 1.0, "class_weight": "balanced"} → 0.937 / 0.827; {"C": 10.0, "class_weight": "balanced"} → 0.983 / 0.826.

## Diễn giải kết quả

- 9/9 cấu hình Softmax được chọn dùng class_weight=balanced: xác suất bị kéo về phía lớp ít mẫu, không đọc như tần suất tự nhiên (§5.3); xem reliability từng lớp. Đây là đánh giá calibration, không fit calibrator (§6).
- 15/18 cấu hình có G_F1,obs ≥ 0.05 (ngưỡng cảnh báo §6); 15 cấu hình bị GẮN CỜ overfitting theo §6 (gap outer ≥ 0.05 và fold-val thấp hơn fold-train ở ≥ 2/3 fold): donor_7_1_1/raw/Gaussian NB (gap 0.06, 3/3 fold, gap fold TB 0.17), donor_7_1_1/raw/Softmax–Logistic (gap 0.21, 3/3 fold, gap fold TB 0.34), donor_7_1_1/pca/Gaussian NB (gap 0.07, 3/3 fold, gap fold TB 0.19), donor_7_1_1/pca/Softmax–Logistic (gap 0.10, 3/3 fold, gap fold TB 0.19), donor_7_1_1/totalvi/Softmax–Logistic (gap 0.06, 3/3 fold, gap fold TB 0.12), RATIO_4_1_s30/raw/Gaussian NB (gap 0.11, 3/3 fold, gap fold TB 0.15), RATIO_4_1_s30/raw/Softmax–Logistic (gap 0.17, 3/3 fold, gap fold TB 0.18), RATIO_4_1_s30/pca/Softmax–Logistic (gap 0.09, 3/3 fold, gap fold TB 0.10), RATIO_7_3_s30/raw/Gaussian NB (gap 0.13, 3/3 fold, gap fold TB 0.17), RATIO_7_3_s30/raw/Softmax–Logistic (gap 0.17, 3/3 fold, gap fold TB 0.18), RATIO_7_3_s30/pca/Softmax–Logistic (gap 0.09, 3/3 fold, gap fold TB 0.10), RATIO_6_4_s30/raw/Gaussian NB (gap 0.14, 3/3 fold, gap fold TB 0.19), RATIO_6_4_s30/raw/Softmax–Logistic (gap 0.17, 3/3 fold, gap fold TB 0.19), RATIO_6_4_s30/pca/Gaussian NB (gap 0.05, 3/3 fold, gap fold TB 0.09), RATIO_6_4_s30/pca/Softmax–Logistic (gap 0.09, 3/3 fold, gap fold TB 0.11). Mức 0,05 là ngưỡng vận hành, không phải kiểm định; random split còn chịu ảnh hưởng chung donor (§6).
- totalVI chỉ chạy giao thức donor: encoder học (không nhãn) trên cả 7 donor train, nên tế bào fold-validation của donor CV đã được encoder thấy — điểm CV totalVI có thể lạc quan hơn raw/PCA fit lại theo fold (hạn chế đã công bố); outer donor validation 13272 không bị ảnh hưởng (chỉ đi qua encoder cố định).
- Random split dùng lại donor cho cả train và validation nên điểm thường lạc quan hơn donor split; chênh lệch có thể do dịch chuyển phân bố donor/site, không chỉ overfitting (§6). Hai giao thức báo cáo riêng.

## Hình

### macro_f1_gap_donor

![macro_f1_gap_donor](figures/macro_f1_gap_donor.png)

Trên: Macro-F1 outer validation trên C_train (không dùng để chọn siêu tham số). Dưới: G_F1,obs; đường đứt = ngưỡng cảnh báo 0.05 (§6).

### macro_f1_gap_random

![macro_f1_gap_random](figures/macro_f1_gap_random.png)

Trên: Macro-F1 outer validation trên C_train (không dùng để chọn siêu tham số). Dưới: G_F1,obs; đường đứt = ngưỡng cảnh báo 0.05 (§6).

### confusion_best_donor

![confusion_best_donor](figures/confusion_best_donor.png)

Chuẩn hóa theo nhãn thật (đường chéo = recall); cấu hình có Macro-F1 donor validation cao nhất; hàng rỗng = lớp vắng ở validation.

### reliability_donor_val

![reliability_donor_val](figures/reliability_donor_val.png)

Reliability diagram từng lớp C_train, cấu hình Softmax–Logistic đã chọn (theo class_weight đã chọn) của mỗi biểu diễn; donor validation; chỉ vẽ bin có mẫu, cỡ điểm ∝ log10(số mẫu/bin), số mẫu/bin trong `tables/reliability.csv`; n+ = số tế bào thật thuộc lớp. Đường chéo = calibration hoàn hảo; lớp vắng (n+ = 0) chỉ cho thấy xác suất gán nhầm.

### reliability_donor_cv

![reliability_donor_cv](figures/reliability_donor_cv.png)

Reliability diagram từng lớp C_train, cấu hình Softmax–Logistic đã chọn (theo class_weight đã chọn) của mỗi biểu diễn; train-CV (OOF, donor CV); chỉ vẽ bin có mẫu, cỡ điểm ∝ log10(số mẫu/bin), số mẫu/bin trong `tables/reliability.csv`; n+ = số tế bào thật thuộc lớp. Đường chéo = calibration hoàn hảo; lớp vắng (n+ = 0) chỉ cho thấy xác suất gán nhầm.

## Bảng

- [`summary.csv`](tables/summary.csv)
- [`per_class.csv`](tables/per_class.csv)
- [`confusion.csv`](tables/confusion.csv)
- [`cv_results.csv`](tables/cv_results.csv)
- [`predictions_val.csv`](tables/predictions_val.csv)
- [`folds.csv`](tables/folds.csv)
- [`grid_expansion.csv`](tables/grid_expansion.csv)
- [`reliability.csv`](tables/reliability.csv)
- [`regularization.csv`](tables/regularization.csv)
- [`donor_cv_selected.csv`](tables/donor_cv_selected.csv)
