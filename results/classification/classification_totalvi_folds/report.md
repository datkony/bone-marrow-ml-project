# Phân loại totalVI, giao thức donor, encoder theo fold donor CV

Bước `classification_totalvi_folds` · 90,261 tế bào × 14,087 đặc trưng · seed 30
· tham số: `{'protocols': ['donor'], 'representations': ['totalvi'], 'representations_by_protocol': {}, 'standardize_latent': False, 'n_jobs': 8, 'seed': 30, 'save_predictions_protocols': ['donor'], 'calibration_models': ['logistic_regression'], 'calibration_bins': 10, 'overfitting': {'gap': 0.05, 'fold_fraction': 0.66}, 'runtime_check': {'factor': 5, 'min_seconds': 10}, 'models': {'dummy': {'enabled': True, 'fixed': {'strategy': 'most_frequent'}}, 'decision_tree': {'enabled': False, 'grid': {'criterion': ['gini', 'entropy'], 'max_depth': [10, 20, None], 'min_samples_leaf': [5, 20], 'class_weight': [None, 'balanced']}, 'fixed': {'splitter': 'best'}}, 'gaussian_nb': {'enabled': True, 'grid': {'var_smoothing': [1e-09, 1e-08, 1e-07]}}, 'logistic_regression': {'enabled': True, 'grid': {'C': [0.1, 1.0, 10.0], 'class_weight': [None, 'balanced']}, 'expand_at_edge': {'C': 10}, 'fixed': {'penalty': 'l2', 'solver': 'lbfgs', 'max_iter': 5000, 'tol': 0.0001, 'multi_class': 'multinomial'}}, 'mlp': {'enabled': False, 'grid': {'hidden_layer_sizes': [[64], [256]], 'alpha': [0.0001, 0.001]}, 'fixed': {'batch_size': 512, 'learning_rate_init': 0.001, 'max_iter': 100, 'early_stopping': True, 'n_iter_no_change': 8, 'validation_fraction': 0.1}}}}`

## Lý thuyết và phương pháp

> THIẾU `docs/eda/classification_totalvi_folds.md`.

## Kiểm chứng tự động (7/7 đạt)

| Kiểm tra | Kết quả | Chi tiết |
|---|---|---|
| Không dùng tế bào donor test 28045 (§6) | ĐẠT | donor dùng: ['10886', '11466', '12710', '13272', '15078', '16710', '18303', '19593'] |
| Train/validation và fold-train/fold-val không giao nhau | ĐẠT | 1 split |
| Metric hữu hạn, Macro-F1 ∈ [0, 1] | ĐẠT | 3 cấu hình |
| Softmax–Logistic: predict_proba mỗi mẫu tổng = 1 (§5.3) | ĐẠT | 1 mô hình |
| Mô hình cuối hội tụ (sau tối đa 1 lần nhân đôi max_iter, §5.3) | ĐẠT | tất cả hội tụ |
| Calibration Softmax: Brier/log-loss hữu hạn trên outer validation và mọi fold CV (§5.3, §6) | ĐẠT | 1 mô hình; Brier validation 0.345–0.345 |
| Thời gian refit không bất thường (≤ 5 × median fit fold CV cùng cấu hình hoặc ≤ 10s; I4) | ĐẠT | không ô nào bất thường |

## Phát hiện

- donor_7_1_1 / totalvi (23s): Dummy (most_frequent) {}; Gaussian NB {"var_smoothing": 1e-07} (biên lưới var_smoothing = 1e-07: giới hạn tìm kiếm, §5.3); Softmax–Logistic {"C": 1.0, "class_weight": "balanced"}.
- 2/2 cấu hình vượt baseline Dummy theo Macro-F1 validation (§5.3).
- donor / totalvi: Macro-F1 validation Gaussian NB 0.712, Softmax–Logistic 0.678, Dummy (most_frequent) 0.001; coverage 100%.
- Donor CV totalvi / Gaussian NB {"var_smoothing": 1e-07}: fold_0 0.540 (train 0.711, val n = 30,669, 42 lớp, coverage 95%); fold_1 0.546 (train 0.703, val n = 20,921, 41 lớp, coverage 93%); fold_2 0.596 (train 0.687, val n = 19,962, 39 lớp, coverage 100%) → 0.561 ± 0.031.
- Donor CV totalvi / Softmax–Logistic {"C": 1.0, "class_weight": "balanced"}: fold_0 0.538 (train 0.742, val n = 30,669, 42 lớp, coverage 95%); fold_1 0.562 (train 0.737, val n = 20,921, 41 lớp, coverage 93%); fold_2 0.610 (train 0.719, val n = 19,962, 39 lớp, coverage 100%) → 0.570 ± 0.037.
- Calibration donor_7_1_1/totalvi Softmax {"C": 1.0, "class_weight": "balanced"}: train-CV Brier 0.306 ± 0.042, log-loss 0.656 ± 0.091; outer validation Brier 0.345, log-loss 0.685.
- Phản ứng regularization (§6) donor_7_1_1/totalvi/Softmax–Logistic: train-CV / CV theo mức {"C": 0.1, "class_weight": "balanced"} → 0.722 / 0.567; {"C": 1.0, "class_weight": "balanced"} → 0.733 / 0.570; {"C": 10.0, "class_weight": "balanced"} → 0.735 / 0.570.

## Diễn giải kết quả

- 1/1 cấu hình Softmax được chọn dùng class_weight=balanced: xác suất bị kéo về phía lớp ít mẫu, không đọc như tần suất tự nhiên (§5.3); xem reliability từng lớp. Đây là đánh giá calibration, không fit calibrator (§6).
- 1/2 cấu hình có G_F1,obs ≥ 0.05 (ngưỡng cảnh báo §6); 1 cấu hình bị GẮN CỜ overfitting theo §6 (gap outer ≥ 0.05 và fold-val thấp hơn fold-train ở ≥ 2/3 fold): donor_7_1_1/totalvi/Softmax–Logistic (gap 0.10, 3/3 fold, gap fold TB 0.15). Mức 0,05 là ngưỡng vận hành, không phải kiểm định; random split còn chịu ảnh hưởng chung donor (§6).
- totalVI chỉ chạy giao thức donor: encoder học (không nhãn) trên cả 7 donor train, nên tế bào fold-validation của donor CV đã được encoder thấy — điểm CV totalVI có thể lạc quan hơn raw/PCA fit lại theo fold (hạn chế đã công bố); outer donor validation 13272 không bị ảnh hưởng (chỉ đi qua encoder cố định).
- Random split dùng lại donor cho cả train và validation nên điểm thường lạc quan hơn donor split; chênh lệch có thể do dịch chuyển phân bố donor/site, không chỉ overfitting (§6). Hai giao thức báo cáo riêng.

## Hình

### macro_f1_gap_donor

![macro_f1_gap_donor](figures/macro_f1_gap_donor.png)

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
