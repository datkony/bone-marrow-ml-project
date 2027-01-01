# Phân loại (4 classifier + Dummy; raw / PCA-90 / totalVI; không CV, 3 seed random)

Bước `classification` · 90,261 tế bào × 14,087 đặc trưng · seed 30
· tham số: `{'protocols': ['donor', 'random'], 'random_ratios': None, 'random_seeds': None, 'representations': ['raw', 'pca', 'totalvi'], 'representations_by_protocol': {'donor': ['raw', 'pca', 'totalvi'], 'random': ['raw', 'pca']}, 'standardize_latent': False, 'n_jobs': 1, 'seed': 30, 'save_per_seed': True, 'per_seed_dir': 'seeds', 'save_predictions_protocols': ['donor', 'random'], 'calibration_models': ['logistic_regression'], 'calibration_bins': 10, 'selection': {'tolerance': 0.01, 'random_aggregate_seed_sd': True}, 'overfitting': {'gap': 0.05, 'seed_fraction': 0.66}, 'sklearn_version_note': 'scikit-learn 1.8.0: LogisticRegression bỏ multi_class (lbfgs mặc định multinomial); LinearSVC ở sklearn.svm', 'models': {'dummy': {'enabled': True, 'fixed': {'strategy': 'most_frequent'}}, 'decision_tree': {'enabled': False, 'grid': {'criterion': ['gini', 'entropy'], 'max_depth': [10, 20, None], 'min_samples_leaf': [5, 20], 'class_weight': [None, 'balanced']}, 'fixed': {'splitter': 'best'}}, 'gaussian_nb': {'enabled': False, 'grid': {'var_smoothing': [1e-09, 1e-08, 1e-07]}}, 'logistic_regression': {'enabled': True, 'grid': {'C': [0.1, 1.0, 10.0], 'class_weight': [None, 'balanced']}, 'expand_at_edge': {'C': 10}, 'fixed': {'solver': 'lbfgs', 'max_iter': 1000, 'tol': 0.0001}}, 'linear_svc': {'enabled': False, 'grid': {'C': [0.1, 1.0, 10.0], 'class_weight': [None, 'balanced']}, 'expand_at_edge': {'C': 10}, 'fixed': {'max_iter': 5000, 'tol': 0.0001, 'dual': False}, 'fixed_by_representation': {'raw': {'max_iter': 200, 'tol': 1.0, 'dual': False}}}}}`

## Lý thuyết và phương pháp

> THIẾU `docs/eda/classification.md`.

## Kiểm chứng tự động (9/9 đạt)

| Kiểm tra | Kết quả | Chi tiết |
|---|---|---|
| Nhánh donor-held-out không dùng tế bào donor test 28045 (§6; nhánh random dùng cả 9 donor) | ĐẠT | donor dùng ở nhánh donor: ['10886', '11466', '12710', '13272', '15078', '16710', '18303', '19593'] |
| Train/validation không giao nhau; không fold CV cho classifier (§6 dòng 186/190/223) | ĐẠT | 10 split; không có fold |
| Random: đúng tỷ lệ × seed đã cấu hình trên toàn bộ 9 donor (§6 dòng 190) | ĐẠT | tỷ lệ ['RATIO_4_1', 'RATIO_6_4', 'RATIO_7_3']; seed [30, 42, 52]; 9 donor; 9 split |
| Metric hữu hạn, Macro-F1 ∈ [0, 1] | ĐẠT | 42 cấu hình |
| Softmax–Logistic: predict_proba mỗi mẫu tổng = 1 (§5.3) | ĐẠT | 21 mô hình |
| Mô hình cuối hội tụ (sau tối đa 1 lần nhân đôi max_iter, §5.3) | ĐẠT | tất cả hội tụ |
| Calibration Softmax: Brier/log-loss hữu hạn trên validation (§5.3, §6) | ĐẠT | 21 mô hình; Brier validation 0.153–0.299 |
| Không dùng cross-validation/fold cho classifier (§6 dòng 186/190/223) | ĐẠT | 167 ô lưới trên validation trực tiếp, 0 fold |
| Thời gian fit cấu hình chọn không bất thường so với lưới cùng split (I4) | ĐẠT | mọi cấu hình chọn nằm trong phân phối thời gian ô lưới |

## Phát hiện

- random: không chạy totalvi (`representations_by_protocol`; B1: encoder totalVI train trên cả 7 donor train nên đã thấy tế bào random validation, §5.1).
- donor_7_1_1 / raw (626s, 9 ô lưới, không CV): Dummy (most_frequent) {}; Softmax–Logistic {"C": 10.0, "class_weight": "balanced"}.
- donor_7_1_1 / pca (371s, 7 ô lưới, không CV): Dummy (most_frequent) {}; Softmax–Logistic {"C": 1.0, "class_weight": null}.
- donor_7_1_1 / totalvi (110s, 7 ô lưới, không CV): Dummy (most_frequent) {}; Softmax–Logistic {"C": 1.0, "class_weight": null}.
- RATIO_4_1_s30 / raw (929s, 9 ô lưới, không CV): Dummy (most_frequent) {}; Softmax–Logistic {"C": 0.01, "class_weight": "balanced"} (biên lưới C = 0.01: giới hạn tìm kiếm, §5.3).
- RATIO_4_1_s30 / pca (382s, 7 ô lưới, không CV): Dummy (most_frequent) {}; Softmax–Logistic {"C": 1.0, "class_weight": "balanced"}.
- RATIO_4_1_s42 / raw (958s, 9 ô lưới, không CV): Dummy (most_frequent) {}; Softmax–Logistic {"C": 0.01, "class_weight": "balanced"} (biên lưới C = 0.01: giới hạn tìm kiếm, §5.3).
- RATIO_4_1_s42 / pca (390s, 7 ô lưới, không CV): Dummy (most_frequent) {}; Softmax–Logistic {"C": 1.0, "class_weight": "balanced"}.
- RATIO_4_1_s52 / raw (923s, 9 ô lưới, không CV): Dummy (most_frequent) {}; Softmax–Logistic {"C": 0.01, "class_weight": "balanced"} (biên lưới C = 0.01: giới hạn tìm kiếm, §5.3).
- RATIO_4_1_s52 / pca (408s, 7 ô lưới, không CV): Dummy (most_frequent) {}; Softmax–Logistic {"C": 1.0, "class_weight": "balanced"}.
- RATIO_7_3_s30 / raw (767s, 9 ô lưới, không CV): Dummy (most_frequent) {}; Softmax–Logistic {"C": 0.01, "class_weight": "balanced"} (biên lưới C = 0.01: giới hạn tìm kiếm, §5.3).
- RATIO_7_3_s30 / pca (356s, 7 ô lưới, không CV): Dummy (most_frequent) {}; Softmax–Logistic {"C": 1.0, "class_weight": "balanced"}.
- RATIO_7_3_s42 / raw (799s, 9 ô lưới, không CV): Dummy (most_frequent) {}; Softmax–Logistic {"C": 0.01, "class_weight": "balanced"} (biên lưới C = 0.01: giới hạn tìm kiếm, §5.3).
- RATIO_7_3_s42 / pca (345s, 7 ô lưới, không CV): Dummy (most_frequent) {}; Softmax–Logistic {"C": 1.0, "class_weight": "balanced"}.
- RATIO_7_3_s52 / raw (792s, 9 ô lưới, không CV): Dummy (most_frequent) {}; Softmax–Logistic {"C": 0.01, "class_weight": "balanced"} (biên lưới C = 0.01: giới hạn tìm kiếm, §5.3).
- RATIO_7_3_s52 / pca (338s, 7 ô lưới, không CV): Dummy (most_frequent) {}; Softmax–Logistic {"C": 1.0, "class_weight": "balanced"}.
- RATIO_6_4_s30 / raw (623s, 9 ô lưới, không CV): Dummy (most_frequent) {}; Softmax–Logistic {"C": 0.01, "class_weight": "balanced"} (biên lưới C = 0.01: giới hạn tìm kiếm, §5.3).
- RATIO_6_4_s30 / pca (291s, 7 ô lưới, không CV): Dummy (most_frequent) {}; Softmax–Logistic {"C": 1.0, "class_weight": "balanced"}.
- RATIO_6_4_s42 / raw (642s, 9 ô lưới, không CV): Dummy (most_frequent) {}; Softmax–Logistic {"C": 0.01, "class_weight": "balanced"} (biên lưới C = 0.01: giới hạn tìm kiếm, §5.3).
- RATIO_6_4_s42 / pca (291s, 7 ô lưới, không CV): Dummy (most_frequent) {}; Softmax–Logistic {"C": 1.0, "class_weight": "balanced"}.
- RATIO_6_4_s52 / raw (639s, 9 ô lưới, không CV): Dummy (most_frequent) {}; Softmax–Logistic {"C": 0.01, "class_weight": "balanced"} (biên lưới C = 0.01: giới hạn tìm kiếm, §5.3).
- RATIO_6_4_s52 / pca (287s, 7 ô lưới, không CV): Dummy (most_frequent) {}; Softmax–Logistic {"C": 1.0, "class_weight": "balanced"}.
- 21/21 cấu hình vượt baseline Dummy theo Macro-F1 validation (§5.3).
- donor / pca: Macro-F1 validation Softmax–Logistic 0.781, Dummy (most_frequent) 0.001; coverage 100%.
- donor / raw: Macro-F1 validation Softmax–Logistic 0.753, Dummy (most_frequent) 0.001; coverage 100%.
- donor / totalvi: Macro-F1 validation Softmax–Logistic 0.714, Dummy (most_frequent) 0.001; coverage 100%.
- random / pca: Macro-F1 validation Softmax–Logistic 0.820, Dummy (most_frequent) 0.012; coverage 100%.
- random / raw: Macro-F1 validation Softmax–Logistic 0.803, Dummy (most_frequent) 0.012; coverage 100%.
- Random RATIO_4_1 / pca / Dummy (most_frequent) {}: Macro-F1 validation 0.012 ± 0.000 qua 3 seed (30: 0.012, 42: 0.012, 52: 0.012); gap -0.000 ± 0.000.
- Random RATIO_4_1 / pca / Softmax–Logistic {"C": 1.0, "class_weight": "balanced"}: Macro-F1 validation 0.819 ± 0.003 qua 3 seed (30: 0.816, 42: 0.822, 52: 0.819); gap 0.087 ± 0.004.
- Random RATIO_4_1 / raw / Dummy (most_frequent) {}: Macro-F1 validation 0.012 ± 0.000 qua 3 seed (30: 0.012, 42: 0.012, 52: 0.012); gap -0.000 ± 0.000.
- Random RATIO_4_1 / raw / Softmax–Logistic {"C": 0.01, "class_weight": "balanced"}: Macro-F1 validation 0.802 ± 0.002 qua 3 seed (30: 0.800, 42: 0.804, 52: 0.802); gap 0.184 ± 0.002.
- Random RATIO_6_4 / pca / Dummy (most_frequent) {}: Macro-F1 validation 0.012 ± 0.000 qua 3 seed (30: 0.012, 42: 0.012, 52: 0.012); gap 0.000 ± 0.000.
- Random RATIO_6_4 / pca / Softmax–Logistic {"C": 1.0, "class_weight": "balanced"}: Macro-F1 validation 0.819 ± 0.006 qua 3 seed (30: 0.812, 42: 0.823, 52: 0.823); gap 0.092 ± 0.007.
- Random RATIO_6_4 / raw / Dummy (most_frequent) {}: Macro-F1 validation 0.012 ± 0.000 qua 3 seed (30: 0.012, 42: 0.012, 52: 0.012); gap 0.000 ± 0.000.
- Random RATIO_6_4 / raw / Softmax–Logistic {"C": 0.01, "class_weight": "balanced"}: Macro-F1 validation 0.801 ± 0.002 qua 3 seed (30: 0.801, 42: 0.802, 52: 0.799); gap 0.188 ± 0.002.
- Random RATIO_7_3 / pca / Dummy (most_frequent) {}: Macro-F1 validation 0.012 ± 0.000 qua 3 seed (30: 0.012, 42: 0.012, 52: 0.012); gap -0.000 ± 0.000.
- Random RATIO_7_3 / pca / Softmax–Logistic {"C": 1.0, "class_weight": "balanced"}: Macro-F1 validation 0.821 ± 0.006 qua 3 seed (30: 0.815, 42: 0.824, 52: 0.826); gap 0.086 ± 0.007.
- Random RATIO_7_3 / raw / Dummy (most_frequent) {}: Macro-F1 validation 0.012 ± 0.000 qua 3 seed (30: 0.012, 42: 0.012, 52: 0.012); gap -0.000 ± 0.000.
- Random RATIO_7_3 / raw / Softmax–Logistic {"C": 0.01, "class_weight": "balanced"}: Macro-F1 validation 0.805 ± 0.003 qua 3 seed (30: 0.802, 42: 0.808, 52: 0.803); gap 0.183 ± 0.003.
- Mở rộng lưới (§5.3) donor_7_1_1/raw/Softmax–Logistic: C = 10 ở biên [0.1, 1.0, 10.0] → thêm 100; chọn {"C": 10.0, "class_weight": "balanced"}.
- Mở rộng lưới (§5.3) RATIO_4_1_s30/raw/Softmax–Logistic: C = 0.1 ở biên [0.1, 1.0, 10.0] → thêm 0.01; chọn {"C": 0.01, "class_weight": "balanced"} — vẫn ở biên: giới hạn tìm kiếm, không mở rộng tiếp.
- Mở rộng lưới (§5.3) RATIO_4_1_s42/raw/Softmax–Logistic: C = 0.1 ở biên [0.1, 1.0, 10.0] → thêm 0.01; chọn {"C": 0.01, "class_weight": "balanced"} — vẫn ở biên: giới hạn tìm kiếm, không mở rộng tiếp.
- Mở rộng lưới (§5.3) RATIO_4_1_s52/raw/Softmax–Logistic: C = 0.1 ở biên [0.1, 1.0, 10.0] → thêm 0.01; chọn {"C": 0.01, "class_weight": "balanced"} — vẫn ở biên: giới hạn tìm kiếm, không mở rộng tiếp.
- Mở rộng lưới (§5.3) RATIO_7_3_s30/raw/Softmax–Logistic: C = 0.1 ở biên [0.1, 1.0, 10.0] → thêm 0.01; chọn {"C": 0.01, "class_weight": "balanced"} — vẫn ở biên: giới hạn tìm kiếm, không mở rộng tiếp.
- Mở rộng lưới (§5.3) RATIO_7_3_s42/raw/Softmax–Logistic: C = 0.1 ở biên [0.1, 1.0, 10.0] → thêm 0.01; chọn {"C": 0.01, "class_weight": "balanced"} — vẫn ở biên: giới hạn tìm kiếm, không mở rộng tiếp.
- Mở rộng lưới (§5.3) RATIO_7_3_s52/raw/Softmax–Logistic: C = 0.1 ở biên [0.1, 1.0, 10.0] → thêm 0.01; chọn {"C": 0.01, "class_weight": "balanced"} — vẫn ở biên: giới hạn tìm kiếm, không mở rộng tiếp.
- Mở rộng lưới (§5.3) RATIO_6_4_s30/raw/Softmax–Logistic: C = 0.1 ở biên [0.1, 1.0, 10.0] → thêm 0.01; chọn {"C": 0.01, "class_weight": "balanced"} — vẫn ở biên: giới hạn tìm kiếm, không mở rộng tiếp.
- Mở rộng lưới (§5.3) RATIO_6_4_s42/raw/Softmax–Logistic: C = 0.1 ở biên [0.1, 1.0, 10.0] → thêm 0.01; chọn {"C": 0.01, "class_weight": "balanced"} — vẫn ở biên: giới hạn tìm kiếm, không mở rộng tiếp.
- Mở rộng lưới (§5.3) RATIO_6_4_s52/raw/Softmax–Logistic: C = 0.1 ở biên [0.1, 1.0, 10.0] → thêm 0.01; chọn {"C": 0.01, "class_weight": "balanced"} — vẫn ở biên: giới hạn tìm kiếm, không mở rộng tiếp.
- Phản ứng regularization (§6, không CV) RATIO_4_1/raw/Softmax–Logistic: {"C": 0.01, "class_weight": "balanced"} → train 0.986 / val 0.802; {"C": 0.1, "class_weight": "balanced"} → train 0.999 / val 0.791; {"C": 1.0, "class_weight": "balanced"} → train 1.000 / val 0.789; {"C": 10.0, "class_weight": "balanced"} → train 1.000 / val 0.785.
- Phản ứng regularization (§6, không CV) RATIO_4_1/pca/Softmax–Logistic: {"C": 0.1, "class_weight": "balanced"} → train 0.842 / val 0.809; {"C": 1.0, "class_weight": "balanced"} → train 0.906 / val 0.819; {"C": 10.0, "class_weight": "balanced"} → train 0.966 / val 0.805.
- Phản ứng regularization (§6, không CV) RATIO_7_3/raw/Softmax–Logistic: {"C": 0.01, "class_weight": "balanced"} → train 0.987 / val 0.805; {"C": 0.1, "class_weight": "balanced"} → train 1.000 / val 0.793; {"C": 1.0, "class_weight": "balanced"} → train 1.000 / val 0.792; {"C": 10.0, "class_weight": "balanced"} → train 1.000 / val 0.789.
- Phản ứng regularization (§6, không CV) RATIO_7_3/pca/Softmax–Logistic: {"C": 0.1, "class_weight": "balanced"} → train 0.842 / val 0.810; {"C": 1.0, "class_weight": "balanced"} → train 0.908 / val 0.821; {"C": 10.0, "class_weight": "balanced"} → train 0.970 / val 0.810.
- Phản ứng regularization (§6, không CV) RATIO_6_4/raw/Softmax–Logistic: {"C": 0.01, "class_weight": "balanced"} → train 0.989 / val 0.801; {"C": 0.1, "class_weight": "balanced"} → train 1.000 / val 0.792; {"C": 1.0, "class_weight": "balanced"} → train 1.000 / val 0.791; {"C": 10.0, "class_weight": "balanced"} → train 1.000 / val 0.788.
- Phản ứng regularization (§6, không CV) RATIO_6_4/pca/Softmax–Logistic: {"C": 0.1, "class_weight": "balanced"} → train 0.842 / val 0.807; {"C": 1.0, "class_weight": "balanced"} → train 0.911 / val 0.819; {"C": 10.0, "class_weight": "balanced"} → train 0.974 / val 0.809.

## Diễn giải kết quả

- 21/21 cấu hình có G_F1,obs ≥ 0.05 (ngưỡng cảnh báo §6); 18 dòng thuộc tổ hợp random bị GẮN CỜ overfitting theo §6 (gap ≥ 0.05 ở ≥ 2/3 seed): RATIO_4_1/raw/Softmax–Logistic, RATIO_4_1/pca/Softmax–Logistic, RATIO_7_3/raw/Softmax–Logistic, RATIO_7_3/pca/Softmax–Logistic, RATIO_6_4/raw/Softmax–Logistic, RATIO_6_4/pca/Softmax–Logistic. Mức 0,05 là ngưỡng vận hành, không phải kiểm định; random split còn chịu ảnh hưởng chung donor (§6).
- totalVI chỉ chạy giao thức donor: encoder học (không nhãn) trên cả 7 donor train; outer donor validation 13272 không bị encoder thấy (frozen inference). Nhánh random không dùng totalVI.
- Chọn siêu tham số trực tiếp trên validation của từng nhánh (không CV theo §6) nên điểm validation có thể lạc quan hơn so với quy trình có nested tuning; random split dùng lại donor cho train và validation nên cũng lạc quan hơn donor-held-out. Hai nhánh báo cáo riêng, mean ± SD qua 3 seed không coi là kiểm định thống kê (§6).

## Hình

### macro_f1_gap_donor

![macro_f1_gap_donor](figures/macro_f1_gap_donor.png)

Trên: Macro-F1 trên donor validation 13272 (đồng thời là tập chọn siêu tham số, không CV). Dưới: G_F1,obs; đường đứt = ngưỡng 0,05 (§6).

### macro_f1_gap_random

![macro_f1_gap_random](figures/macro_f1_gap_random.png)

Trung bình ± SD của Macro-F1 validation và G_F1,obs qua đúng 3 seed 30/42/52 cho mỗi tỷ lệ / biểu diễn / mô hình; từng seed trong `tables/random_seed_results.csv` và `seeds/`.

### random_seed_curves

![random_seed_curves](figures/random_seed_curves.png)

Đường Macro-F1 từng seed cho thấy độ biến thiên theo seed; không coi mean ± SD là kiểm định thống kê (§6).

### confusion_best_donor

![confusion_best_donor](figures/confusion_best_donor.png)

Chuẩn hóa theo nhãn thật (đường chéo = recall); cấu hình có Macro-F1 donor validation cao nhất; hàng rỗng = lớp vắng ở validation.

### reliability_donor_val

![reliability_donor_val](figures/reliability_donor_val.png)

Reliability diagram từng lớp C_train, cấu hình Softmax–Logistic đã chọn trên donor validation 13272; chỉ vẽ bin có mẫu, cỡ điểm ∝ log10(số mẫu/bin), số mẫu/bin trong `tables/reliability.csv`; n+ = số tế bào thật thuộc lớp. Đường chéo = calibration hoàn hảo; lớp vắng (n+ = 0) chỉ cho thấy xác suất gán nhầm. Không CV → không có OOF train reliability.

## Bảng

- [`summary.csv`](tables/summary.csv)
- [`per_class.csv`](tables/per_class.csv)
- [`confusion.csv`](tables/confusion.csv)
- [`grid_results.csv`](tables/grid_results.csv)
- [`predictions_val.csv`](tables/predictions_val.csv)
- [`grid_expansion.csv`](tables/grid_expansion.csv)
- [`reliability.csv`](tables/reliability.csv)
- [`random_seed_results.csv`](tables/random_seed_results.csv)
- [`regularization.csv`](tables/regularization.csv)
