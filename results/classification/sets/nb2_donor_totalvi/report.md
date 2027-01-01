# Phân loại (4 classifier + Dummy; raw / PCA-90 / totalVI; không CV, 3 seed random)

Bước `classification` · 90,261 tế bào × 14,087 đặc trưng · seed 30
· tham số: `{'protocols': ['donor'], 'random_ratios': None, 'random_seeds': None, 'representations': ['totalvi'], 'representations_by_protocol': {'donor': ['totalvi']}, 'standardize_latent': False, 'n_jobs': 1, 'seed': 30, 'save_per_seed': True, 'per_seed_dir': 'seeds', 'save_predictions_protocols': ['donor', 'random'], 'calibration_models': ['logistic_regression'], 'calibration_bins': 10, 'selection': {'tolerance': 0.01, 'random_aggregate_seed_sd': True}, 'overfitting': {'gap': 0.05, 'seed_fraction': 0.66}, 'sklearn_version_note': 'scikit-learn 1.8.0: LogisticRegression bỏ multi_class (lbfgs mặc định multinomial); LinearSVC ở sklearn.svm', 'models': {'dummy': {'enabled': False, 'fixed': {'strategy': 'most_frequent'}}, 'decision_tree': {'enabled': False, 'grid': {'criterion': ['gini', 'entropy'], 'max_depth': [10, 20, None], 'min_samples_leaf': [5, 20], 'class_weight': [None, 'balanced']}, 'fixed': {'splitter': 'best'}}, 'gaussian_nb': {'enabled': False, 'grid': {'var_smoothing': [1e-09, 1e-08, 1e-07]}}, 'logistic_regression': {'enabled': False, 'grid': {'C': [0.1, 1.0, 10.0], 'class_weight': [None, 'balanced']}, 'expand_at_edge': {'C': 10}, 'fixed': {'solver': 'lbfgs', 'max_iter': 1000, 'tol': 0.0001}}, 'linear_svc': {'enabled': True, 'grid': {'C': [0.1, 1.0, 10.0], 'class_weight': [None, 'balanced']}, 'expand_at_edge': {'C': 10}, 'fixed': {'max_iter': 5000, 'tol': 0.0001, 'dual': False}, 'fixed_by_representation': {'raw': {'max_iter': 200, 'tol': 1.0, 'dual': False}}}}}`

## Lý thuyết và phương pháp

> THIẾU `docs/eda/classification.md`.

## Kiểm chứng tự động (7/7 đạt)

| Kiểm tra | Kết quả | Chi tiết |
|---|---|---|
| Nhánh donor-held-out không dùng tế bào donor test 28045 (§6; nhánh random dùng cả 9 donor) | ĐẠT | donor dùng ở nhánh donor: ['10886', '11466', '12710', '13272', '15078', '16710', '18303', '19593'] |
| Train/validation không giao nhau; không fold CV cho classifier (§6 dòng 186/190/223) | ĐẠT | 1 split; không có fold |
| Random: đúng tỷ lệ × seed đã cấu hình trên toàn bộ 9 donor (§6 dòng 190) | ĐẠT | tỷ lệ []; seed []; 0 donor; 0 split |
| Metric hữu hạn, Macro-F1 ∈ [0, 1] | ĐẠT | 1 cấu hình |
| Mô hình cuối hội tụ (sau tối đa 1 lần nhân đôi max_iter, §5.3) | ĐẠT | tất cả hội tụ |
| Không dùng cross-validation/fold cho classifier (§6 dòng 186/190/223) | ĐẠT | 8 ô lưới trên validation trực tiếp, 0 fold |
| Thời gian fit cấu hình chọn không bất thường so với lưới cùng split (I4) | ĐẠT | mọi cấu hình chọn nằm trong phân phối thời gian ô lưới |

## Phát hiện

- donor_7_1_1 / totalvi (99s, 8 ô lưới, không CV): Linear SVM {"C": 0.1, "class_weight": "balanced"}.
- 1/1 cấu hình vượt baseline Dummy theo Macro-F1 validation (§5.3).
- donor / totalvi: Macro-F1 validation Linear SVM 0.696; coverage 100%.
- Mở rộng lưới (§5.3) donor_7_1_1/totalvi/Linear SVM: C = 0.1 ở biên [0.1, 1.0, 10.0] → thêm 0.01; chọn {"C": 0.1, "class_weight": "balanced"}.

## Diễn giải kết quả

- 1/1 cấu hình có G_F1,obs ≥ 0.05 (ngưỡng cảnh báo §6); 0 dòng thuộc tổ hợp random bị GẮN CỜ overfitting theo §6 (gap ≥ 0.05 ở ≥ 2/3 seed): không có. Mức 0,05 là ngưỡng vận hành, không phải kiểm định; random split còn chịu ảnh hưởng chung donor (§6).
- totalVI chỉ chạy giao thức donor: encoder học (không nhãn) trên cả 7 donor train; outer donor validation 13272 không bị encoder thấy (frozen inference). Nhánh random không dùng totalVI.
- Chọn siêu tham số trực tiếp trên validation của từng nhánh (không CV theo §6) nên điểm validation có thể lạc quan hơn so với quy trình có nested tuning; random split dùng lại donor cho train và validation nên cũng lạc quan hơn donor-held-out. Hai nhánh báo cáo riêng, mean ± SD qua 3 seed không coi là kiểm định thống kê (§6).

## Hình

### macro_f1_gap_donor

![macro_f1_gap_donor](figures/macro_f1_gap_donor.png)

Trên: Macro-F1 trên donor validation 13272 (đồng thời là tập chọn siêu tham số, không CV). Dưới: G_F1,obs; đường đứt = ngưỡng 0,05 (§6).

### confusion_best_donor

![confusion_best_donor](figures/confusion_best_donor.png)

Chuẩn hóa theo nhãn thật (đường chéo = recall); cấu hình có Macro-F1 donor validation cao nhất; hàng rỗng = lớp vắng ở validation.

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
