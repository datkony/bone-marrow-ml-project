# Độ nhạy số chiều PCA-80/90/95 theo Macro-F1 donor CV, Softmax–Logistic (§5.2)

Bước `pca_dimension` · 90,261 tế bào × 14,087 đặc trưng · seed 30
· tham số: `{'model': 'logistic_regression', 'fallback_params': {'C': 1.0, 'class_weight': None}, 'seed': 30, 'n_jobs': 7, 'thresholds': {'macro_f1': 0.01, 'minority_recall': 0.02, 'fold_fraction': 0.66}}`

## Lý thuyết và phương pháp

### Mục đích

Độ nhạy downstream của số chiều PCA theo `Proposal_do_an_hoc_may_ban_cuoi_cung.md` §5.2 (dòng 105): so Macro-F1 giữa PCA-80, **PCA-90** (cấu hình chính) và PCA-95 "dùng cùng fold, seed, classifier và quy trình tuning". EVR là tiêu chí giữ phương sai; Macro-F1 validation là đánh giá downstream, không đồng nhất hai mục tiêu.

**Lựa chọn của nhóm:** classifier = Softmax–Logistic với siêu tham số **cố định** = cấu hình bước `classification` đã chọn bằng CV (donor / PCA) cho cả ba mức (không tune lại theo từng mức); 3 fold donor CV trong 7 donor train; trọng số khối = cấu hình đã khóa (`configs/pca.yaml` `modality_weighting`, B).

### Lý thuyết

- $d_t=\min\{k:\mathrm{EVR}_{cum}(k)\ge t\}$, $t\in\{0{,}80; 0{,}90; 0{,}95\}$, tính trên fold-train (§5.2).
- Quy tắc (§5.2): PCA-90 giữ nguyên trừ khi 80% hoặc 95% tăng Macro-F1 ≥ 0,01 ở ≥ 2/3 fold mà recall lớp ít mẫu không giảm quá 0,02; tương đương khi |Δ| ≤ 0,01 và cùng điều kiện recall. Cài đặt dùng chung hàm `verdict` với các bước độ nhạy §5.1, có thêm điều kiện "không fold nào giảm quá 0,01" (chặt hơn §5.2 một chút).

### Cách thực hiện

| Nội dung (mục) | Thiết lập | Hàm |
|---|---|---|
| Fold, tập lớp (§4, §6) | 3 fold donor CV, tập lớp $C^{(f)}_{train}$ | `donor_folds` |
| Tiền xử lý, trọng số (§5.1) | `Preprocessor` + trọng số khối đã khóa, fit trên fold-train | `Preprocessor`, `modality_weights` |
| PCA (§5.2) | Fit trên fold-train, mỗi ngưỡng một lần | `PCA(n_components=t, svd_solver="covariance_eigh")` |
| Mô hình, metric (§5.3, §6) | Softmax–Logistic cố định, seed 30; Macro-F1 trên $C^{(f)}_{train}$, recall lớp ít mẫu | `fit_model`, `scores` |

Cấu hình: `configs/pca.yaml` (`evr_thresholds`, `evr_target`, `modality_weighting`), `configs/sensitivity.yaml` (`thresholds`, `n_jobs`).

### Cách kiểm chứng

- Chỉ dùng tế bào của 7 donor train; metric ∈ [0, 1]; mô hình hội tụ.
- PCA-90 tái lập đúng Macro-F1 CV PCA + Softmax–Logistic của bước `classification` (|Δ| ≤ 1e-6).

### Đầu ra

`tables/folds.csv` (fold × mức: d, EVR, metric, Δ so với PCA-90), `summary.csv` (mean ± SD, số fold cải thiện, kết luận); hình `pca_dimension`.

### Hạn chế

- Siêu tham số cố định theo lựa chọn trên PCA-90; chỉ Softmax–Logistic (không chạy GaussianNB); 3 fold → mô tả, không phải kiểm định thống kê.

## Kiểm chứng tự động (4/4 đạt)

| Kiểm tra | Kết quả | Chi tiết |
|---|---|---|
| Chỉ dùng tế bào 7 donor train (không validation 13272, không test 28045; §6) | ĐẠT | donor dùng: ['10886', '11466', '12710', '15078', '16710', '18303', '19593'] |
| Metric hữu hạn, Macro-F1 ∈ [0, 1] | ĐẠT | 9 lần fit |
| Softmax–Logistic hội tụ (tối đa 1 lần nhân đôi max_iter, §5.3) | ĐẠT | tất cả hội tụ |
| PCA-90 tái lập Macro-F1 CV của bước classification (pca, cùng fold/siêu tham số) | ĐẠT | max |Δ| = 0.0e+00 |

## Phát hiện

- Softmax–Logistic cố định {"C": 0.1, "class_weight": "balanced"} — cấu hình bước classification chọn bằng CV (donor / pca); trọng số khối B; 3 fold donor CV, seed 30.
- PCA-80: d = 782–835, Macro-F1 0.629 ± 0.054, Δ so với PCA-90 -0.003 (min -0.004), recall lớp ít mẫu Δ -0.003, cải thiện ≥ 0,01 ở 0/3 fold, fit 10s → tương đương.
- PCA-90: d = 1291–1343, Macro-F1 0.632 ± 0.054, Δ so với PCA-90 +0.000 (min +0.000), recall lớp ít mẫu Δ +0.000, cải thiện ≥ 0,01 ở 0/3 fold, fit 15s → baseline.
- PCA-95: d = 1614–1656, Macro-F1 0.633 ± 0.053, Δ so với PCA-90 +0.001 (min +0.000), recall lớp ít mẫu Δ +0.000, cải thiện ≥ 0,01 ở 0/3 fold, fit 19s → tương đương.

## Diễn giải kết quả

- Giữ PCA-90 (§5.2: chỉ đổi nếu 80%/95% tăng ≥ 0,01 Macro-F1 ở ≥ 2/3 fold mà recall lớp ít mẫu không giảm quá 0,02); các mức khác là phân tích độ nhạy.

## Hình

### pca_dimension

![pca_dimension](figures/pca_dimension.png)

Macro-F1 và recall lớp ít mẫu theo số PC đạt 80/90/95% EVR trên từng fold donor CV; đứt = trung bình fold. Đường phẳng (|Δ| ≤ 0,01) = kết luận không nhạy với mức nén.

## Bảng

- [`folds.csv`](tables/folds.csv)
- [`summary.csv`](tables/summary.csv)
