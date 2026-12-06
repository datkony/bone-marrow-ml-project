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
