# Cân bằng hai modality A vs B trên PCA-90 + Softmax–Logistic (§5.1)

Bước `modality_weighting` · 90,261 tế bào × 14,087 đặc trưng · seed 30
· tham số: `{'model': 'logistic_regression', 'fallback_params': {'C': 1.0, 'class_weight': None}, 'seed': 30, 'n_jobs': 7, 'thresholds': {'macro_f1': 0.01, 'minority_recall': 0.02, 'fold_fraction': 0.66}}`

## Lý thuyết và phương pháp

### Mục đích

Kiểm tra cân bằng hai modality theo `Proposal_do_an_hoc_may_ban_cuoi_cung.md` §5.1 ("Kiểm tra cân bằng hai modality"): sau z-score, khối RNA (2.000 HVG) chiếm phần lớn tổng phương sai chỉ vì có nhiều đặc trưng hơn khối ADT (134). So sánh A (baseline) với B (độ nhạy) trên PCA-90 + Softmax–Logistic, đúng phạm vi §5.3 ("cấu hình B chỉ được kiểm tra thêm với PCA và K-Means, cùng một Softmax–Logistic baseline"). K-Means bị bỏ khỏi đồ án (quyết định của nhóm), nên không chạy A/B cho K-Means.

**Lựa chọn của nhóm:** Softmax–Logistic dùng siêu tham số **cố định** = cấu hình bước `classification` đã chọn bằng CV (donor / PCA) cho cả A và B (cùng quy trình, chỉ đổi trọng số khối); chỉ dùng 3 fold donor CV trong train.

**Kết quả đã dùng:** lần chạy trước (siêu tham số chọn dưới A) cho B − A = +0,037 Macro-F1, ≥ 0,01 ở 3/3 fold, recall lớp ít mẫu +0,105 → đạt điều kiện chuyển A → B của §5.1; nhóm khóa **B cho nhánh PCA** (`configs/pca.yaml` `modality_weighting: B`; bước `pca` và PCA fit lại theo fold trong `classification`). Raw P = 2.134 giữ A (§5.3 chỉ kiểm tra B với PCA). Bước này giữ lại làm bằng chứng A vs B; từ nay siêu tham số cố định được chọn dưới B (lợi thế nghiêng về B, ngược với lần đầu).

### Lý thuyết

- A: $X^{(A)}=[X_R, X_{ADT}]$ (hai khối đã z-score bằng thống kê fold-train).
- B: $X^{(B)}=[w_R X_R,\, w_{ADT} X_{ADT}]$, $w_m=1/\sqrt{\operatorname{Tr}(\hat\Sigma_{m,train})}$, $\hat\Sigma$ là covariance mẫu (mẫu số $n-1$) của khối $m$ trên fold-train. Khi đó tổng phương sai mỗi khối ≈ 1 (§5.1). Đây là cân bằng năng lượng phương sai, không phải khẳng định hai modality có giá trị sinh học ngang nhau.
- Tỷ trọng phương sai RNA = $\operatorname{Tr}_R/(\operatorname{Tr}_R+\operatorname{Tr}_{ADT})$, trước và sau nhân trọng số.
- Đóng góp modality vào PCA: phương sai giữ lại $\sum_k\lambda_k$ phân theo đặc trưng là $\sum_k\lambda_k v_{jk}^2$; đóng góp của khối $m$ = $\sum_{j\in m}\sum_k\lambda_k v_{jk}^2/\sum_k\lambda_k$.
- Quy tắc (§5.1): chỉ chuyển A → B nếu B tăng Macro-F1 ≥ 0,01 ở ≥ 2/3 fold, không fold nào giảm quá 0,01 và recall lớp ít mẫu không giảm quá 0,02 ở ≥ 2/3 fold; ngược lại giữ A. Báo cáo cả hai nếu chỉ số mâu thuẫn.

### Cách thực hiện

| Nội dung (mục) | Thiết lập | Hàm |
|---|---|---|
| Fold, tập lớp (§4, §6) | 3 fold donor CV trong 7 donor train, tập lớp $C^{(f)}_{train}$ | `donor_folds` |
| Tiền xử lý (§5.1) | `Preprocessor` cấu hình chính (`configs/preprocessing.yaml`), fit trên fold-train | `Preprocessor` |
| Trọng số (§5.1) | $\operatorname{Tr}(\hat\Sigma_m)$ = tổng `np.var(ddof=1)` của các đặc trưng trong khối, trên fold-train; áp dụng nguyên cho fold-val (hàm dùng chung với bước `pca` và `classification`) | `pca.modality_weights` |
| PCA-90 (§5.2) | Fit lại trên fold-train đã nhân trọng số, số PC nhỏ nhất đạt 90% EVR | `PCA(n_components=0.9, svd_solver="covariance_eigh")` |
| Mô hình, metric (§5.3, §6) | Softmax–Logistic cố định, seed 30; Macro-F1 trên $C^{(f)}_{train}$, coverage, recall lớp ít mẫu | `fit_model`, `scores` |

Cấu hình: `configs/sensitivity.yaml` (`thresholds`, `n_jobs`, `model`).

### Cách kiểm chứng

- Chỉ dùng tế bào của 7 donor train; metric ∈ [0, 1]; mô hình hội tụ.
- Biến thể trùng cấu hình đã khóa (B) tái lập đúng Macro-F1 CV PCA-90 + Softmax–Logistic của bước `classification` (|Δ| ≤ 1e-6).
- B: tổng phương sai mẫu mỗi khối trên fold-train sau nhân trọng số ≈ 1.

### Đầu ra

`tables/folds.csv` (fold × A/B: $w_R$, $w_{ADT}$, tỷ trọng phương sai RNA trước/sau, d PCA-90, EVR, đóng góp RNA/ADT vào PCA, metric, Δ so với A), `summary.csv` (mean ± SD, số fold cải thiện, kết luận); hình `modality_weighting`.

### Hạn chế

- Không cân bằng counts đầu vào totalVI (§5.1); không chạy cho raw, Gaussian NB hay K-Means.
- Siêu tham số cố định theo lựa chọn của bước classification (hiện chọn dưới B); A không được tune riêng.

## Kiểm chứng tự động (5/5 đạt)

| Kiểm tra | Kết quả | Chi tiết |
|---|---|---|
| Chỉ dùng tế bào 7 donor train (không validation 13272, không test 28045; §6) | ĐẠT | donor dùng: ['10886', '11466', '12710', '15078', '16710', '18303', '19593'] |
| Metric hữu hạn, Macro-F1 ∈ [0, 1] | ĐẠT | 6 lần fit |
| Softmax–Logistic hội tụ (tối đa 1 lần nhân đôi max_iter, §5.3) | ĐẠT | tất cả hội tụ |
| B tái lập Macro-F1 CV của bước classification (pca, cùng fold/siêu tham số) | ĐẠT | max |Δ| = 0.0e+00 |
| B: tổng phương sai mẫu mỗi khối sau nhân trọng số ≈ 1 (§5.1) | ĐẠT | Tr = 1.0000, 1.0000, 1.0000, 1.0000, 1.0000, 1.0000 |

## Phát hiện

- Softmax–Logistic cố định {"C": 0.1, "class_weight": "balanced"} — cấu hình bước classification chọn bằng CV (donor / pca) (bước classification đang dùng B cho PCA nên siêu tham số chọn dưới B); 3 fold donor CV, seed 30.
- fold_0 / A: w_RNA 1.0000, w_ADT 1.0000; tỷ trọng phương sai RNA 93.7% → 93.7%; PCA-90 d = 1543, đóng góp RNA/ADT vào phương sai PCA 94.4%/5.6%; Macro-F1 0.568, coverage 95%.
- fold_0 / B: w_RNA 0.0224, w_ADT 0.0864; tỷ trọng phương sai RNA 93.7% → 50.0%; PCA-90 d = 1291, đóng góp RNA/ADT vào phương sai PCA 44.5%/55.5%; Macro-F1 0.583, coverage 95%.
- fold_1 / A: w_RNA 1.0000, w_ADT 1.0000; tỷ trọng phương sai RNA 93.7% → 93.7%; PCA-90 d = 1571, đóng góp RNA/ADT vào phương sai PCA 94.5%/5.5%; Macro-F1 0.577, coverage 93%.
- fold_1 / B: w_RNA 0.0224, w_ADT 0.0864; tỷ trọng phương sai RNA 93.7% → 50.0%; PCA-90 d = 1327, đóng góp RNA/ADT vào phương sai PCA 44.5%/55.5%; Macro-F1 0.623, coverage 93%.
- fold_2 / A: w_RNA 1.0000, w_ADT 1.0000; tỷ trọng phương sai RNA 93.7% → 93.7%; PCA-90 d = 1588, đóng góp RNA/ADT vào phương sai PCA 94.6%/5.4%; Macro-F1 0.641, coverage 100%.
- fold_2 / B: w_RNA 0.0224, w_ADT 0.0864; tỷ trọng phương sai RNA 93.7% → 50.0%; PCA-90 d = 1343, đóng góp RNA/ADT vào phương sai PCA 44.5%/55.5%; Macro-F1 0.690, coverage 100%.

## Diễn giải kết quả

- B so với A: ΔMacro-F1 trung bình +0.037, cải thiện ≥ 0,01 ở 3/3 fold, recall lớp ít mẫu Δ +0.105 → cải thiện nhất quán. B đạt điều kiện chuyển A → B của §5.1; nhánh PCA đã khóa B (configs/pca.yaml), raw giữ A (§5.3).

## Hình

### modality_weighting

![modality_weighting](figures/modality_weighting.png)

Trái: Macro-F1 từng fold donor CV với A (ghép khối) và B (cân bằng tổng phương sai). Phải: tỷ trọng RNA trong tổng phương sai đầu vào và trong phương sai PCA-90 giữ lại (trung bình fold); B đưa tỷ trọng đầu vào về 50%.

## Bảng

- [`folds.csv`](tables/folds.csv)
- [`summary.csv`](tables/summary.csv)
