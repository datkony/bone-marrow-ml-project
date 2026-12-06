# Độ nhạy tiền xử lý: số HVG, pseudocount CLR, target_sum (§5.1)

Bước `preprocessing_sensitivity` · 90,261 tế bào × 14,087 đặc trưng · seed 30
· tham số: `{'model': 'logistic_regression', 'fallback_params': {'C': 1.0, 'class_weight': None}, 'seed': 30, 'n_jobs': 7, 'thresholds': {'macro_f1': 0.01, 'minority_recall': 0.02, 'fold_fraction': 0.66}, 'preprocessing': {'pseudocount': 1.0, 'levels': {'n_hvg': [1000, 3000], 'pseudocount': [0.5, 2.0], 'target_sum': [5000, 20000]}}}`

## Lý thuyết và phương pháp

### Mục đích

Kiểm tra độ nhạy của ba lựa chọn tiền xử lý trong `Proposal_do_an_hoc_may_ban_cuoi_cung.md` §5.1 trước khi khóa cấu hình: số HVG 1.000 / **2.000** / 3.000 (mục "Chọn đặc trưng"), pseudocount CLR của ADT 0,5 / **1** / 2 và `target_sum` của RNA 5.000 / **10.000** / 20.000 (mục "Nhánh PCA và các mô hình classical"); in đậm = cấu hình chính đã đăng ký.

**Lựa chọn của nhóm (kế hoạch không nói rõ):** đổi **một yếu tố mỗi lần** quanh baseline (7 cấu hình, không chạy lưới 27 tổ hợp); downstream chỉ dùng Softmax–Logistic trên ma trận P đặc trưng (raw) với siêu tham số **cố định** = cấu hình bước `classification` đã chọn bằng CV (donor / raw; không tune lại theo từng biến thể); chỉ dùng 3 fold donor CV trong train (không dùng random split, không dùng donor validation 13272).

### Lý thuyết

- RNA: $\tilde x_{ig}=\log\!\big(1+ T\,x_{ig}/\sum_{g'}x_{ig'}\big)$ với $T$ = `target_sum`, tổng tính trên mọi gene; HVG chọn bằng scanpy `flavor="seurat_v3"` trên counts (§5.1), nên danh sách HVG **không phụ thuộc** $T$ hay pseudocount — Jaccard với baseline phải bằng 1.
- ADT: $CLR_{ij}=\log(x_{ij}+c)-\frac{1}{134}\sum_k\log(x_{ik}+c)$ với pseudocount $c$ (§5.1). Cài đặt: $\log(x+c)=\log c+\log(1+x/c)$, hằng $\log c$ triệt tiêu khi trừ trung bình, nên $c=1$ cho đúng từng bit kết quả của `Preprocessor` gốc.
- Ổn định danh sách gene: (i) Jaccard $|H\cap H_0|/|H\cup H_0|$ với $H_0$ = 2.000 HVG baseline cùng fold — §5.1 yêu cầu, nhưng seurat_v3 xếp hạng gene theo cùng một phương sai chuẩn hóa nên danh sách 1.000 ⊂ 2.000 ⊂ 3.000, giá trị luôn = 1.000/2.000 = 0,5 và 2.000/3.000 ≈ 0,667: **tầm thường, không đo ổn định**; (ii) thước đo có nghĩa cho mệnh đề "danh sách gene kém ổn định" của §5.1: Jaccard giữa từng cặp fold donor CV ở **cùng** n_hvg (`hvg_stability`). Ổn định biến thiên protein: hệ số Spearman giữa phương sai CLR từng protein của biến thể và baseline.
- So với nhiễu: |ΔMacro-F1| đặt cạnh SD Macro-F1 của baseline qua 3 fold (dao động giữa donor); Δ recall từng lớp = recall biến thể − baseline cùng fold (chỉ lớp có mặt ở fold-val), trung bình qua fold; báo số lớp |Δ| > 0,05.
- Quy tắc quyết định (§5.1, ngưỡng vận hành đặt trước, không phải kiểm định thống kê): biến thể **cải thiện nhất quán** khi ΔMacro-F1 ≥ 0,01 ở ≥ 2/3 fold, không fold nào giảm quá 0,01 và recall lớp ít mẫu không giảm quá 0,02 ở ≥ 2/3 fold; **tương đương** khi |ΔMacro-F1| ≤ 0,01 ở ≥ 2/3 fold với cùng điều kiện recall. Không biến thể nào cải thiện nhất quán → giữ baseline. Lớp ít mẫu = lớp có số tế bào fold-train < median (như bước `classification`, §5.3).

### Cách thực hiện

| Nội dung (mục) | Thiết lập | Hàm |
|---|---|---|
| Fold, tập lớp (§4, §6) | 3 fold donor CV của `results/splits` trong 7 donor train; tập lớp $C^{(f)}_{train}$ ($m_f=2$), đúng như bước `classification` | `donor_folds` |
| Tiền xử lý (§5.1) | HVG, normalize/log1p, CLR, `StandardScaler` fit lại trên **fold-train** cho từng biến thể; fold-val chỉ transform | `SensitivityPreprocessor` (kế thừa `Preprocessor`) |
| Mô hình (§5.1, §5.3) | Softmax–Logistic, tham số cố định từ `results/classification/tables/summary.csv` (+ `fixed` trong `configs/classification.yaml`), seed 30; thiếu bảng thì dùng `fallback_params` và ghi rõ | `fit_model` |
| Metric (§6) | Macro-F1 trên $C^{(f)}_{train}$ (`zero_division=0`), coverage, recall lớp ít mẫu, recall từng lớp | `scores`, `per_class` |
| Phân phối (§5.1) | mean, SD, tỷ lệ 0, phân vị 1/25/50/75/99 của khối RNA sau log1p và khối ADT sau CLR (fold-train, trước z-score) | `np.percentile` |
| PCA (§5.1 "so sánh … PCA") | Số PC đạt 90% EVR trên fold-train của từng biến thể | `PCA(n_components=0.9)` |
| Recall từng lớp (§5.1 "recall lớp") | Δ recall biến thể − baseline cùng fold, trung bình fold; heatmap lớp × biến thể (bảng màu phân kỳ tâm 0) | `per_class_delta` |
| Chi phí (§5.1) | Thời gian tiền xử lý, thời gian fit/predict, peak RAM Python khi fit, dung lượng ma trận | `time.perf_counter`, `tracemalloc` |

Cấu hình: `configs/sensitivity.yaml` (`preprocessing.levels`, `thresholds`, `n_jobs`).

### Cách kiểm chứng

- Chỉ dùng tế bào của 7 donor train; metric ∈ [0, 1]; mô hình hội tụ.
- Baseline tái lập đúng Macro-F1 CV của bước `classification` (cùng fold, cùng tiền xử lý, cùng siêu tham số; |Δ| ≤ 1e-6).
- P = n_hvg + 134 ở mọi biến thể; Jaccard HVG = 1 ở các biến thể pseudocount/target_sum.

### Đầu ra

`tables/folds.csv` (một dòng/fold × biến thể: metric, Δ so với baseline, Jaccard, Spearman, d PCA-90 (trọng số khối đã khóa của `configs/pca.yaml`), thời gian, RAM), `summary.csv` (mean ± SD qua fold, số fold cải thiện, kết luận theo quy tắc §5.1), `per_class_recall.csv`, `per_class_delta.csv`, `distribution.csv`, `hvg_stability.csv`; hình `sensitivity`, `per_class_delta`. Mục "Diễn giải" kết thúc bằng **Kết luận** từng yếu tố (kết luận §5.1, bằng chứng Δ so với nhiễu, fold xấu nhất, recall lớp ít mẫu, lớp lệch nhiều nhất, quyết định giữ).

### Quyết định của nhóm: giữ 2.000 HVG

§5.1 có hai câu: "nếu không có cấu hình nào đạt điều kiện cải thiện, giữ 2.000 HVG đã đăng ký trước" và "nếu nhiều cấu hình tương đương, chọn cấu hình ít feature hơn, trừ khi danh sách gene kém ổn định hoặc recall lớp ít mẫu giảm". 1.000 HVG cho kết quả **tương đương** (|ΔMacro-F1| ≈ 0,006, nhỏ hơn nhiều dao động giữa fold), không cải thiện nhất quán. Nhóm giữ 2.000 HVG (lệch có chủ đích với mệnh đề "ít feature hơn", ghi rõ): 2.000 là cấu hình đăng ký trước, khác biệt nằm trong nhiễu giữa donor, và đổi sang 1.000 kéo theo train lại totalVI (~5 CPU-giờ) cùng mọi bước downstream.

### Hạn chế

- Một yếu tố mỗi lần không phát hiện tương tác giữa các yếu tố; siêu tham số Softmax–Logistic không tune lại cho từng biến thể.
- Chỉ 3 fold donor nên quy tắc "2/3 fold" là 2/3; kết luận mang tính mô tả, không phải kiểm định thống kê.
- Kết quả không tự đổi `configs/preprocessing.yaml`; nếu có biến thể cải thiện nhất quán, nhóm phải quyết định và khóa trước khi mở test (§5.1).

## Kiểm chứng tự động (6/6 đạt)

| Kiểm tra | Kết quả | Chi tiết |
|---|---|---|
| Chỉ dùng tế bào 7 donor train (không validation 13272, không test 28045; §6) | ĐẠT | donor dùng: ['10886', '11466', '12710', '15078', '16710', '18303', '19593'] |
| Metric hữu hạn, Macro-F1 ∈ [0, 1] | ĐẠT | 21 lần fit |
| Softmax–Logistic hội tụ (tối đa 1 lần nhân đôi max_iter, §5.3) | ĐẠT | tất cả hội tụ |
| baseline tái lập Macro-F1 CV của bước classification (raw, cùng fold/siêu tham số) | ĐẠT | max |Δ| = 0.0e+00 |
| P = n_hvg + 134 ADT ở mọi biến thể (§5.1) | ĐẠT | baseline: 2134, n_hvg=1000: 1134, n_hvg=3000: 3134, pseudocount=0.5: 2134, pseudocount=2: 2134, target_sum=5000: 2134, target_sum=20000: 2134 |
| HVG seurat_v3 chọn trên counts nên không đổi theo pseudocount/target_sum (Jaccard = 1) | ĐẠT | min Jaccard = 1.000 |

## Phát hiện

- Softmax–Logistic cố định {"C": 0.01, "class_weight": "balanced"} — cấu hình bước classification chọn bằng CV (donor / raw); 3 fold donor CV, seed 30.
- baseline: Macro-F1 0.625 ± 0.040, Δ +0.000 (min +0.000), recall lớp ít mẫu Δ +0.000, cải thiện ≥ 0,01 ở 0/3 fold, fit 109s → baseline.
- n_hvg=1000: Macro-F1 0.633 ± 0.038, Δ +0.008 (min +0.005), recall lớp ít mẫu Δ +0.021, cải thiện ≥ 0,01 ở 1/3 fold, fit 72s → tương đương.
- n_hvg=3000: Macro-F1 0.622 ± 0.036, Δ -0.003 (min -0.009), recall lớp ít mẫu Δ -0.013, cải thiện ≥ 0,01 ở 0/3 fold, fit 114s → tương đương.
- pseudocount=0.5: Macro-F1 0.625 ± 0.042, Δ +0.000 (min -0.003), recall lớp ít mẫu Δ +0.005, cải thiện ≥ 0,01 ở 0/3 fold, fit 93s → tương đương.
- pseudocount=2: Macro-F1 0.623 ± 0.038, Δ -0.002 (min -0.005), recall lớp ít mẫu Δ -0.005, cải thiện ≥ 0,01 ở 0/3 fold, fit 108s → tương đương.
- target_sum=5000: Macro-F1 0.623 ± 0.035, Δ -0.002 (min -0.008), recall lớp ít mẫu Δ -0.003, cải thiện ≥ 0,01 ở 0/3 fold, fit 109s → tương đương.
- target_sum=20000: Macro-F1 0.627 ± 0.043, Δ +0.001 (min -0.000), recall lớp ít mẫu Δ +0.005, cải thiện ≥ 0,01 ở 0/3 fold, fit 114s → tương đương.
- Dao động giữa fold (SD Macro-F1 baseline qua 3 fold) = 0.040; |ΔMacro-F1| trung bình từng biến thể: n_hvg=1000 0.008 (≈ 0.19 SD), n_hvg=3000 0.003 (≈ 0.08 SD), pseudocount=0.5 0.000 (≈ 0.01 SD), pseudocount=2 0.002 (≈ 0.06 SD), target_sum=5000 0.002 (≈ 0.05 SD), target_sum=20000 0.001 (≈ 0.03 SD); lớn nhất 0.008 ≈ 1/5 SD.
- Recall từng lớp n_hvg=1000 − baseline (TB fold, lớp có mặt ở fold-val): min -0.059, max +0.061; 4 lớp |Δ| > 0.05 (B1 B IGKC- +0.057, CD8+ T CD49f+ +0.061, Plasma cell IGKC- -0.059, T reg +0.051).
- Recall từng lớp n_hvg=3000 − baseline (TB fold, lớp có mặt ở fold-val): min -0.059, max +0.031; 1 lớp |Δ| > 0.05 (Plasma cell IGKC- -0.059).
- Recall từng lớp pseudocount=0.5 − baseline (TB fold, lớp có mặt ở fold-val): min -0.026, max +0.067; 1 lớp |Δ| > 0.05 (Plasma cell IGKC- +0.067).
- Recall từng lớp pseudocount=2 − baseline (TB fold, lớp có mặt ở fold-val): min -0.072, max +0.008; 1 lớp |Δ| > 0.05 (Plasma cell IGKC- -0.072).
- Recall từng lớp target_sum=5000 − baseline (TB fold, lớp có mặt ở fold-val): min -0.064, max +0.020; 1 lớp |Δ| > 0.05 (Plasma cell IGKC- -0.064).
- Recall từng lớp target_sum=20000 − baseline (TB fold, lớp có mặt ở fold-val): min -0.015, max +0.126; 1 lớp |Δ| > 0.05 (Plasma cell IGKC- +0.126).
- Phân phối ADT CLR theo pseudocount (§5.1; TB fold, trước z-score): baseline q01/q50/q99 = -2.36/-0.10/3.26; pseudocount=0.5 q01/q50/q99 = -2.87/-0.02/3.42; pseudocount=2 q01/q50/q99 = -1.93/-0.15/3.07 — biến đổi dịch/co giãn thang đo; z-score theo đặc trưng sau đó đưa mọi biến thể về cùng thang.
- Phân phối RNA log1p theo target_sum (§5.1; TB fold, trước z-score): baseline q01/q50/q99 = 0.00/0.00/2.57; target_sum=5000 q01/q50/q99 = 0.00/0.00/1.95; target_sum=20000 q01/q50/q99 = 0.00/0.00/3.22 — biến đổi dịch/co giãn thang đo; z-score theo đặc trưng sau đó đưa mọi biến thể về cùng thang.
- Ổn định thứ hạng phương sai protein (Spearman phương sai CLR từng protein so với baseline, min qua fold): n_hvg=1000 1.000, n_hvg=3000 1.000, pseudocount=0.5 0.986, pseudocount=2 0.987, target_sum=5000 1.000, target_sum=20000 1.000 (thấp nhất 0.986).
- Jaccard HVG so với 2.000 cùng fold: n_hvg=1000 0.500, n_hvg=3000 0.667 — seurat_v3 xếp hạng gene theo cùng một phương sai chuẩn hóa nên các danh sách lồng nhau (= 1.000/2.000, 2.000/3.000): con số tầm thường, không đo độ ổn định.
- Ổn định danh sách HVG giữa 3 fold donor CV (Jaccard từng cặp fold, cùng n_hvg): baseline 0.754 (min 0.691), n_hvg=1000 0.765 (min 0.724), n_hvg=3000 0.763 (min 0.701).

## Diễn giải kết quả

- Kết luận n_hvg: n_hvg=1000 → tương đương, n_hvg=3000 → tương đương theo quy tắc §5.1. Bằng chứng: |ΔMacro-F1| ≤ 0.008 (≈ 0.19 SD giữa fold), fold xấu nhất Δ -0.009, recall lớp ít mẫu Δ -0.013…+0.021, lớp lệch nhiều nhất CD8+ T CD49f+ (n_hvg=1000, Δrecall +0.061). Quyết định: giữ 2.000 HVG — quyết định nhóm, lệch có chủ đích mệnh đề "nhiều cấu hình tương đương thì chọn cấu hình ít feature hơn" của §5.1: 1.000 HVG chỉ tương đương (nằm trong dao động giữa fold), không cải thiện nhất quán; 2.000 là baseline đăng ký trước và đổi sang 1.000 kéo theo train lại totalVI cùng mọi bước downstream.
- Kết luận pseudocount: pseudocount=0.5 → tương đương, pseudocount=2 → tương đương theo quy tắc §5.1. Bằng chứng: |ΔMacro-F1| ≤ 0.002 (≈ 0.06 SD giữa fold), fold xấu nhất Δ -0.005, recall lớp ít mẫu Δ -0.005…+0.005, lớp lệch nhiều nhất Plasma cell IGKC- (pseudocount=2, Δrecall -0.072). Quyết định: giữ pseudocount 1 (§5.1 baseline).
- Kết luận target_sum: target_sum=5000 → tương đương, target_sum=20000 → tương đương theo quy tắc §5.1. Bằng chứng: |ΔMacro-F1| ≤ 0.002 (≈ 0.05 SD giữa fold), fold xấu nhất Δ -0.008, recall lớp ít mẫu Δ -0.003…+0.005, lớp lệch nhiều nhất Plasma cell IGKC- (target_sum=20000, Δrecall +0.126). Quyết định: giữ target_sum 10.000 (§5.1 baseline).
- Giới hạn: đổi một yếu tố mỗi lần, siêu tham số Softmax–Logistic cố định, 3 fold donor → kết quả mô tả, không phải kiểm định thống kê; ngưỡng 0,01 / 0,02 / 2/3 fold là quy tắc vận hành đặt trước (§5.1).

## Hình

### sensitivity

![sensitivity](figures/sensitivity.png)

Mỗi cột một yếu tố (mức giữa = baseline 2.000 / 1 / 10.000); đường màu = từng fold donor CV, đứt = trung bình. Đường phẳng (|Δ| ≤ 0,01) nghĩa là kết quả không nhạy với yếu tố đó.

### per_class_delta

![per_class_delta](figures/per_class_delta.png)

Recall từng lớp của biến thể trừ baseline cùng fold, trung bình qua fold (chỉ lớp có mặt ở fold-val); màu phân kỳ tâm 0 (đỏ = biến thể tốt hơn, xanh = kém hơn).

## Bảng

- [`folds.csv`](tables/folds.csv)
- [`summary.csv`](tables/summary.csv)
- [`per_class_recall.csv`](tables/per_class_recall.csv)
- [`per_class_delta.csv`](tables/per_class_delta.csv)
- [`distribution.csv`](tables/distribution.csv)
- [`hvg_stability.csv`](tables/hvg_stability.csv)
