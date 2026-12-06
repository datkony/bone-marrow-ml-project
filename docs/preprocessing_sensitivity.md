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
