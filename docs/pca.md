### Mục đích

Giảm chiều ma trận 2.134 đặc trưng bằng PCA, báo cáo lượng phương sai bảo tồn, điểm chiếu và liên hệ của PC1–PC6 với nhãn (§5.2, Bảng 3 TN2).

### Lý thuyết

- PCA tìm các hướng trực giao có phương sai lớn nhất của ma trận train đã định tâm $X$. Với ma trận hiệp phương sai $\Sigma=\frac{1}{n-1}X^\top X$, thành phần $j$ là vector riêng $v_j$ với trị riêng $\lambda_j$ (giảm dần); điểm chiếu $z_j = Xv_j$.
- $\mathrm{EVR}_j=\lambda_j/\sum_l \lambda_l$; $\mathrm{EVR}_{cum}(d)=\sum_{j\le d}\mathrm{EVR}_j$.
- Do định tâm, trung bình điểm chiếu trên tập fit ≈ 0 (§5.2).
- $\eta^2 = SS_{between}/SS_{total}=\frac{F\,df_b}{F\,df_b+df_w}$ (ANOVA một yếu tố); bổ sung Kruskal–Wallis $H$ và $\eta^2_H=(H-k+1)/(n-k)$ khi giả định ANOVA không đạt (§5.2).
- Mutual information giữa từng PC và nhãn; silhouette với nhãn tham chiếu (§5.2).

### Cách thực hiện

| Nội dung (mục) | Thiết lập | Hàm |
|---|---|---|
| Fit / transform (§5.2) | Fit trên train donor split, transform validation | `sklearn.decomposition.PCA(svd_solver="covariance_eigh")` |
| Số chiều (§5.2, TN2) | $d\in\{30, 50, 100\}$ cho phân loại/phân cụm; $d=\lfloor 2134/3\rfloor=711$ cho hồi quy; PCA lồng nhau nên fit một lần 711 thành phần | — |
| Thống kê thành phần (§5.2) | Eigenvalue, EVR, EVR tích lũy; mean, median, variance, SD, min, max, tứ phân vị điểm chiếu (train và validation) | `numpy` |
| Sáu thành phần (§5.2) | PC1–PC6 theo EVR giảm dần; 15 cặp scatter tô theo `cell_type`, `DonorID`, `Site` | `matplotlib` |
| Liên hệ với nhãn (§5.2) | Boxplot PC1–PC6 theo `cell_type`; MI, η², Kruskal–Wallis cho `cell_type`/`DonorID`/`Site` trên train | `mutual_info_classif`, `scipy.stats.f_oneway`, `scipy.stats.kruskal` |
| Silhouette (§5.2) | Theo `cell_type`/`DonorID`/`Site` tại mỗi $d$ | `sklearn.metrics.silhouette_score` |

- Lấy mẫu vẽ và silhouette: 5.000 tế bào train, seed 30; danh sách `cell_id` lưu ở `tables/plot_sample_cells.csv` để totalVI dùng cùng tập (§5.2).
- Chọn $d$ bằng validation thực hiện ở bước phân loại; bước này báo cáo cả ba giá trị.

### Cách kiểm chứng

- EVR giảm dần, EVR tích lũy ≤ 1.
- Điểm chiếu train có $|\text{mean}|/\text{SD} \approx 0$.

### Đầu ra

`tables/components.csv`, `evr_by_d.csv`, `score_stats.csv`, `association_pc_labels.csv`, `silhouette.csv`, `plot_sample_cells.csv`; hình scree + EVR tích lũy, 15 cặp × 3 nhãn, boxplot theo `cell_type`, heatmap η²/MI.

### Cách đọc kết quả

- η²: 0,01 nhỏ, 0,06 trung bình, 0,14 lớn (Cohen, 1988).
- Silhouette: > 0,5 cấu trúc rõ, 0,25–0,5 cấu trúc yếu, < 0,25 cụm chồng lấn nhiều (Kaufman & Rousseeuw, 1990).

### Hạn chế

- PCA tối đa hóa phương sai, không tối đa hóa khả năng phân lớp; PC có EVR lớn chưa chắc phân biệt `cell_type` tốt.
- Với $n$ lớn, p-value gần như luôn ≈ 0; đọc η², η²_H, MI thay vì p-value.
- Silhouette ưu tiên cụm lồi; lớp kéo dài cho silhouette thấp dù vẫn tách được.
