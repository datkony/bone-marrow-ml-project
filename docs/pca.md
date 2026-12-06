### Mục đích

Giảm chiều ma trận P = 2.134 đặc trưng bằng PCA, chọn số chiều chính theo EVR (PCA-90), mô tả điểm chiếu và liên hệ của PC1–PC4 với nhãn (`Proposal_do_an_hoc_may_ban_cuoi_cung.md` §5.2 dòng 99–111, Bảng 3 TN3–TN4).

### Lý thuyết

- Trọng số khối (§5.1, `configs/pca.yaml` `modality_weighting`): A = $[X_R, X_{ADT}]$; B = $[w_R X_R, w_{ADT}X_{ADT}]$, $w_m=1/\sqrt{\operatorname{Tr}(\hat\Sigma_{m,train})}$ (mẫu số $n-1$), học trên train và áp nguyên cho validation. **Nhánh PCA khóa B** (quyết định của nhóm theo quy tắc §5.1: bước `modality_weighting` cho B tăng Macro-F1 ≥ 0,01 ở 3/3 fold, recall lớp ít mẫu không giảm). Sau B, khối ADT (134 đặc trưng) có tổng phương sai bằng khối RNA (2.000), nên PCA-90 cần ít PC hơn A. Raw P = 2.134 giữ A (§5.3).
- PCA tìm các hướng trực giao có phương sai lớn nhất của ma trận train đã định tâm $X$. Với $\Sigma=\frac{1}{n-1}X^\top X$, thành phần $j$ là vector riêng $v_j$ với trị riêng $\lambda_j$ (giảm dần); điểm chiếu $z_j = Xv_j$.
- $\mathrm{EVR}_j=\lambda_j/\sum_{l=1}^{P}\lambda_l$; $\mathrm{EVR}_{cum}(k)=\sum_{j\le k}\mathrm{EVR}_j$ (§5.2).
- d chính = $\min\{k: \mathrm{EVR}_{cum}(k)\ge 0{,}90\}$ (**PCA-90**); báo cáo thêm ngưỡng 80% và 95% để kiểm tra độ nhạy. Ngưỡng là tiêu chí vận hành đăng ký trước, không phải tối ưu phổ quát (§5.2).
- Do định tâm, trung bình điểm chiếu trên tập fit ≈ 0 (§5.2).
- Mutual information kNN giữa từng PC (liên tục) và nhãn (phân loại), `n_neighbors` = 5 là chính, 3 và 10 là độ nhạy; báo cáo nếu thứ hạng PC đổi (§5.2). Silhouette theo nhãn tham chiếu trên mẫu tế bào chung (§5.2).

### Cách thực hiện

| Nội dung (mục) | Thiết lập | Hàm |
|---|---|---|
| Trọng số khối (§5.1) | B: $w_m$ từ tổng `np.var(ddof=1)` từng khối trên donor train | `modality_weights` |
| Fit / transform (§5.2) | Fit trên toàn bộ tế bào donor train (đầu ra `preprocessing.fitted` × trọng số khối), transform donor validation; giữ mọi thành phần để EVR đúng định nghĩa | `PCA(svd_solver="covariance_eigh")` |
| Số chiều (§5.2) | d tại EVR 80/90/95%; PCA-90 là cấu hình chính cho phân loại (bước phân loại fit lại PCA-90 trên từng fold/split-train) | `np.searchsorted` |
| Thống kê PC1–PC4 (§5.2) | mean, median, variance, SD, min, max, tứ phân vị trên train và validation | `numpy` |
| Trực quan hóa (§5.2) | 6 cặp PC1–PC4 tô theo `cell_type`, `DonorID`, `Site`; boxplot PC1–PC4 theo `cell_type`; bảng màu 60 màu phân biệt cho 45 lớp (`palette`); hàm vẽ dùng chung với Z-PC của `totalvi_eval` | `fig_pairs`, `fig_box` |
| Liên hệ với nhãn (§5.2) | MI của PC1–PC4 với `cell_type`/`DonorID`/`Site`, `discrete_features=False`, `random_state=30` | `mutual_info_classif` |
| Silhouette (§5.2) | Theo 3 nhãn tại d của mỗi ngưỡng EVR | `silhouette_score` |

Lựa chọn của nhóm: mẫu vẽ/silhouette 5.000 tế bào train, seed 30, lưu `tables/plot_sample_cells.csv` để mọi biểu diễn dùng cùng danh sách (§5.2 yêu cầu cùng tế bào/seed, không nêu số); `embeddings/pca.npz` lưu 64 PC đầu cho `totalvi_eval`. Bỏ η²/Kruskal–Wallis và 15 cặp PC1–PC6 của kế hoạch cũ (bản cuối cùng không yêu cầu).

### Cách kiểm chứng

- EVR giảm dần; giữ mọi thành phần thì EVR tích lũy = 1.
- Điểm chiếu train có $|\text{mean}|/\text{SD} \approx 0$.

### Đầu ra

`tables/components.csv`, `evr_thresholds.csv`, `score_stats.csv`, `mutual_info_pc_labels.csv`, `silhouette.csv`, `plot_sample_cells.csv`; `embeddings/pca.npz` (`z_train`, `z_val`, `cell_id_train`, `cell_id_val`; không commit); hình scree + EVR tích lũy, 6 cặp × 3 nhãn, boxplot theo `cell_type`.

### Cách đọc kết quả

- Silhouette: > 0,5 cấu trúc rõ, 0,25–0,5 cấu trúc yếu, < 0,25 cụm chồng lấn nhiều (Kaufman & Rousseeuw, 1990).
- MI (nat) = 0 nghĩa là độc lập; MI ước lượng không diễn giải như quan hệ nhân quả (§5.2).

### Hạn chế

- PCA tối đa hóa phương sai, không tối đa hóa khả năng phân lớp; PC1–PC4 chưa chắc là các chiều phân biệt `cell_type` tốt nhất (§5.2).
- So sánh Macro-F1 giữa PCA-80/90/95 (độ nhạy downstream, §5.2) ở bước `pca_dimension` (`results/classification/pca_dimension/`); bước phân loại dùng PCA-90.
- Silhouette ưu tiên cụm lồi; lớp kéo dài cho silhouette thấp dù vẫn tách được.
