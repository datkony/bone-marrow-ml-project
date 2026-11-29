### Mục đích

Kiểm tra embedding totalVI có mang thông tin hay không, trước khi đưa vào phân loại (§5.2 "Lượng thông tin được bảo tồn", "Quan hệ giữa thành phần và đầu ra"). Xuất tham số encoder ra file `.pkl`.

### Lý thuyết

- totalVI không có explained variance như PCA. §5.2 thay bằng khả năng tái tạo trên validation chưa tham gia train.
- NLL tái tạo của tế bào $i$ với latent $z_i$: $\mathrm{NLL}_i = -\log p_\theta(x_i \mid z_i, \ell_i) - \log p_\theta(y_i \mid z_i)$, với $x$ là RNA, $y$ là ADT, $\ell_i$ là library size quan sát.
- Mô hình mốc "không dùng thông tin latent theo từng tế bào" (§5.2): cùng mô hình, nhưng hoán vị toàn bộ vector $z$ giữa các tế bào validation. Phân phối chung của $z$ giữ nguyên, chỉ mất liên kết $z$ ↔ tế bào; library size giữ nguyên.
- Độ giảm NLL $= 1 - \overline{\mathrm{NLL}}_{\text{thật}} / \overline{\mathrm{NLL}}_{\text{hoán vị}}$. Đây không phải explained variance (§5.2), không so trực tiếp với EVR của PCA.
- Tương quan tái tạo: với mỗi đặc trưng, Pearson giữa $\log(1+\text{số đếm quan sát})$ và $\log(1+\text{kỳ vọng})$ qua các tế bào; báo cáo trung vị.
- Liên hệ latent–nhãn: MI, η², Kruskal–Wallis, silhouette như PCA (`docs/pca.md`).

### Cách thực hiện

| Nội dung (mục) | Thiết lập | Hàm |
|---|---|---|
| NLL RNA/ADT (§5.2) | Donor validation; z = trung bình hậu nghiệm đã lưu; decode giữ library size | `TOTALVAE.inference`, `generative`, `get_reconstruction_loss` (scvi-tools) |
| Mô hình mốc (§5.2) | Hoán vị z giữa tế bào, 3 seed (30, 42, 52); seed lấy mẫu nền protein cố định để so sánh cặp | `numpy.random.Generator.permutation` |
| Tương quan (§5.2) | Kỳ vọng = trung bình của phân phối NB (RNA) / hỗn hợp NB (ADT) | `scvi.distributions`, `scipy.stats.pearsonr` |
| Liên hệ nhãn (§5.2) | Mọi chiều latent, train; `cell_type`/`DonorID`/`Site` | `src.reduction.pca.association` |
| Silhouette (§5.2) | Cùng 5.000 tế bào với PCA (`pca/tables/plot_sample_cells.csv`); so với PCA cùng d | `sklearn.metrics.silhouette_score` |
| Tham số encoder | `state_dict` của encoder (numpy) + danh sách gene/protein + `init_params` | `pickle` |

### Cách kiểm chứng

- File `.pkl` đọc lại đúng từng tensor.
- Embedding đã lưu khớp kết quả mã hóa lại; embedding train chỉ gồm tế bào train; mẫu silhouette trùng PCA.
- NLL với z thật < NLL nhỏ nhất của mô hình mốc, cho RNA, ADT và tổng.

### Đầu ra

`tables/reconstruction.csv`, `association_latent_labels.csv`, `silhouette.csv`; `encoder_params/d<n>.pkl` (không commit); hình độ giảm NLL, silhouette totalVI so với PCA.

### Cách đọc kết quả

- Độ giảm NLL > 0 rõ (vượt độ lệch giữa các seed hoán vị): latent mang thông tin riêng của từng tế bào và tổng quát hóa sang donor validation.
- η² và silhouette: ngưỡng như `docs/pca.md`. Silhouette `cell_type` cao hơn `DonorID`: latent mã hóa loại tế bào nhiều hơn nguồn mẫu.
- Thước đo quyết định cho phân loại là Macro-F1 validation của Logistic Regression (§6, "Chọn cấu hình chính"), làm ở bước phân loại.

### Hạn chế

- NLL dùng một mẫu nền protein trong decoder (seed cố định), không phải log-likelihood biên.
- Hoán vị toàn bộ z là mốc thô; xếp hạng từng chiều bằng ΔNLL hoán vị từng chiều là bước tiếp theo (§5.2).
