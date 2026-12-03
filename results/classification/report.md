# Phân loại: Hồi quy Logistic và MLP (raw / PCA / totalVI)

Bước `classification` · 90,261 tế bào × 14,087 đặc trưng · seed 30
· tham số: `{'protocols': ['donor', 'random'], 'random_ratios': ['RATIO_4_1', 'RATIO_7_3', 'RATIO_6_4'], 'random_seeds': [30, 42, 52], 'representations': ['raw', 'pca', 'totalvi'], 'dimensions': [30, 50, 100], 'standardize_latent': True, 'dimension_selection': {'fixed': None, 'logistic_regression': {'C': 1.0, 'class_weight': 'balanced'}, 'common': {'solver': 'lbfgs', 'max_iter': 200, 'tol': 0.001}}, 'models': {'logistic_regression': {'enabled': True, 'C': [0.1, 1.0, 10.0], 'class_weight': [None, 'balanced'], 'solver': 'lbfgs', 'max_iter': 200, 'tol': 0.001}, 'mlp': {'enabled': True, 'hidden_layer_sizes': [[64], [256]], 'alpha': [0.0001, 0.001], 'batch_size': 512, 'learning_rate_init': 0.001, 'max_iter': 100, 'early_stopping': True, 'n_iter_no_change': 8, 'validation_fraction': 0.1}}, 'learning_curve': {'enabled': True, 'protocols': ['donor'], 'train_sizes': [0.1, 0.25, 0.5, 0.75, 1.0]}, 'save_predictions_protocols': ['donor'], 'seed': 30}`

## Lý thuyết và phương pháp

### Mục đích

Huấn luyện và đánh giá hai bộ phân loại thuộc Nhóm 2 của Proposal_hoan_thien_ke_hoach_va_phan_cong3.md §5.3 — Hồi quy Logistic (softmax) và Multi-Layer Perceptron (MLP) — trên ba dạng đầu vào: ma trận 2.134 đặc trưng sau tiền xử lý, biểu diễn PCA và biểu diễn totalVI. Mục tiêu là so sánh hiệu quả, chi phí, độ ổn định và dấu hiệu quá khớp giữa hai chiến lược chia dữ liệu (donor và random) theo §6, Bảng 3.

### Lý thuyết

- **Hồi quy Logistic softmax.** Với $K$ lớp, mô hình tính $p(y=k\mid x)=\dfrac{e^{w_k^\top x+b_k}}{\sum_{j=1}^{K}e^{w_j^\top x+b_j}}$ và tối thiểu hóa negative log-likelihood có điều chuẩn L2:
  $$\mathcal{L}(W)=-\frac{1}{n}\sum_{i=1}^{n}\log p(y_i\mid x_i)+\frac{1}{2C}\lVert W\rVert_2^2 .$$
  $C$ càng nhỏ càng điều chuẩn mạnh. `class_weight="balanced"` nhân trọng số mẫu của lớp $k$ với $n/(K n_k)$, giúp lớp hiếm không bị bỏ qua.
- **MLP.** Mạng truyền thẳng với $L$ lớp ẩn, hàm kích hoạt ReLU, đầu ra softmax; tối thiểu hóa log-loss cộng điều chuẩn L2 với hệ số `alpha`. `early_stopping=True` giữ lại một phần dữ liệu train (`validation_fraction`) để theo dõi loss và dừng khi không cải thiện sau `n_iter_no_change` epoch; đây là validation nội bộ của train, không phải outer validation.
- **Macro-F1.** $\mathrm{Macro\text{-}F1}=\frac{1}{K}\sum_{k=1}^{K}\frac{2P_kR_k}{P_k+R_k}$; mỗi lớp có trọng số bằng nhau nên phù hợp dữ liệu mất cân bằng (§6).
- **Generalization gap.** $\mathrm{gap}=\mathrm{Macro\text{-}F1}_{train}-\mathrm{Macro\text{-}F1}_{validation}$. Gap lớn gợi ý quá khớp; gap nhỏ nhưng điểm donor thấp hơn random có thể phản ánh dịch chuyển donor/site hơn là quá khớp (§6).
- **Learning curve.** Điểm validation khi tăng dần tỷ lệ mẫu train; nếu điểm còn tăng khi thêm dữ liệu thì mô hình chưa bão hòa, nếu gap tăng nhanh thì có dấu hiệu quá khớp.
- **Chuẩn hóa biểu diễn tiềm ẩn.** Điểm PCA và totalVI được z-score theo trung bình/độ lệch chuẩn của đúng fold-train/split-train trước khi đưa vào mô hình; đây là tham số tiền xử lý nên cũng chỉ học trên train.

### Cách thực hiện

| Nội dung (mục) | Thiết lập | Hàm |
|---|---|---|
| Split (§6) | Đọc `results/splits/tables/assignments.csv`: donor 7/1/1 và random 4:1, 7:3, 6:4 × 3 seed; không tạo split mới | `src.classification.data.build_splits` |
| Nhãn (§4) | 33 lớp có mặt ở ≥ 7/9 donor; `LabelEncoder` chỉ đổi tên lớp sang số nguyên | `encode_labels` |
| Biểu diễn raw (§5.1) | 2.000 HVG + 134 ADT, fit `Preprocessor` trên đúng fold-train/split-train | `RepresentationBuilder.build("raw")` |
| Biểu diễn PCA (§5.2) | PCA fit trên fold-train/split-train, giữ tối đa 100 thành phần; $d\in\{30,50,100\}$ là tiền tố | `RepresentationBuilder.build("pca")` |
| Biểu diễn totalVI (§5.2) | Đọc embedding của encoder cố định (đã train trên donor train) và z-score theo train/fold-train | `RepresentationBuilder.build("totalvi")` |
| Chọn $d$ (§6.2) | Macro-F1 của Hồi quy Logistic trên GroupKFold donor train; một $d$ chung cho PCA và totalVI | `ClassificationStep._select_dimension` |
| Hồi quy Logistic (§5.3) | L2, $C\in\{0{,}1;1;10\}$, `class_weight` ∈ {none, balanced}; solver lbfgs | `models.grid`, `models.make_model` |
| MLP (§5.3) | Kiến trúc `[64]`, `[256]`; `alpha` ∈ {1e-4, 1e-3}; early stopping nội bộ | `models.make_model` |
| Chọn siêu tham số (§6) | Lưới nhỏ trên 3 fold CV có sẵn trong train (GroupKFold donor hoặc các fold của random split); ưu tiên Macro-F1 trung bình cao, cùng điểm thì độ lệch chuẩn thấp | `ClassificationStep._tune_rep` |
| Đánh giá (§6, Bảng 3) | Macro-F1, Accuracy, Weighted-F1, precision/recall/F1 từng lớp, confusion matrix chuẩn hóa theo nhãn thật | `models.metrics_detail` |
| Quá khớp (§6) | Gap Macro-F1/Accuracy train−validation; learning curve theo tỷ lệ mẫu train (chỉ donor) | `fit_model`, `_learning_curve` |
| Chi phí (§6) | Thời gian fit, thời gian dự đoán, peak RAM Python (`tracemalloc`) | `fit_model` |

- Outer validation chỉ dùng để báo cáo. Siêu tham số được chọn trên các fold nằm trong train; validation ngoài (donor `13272` hoặc phần `V` của random split) không tham gia chọn cấu hình.
- Với random split, toàn bộ lưới và tiền xử lý được học lại trên fold-train; outer validation không tham gia chọn siêu tham số.
- Donor test `28045` không được dùng trong bất kỳ fit/tuning nào của giao thức donor. Giao thức random lấy mẫu trên toàn bộ phạm vi 33 lớp nên có thể chứa tế bào của donor này, đúng như §6 mô tả (random split đo khả năng trong cùng phân bố).
- `cv_results.csv` lưu toàn bộ cấu hình lưới trên từng fold để tái lập; `predictions_val.csv` lưu dự đoán outer validation của cấu hình được chọn.

### Cách kiểm chứng

- Danh sách split donor không chứa donor test 28045; train và validation không giao nhau; các fold CV trong train không giao nhau.
- Mọi split có train và validation khác rỗng, mỗi tập giữ đủ 33 lớp (do split đã bảo đảm).
- Ma trận biểu diễn hữu hạn, đúng số đặc trưng ($P=2.134$ cho raw, $d$ cho PCA/totalVI).
- Kết quả ghi cả dòng train và validation để tính gap; không dùng điểm train làm kết quả cuối.

### Đầu ra

`results/classification/tables/`: `summary.csv` (metric tổng hợp train/validation), `per_class.csv`, `confusion.csv`, `cv_results.csv` (toàn bộ lưới trên fold), `predictions_val.csv` (dự đoán outer validation của donor; random không lưu để tránh ~100 MB), `learning_curve.csv`, `cost.csv`, `dimension_selection.csv`, `class_mapping.csv`, `skipped_representations.csv`. `results/classification/models/*.joblib` cho từng split/biểu diễn/mô hình; các hình `macro_f1_validation`, `generalization_gap`, `per_class_f1_donor`, `confusion_best_donor`, `learning_curve`, `dimension_selection`; `report.md`.

### Cách đọc kết quả

- So sánh Macro-F1 validation giữa raw, PCA và totalVI trong cùng split; không so sánh điểm donor với điểm random như hai phép đo độc lập vì thành phần kiểm tra khác nhau.
- Gap dương lớn kèm điểm validation thấp là dấu hiệu quá khớp; gap nhỏ nhưng điểm donor thấp hơn random gợi ý dịch chuyển phân bố donor/site.
- Learning curve còn dốc khi thêm dữ liệu: mô hình có thể hưởng lợi từ nhiều mẫu hơn; curve bão hòa sớm: thêm dữ liệu ít cải thiện.
- $C$ nhỏ hoặc `alpha` lớn thường giảm gap nhưng có thể giảm cả điểm validation; chọn cấu hình theo Macro-F1 trung bình trên fold, không theo một fold đơn lẻ.
- Thời gian/RAM giúp so sánh chi phí; MLP thường đắt hơn Hồi quy Logistic nhưng có thể học quan hệ phi tuyến.

### Hạn chế

- totalVI là encoder cố định đã train trên donor train; bước này không fit lại totalVI. Nếu thiếu artifact embedding cho đúng các $d$ trong `configs/classification.yaml`, biểu diễn totalVI được bỏ qua và ghi vào `skipped_representations.csv` (không silently bỏ). Random split cần encoder áp lên cả tế bào ngoài donor train/validation; nếu embedding hiện có chưa phủ đủ, split đó cũng được ghi nhận là bỏ qua thay vì fit lại encoder để tránh rò rỉ.
- MLP dùng early stopping với validation nội bộ lấy ngẫu nhiên (không phân tầng) của sklearn; lớp rất hiếm có thể không xuất hiện trong phần nội bộ này.
- Lưới siêu tham số nhỏ theo §5.3, không tìm kiếm toàn diện; kết quả phụ thuộc seed và số fold.
- Split donor chỉ có một donor validation và một donor test; kết luận về khả năng khái quát hóa bị giới hạn bởi số donor độc lập.
- Peak RAM đo bằng `tracemalloc` chỉ tính allocation của Python (không gồm bộ nhớ native của BLAS); dùng để so sánh tương đối giữa mô hình.
- `predictions_val.csv` chỉ lưu outer validation của donor; dự đoán của 9 random split (~930 nghìn dòng) không lưu để tránh file quá lớn, nhưng metric/confusion/per-class vẫn đầy đủ.

## Kiểm chứng tự động (22/22 đạt)

| Kiểm tra | Kết quả | Chi tiết |
|---|---|---|
| Split donor không dùng donor test 28045 (§6) | ĐẠT | test=['28045']; dùng=['10886', '11466', '12710', '13272', '15078', '16710', '18303', '19593'] |
| Mọi split có train và validation khác rỗng | ĐẠT | 10 split |
| donor_7_1_1: train/validation không giao nhau | ĐẠT | train 68,539, val 6,767 |
| donor_7_1_1: các fold CV trong train không giao nhau | ĐẠT | 3 fold |
| RATIO_4_1_s30: train/validation không giao nhau | ĐẠT | train 68,629, val 17,158 |
| RATIO_4_1_s30: các fold CV trong train không giao nhau | ĐẠT | 3 fold |
| RATIO_4_1_s42: train/validation không giao nhau | ĐẠT | train 68,629, val 17,158 |
| RATIO_4_1_s42: các fold CV trong train không giao nhau | ĐẠT | 3 fold |
| RATIO_4_1_s52: train/validation không giao nhau | ĐẠT | train 68,629, val 17,158 |
| RATIO_4_1_s52: các fold CV trong train không giao nhau | ĐẠT | 3 fold |
| RATIO_7_3_s30: train/validation không giao nhau | ĐẠT | train 60,050, val 25,737 |
| RATIO_7_3_s30: các fold CV trong train không giao nhau | ĐẠT | 3 fold |
| RATIO_7_3_s42: train/validation không giao nhau | ĐẠT | train 60,050, val 25,737 |
| RATIO_7_3_s42: các fold CV trong train không giao nhau | ĐẠT | 3 fold |
| RATIO_7_3_s52: train/validation không giao nhau | ĐẠT | train 60,050, val 25,737 |
| RATIO_7_3_s52: các fold CV trong train không giao nhau | ĐẠT | 3 fold |
| RATIO_6_4_s30: train/validation không giao nhau | ĐẠT | train 51,472, val 34,315 |
| RATIO_6_4_s30: các fold CV trong train không giao nhau | ĐẠT | 3 fold |
| RATIO_6_4_s42: train/validation không giao nhau | ĐẠT | train 51,472, val 34,315 |
| RATIO_6_4_s42: các fold CV trong train không giao nhau | ĐẠT | 3 fold |
| RATIO_6_4_s52: train/validation không giao nhau | ĐẠT | train 51,472, val 34,315 |
| RATIO_6_4_s52: các fold CV trong train không giao nhau | ĐẠT | 3 fold |

## Phát hiện

- Bỏ qua biểu diễn chưa có artifact: totalvi (cần chạy totalVI với đúng các d trong configs/classification.yaml trước).
- Chọn d: d=30 combined=0.6582, d=50 combined=0.6676, d=100 combined=0.6814, d=30 pca=0.6582, d=50 pca=0.6676, d=100 pca=0.6814 → d=100.
- d chung cho PCA/totalVI: 100 (chọn bằng Macro-F1 Logistic Regression trên GroupKFold donor train).
- donor_7_1_1 / raw: xong 1199.3s; d=raw; best Logistic Regression: {'C': 0.1, 'class_weight': None}, MLP: {'alpha': 0.0001, 'hidden_layer_sizes': [256]}.
- donor_7_1_1 / pca: xong 254.4s; d=100; best Logistic Regression: {'C': 0.1, 'class_weight': None}, MLP: {'alpha': 0.001, 'hidden_layer_sizes': [64]}.
- RATIO_4_1_s30 / raw: xong 823.7s; d=raw; best Logistic Regression: {'C': 0.1, 'class_weight': None}, MLP: {'alpha': 0.001, 'hidden_layer_sizes': [256]}.
- RATIO_4_1_s30 / pca: xong 214.8s; d=100; best Logistic Regression: {'C': 0.1, 'class_weight': None}, MLP: {'alpha': 0.001, 'hidden_layer_sizes': [256]}.
- RATIO_4_1_s42 / raw: xong 888.9s; d=raw; best Logistic Regression: {'C': 0.1, 'class_weight': None}, MLP: {'alpha': 0.001, 'hidden_layer_sizes': [256]}.
- RATIO_4_1_s42 / pca: xong 220.3s; d=100; best Logistic Regression: {'C': 1.0, 'class_weight': None}, MLP: {'alpha': 0.001, 'hidden_layer_sizes': [256]}.
- RATIO_4_1_s52 / raw: xong 658.3s; d=raw; best Logistic Regression: {'C': 0.1, 'class_weight': None}, MLP: {'alpha': 0.0001, 'hidden_layer_sizes': [256]}.
- RATIO_4_1_s52 / pca: xong 213.4s; d=100; best Logistic Regression: {'C': 0.1, 'class_weight': None}, MLP: {'alpha': 0.0001, 'hidden_layer_sizes': [256]}.
- RATIO_7_3_s30 / raw: xong 718.4s; d=raw; best Logistic Regression: {'C': 0.1, 'class_weight': None}, MLP: {'alpha': 0.001, 'hidden_layer_sizes': [256]}.
- RATIO_7_3_s30 / pca: xong 194.9s; d=100; best Logistic Regression: {'C': 0.1, 'class_weight': None}, MLP: {'alpha': 0.001, 'hidden_layer_sizes': [256]}.
- RATIO_7_3_s42 / raw: xong 895.6s; d=raw; best Logistic Regression: {'C': 0.1, 'class_weight': None}, MLP: {'alpha': 0.001, 'hidden_layer_sizes': [256]}.
- RATIO_7_3_s42 / pca: xong 185.8s; d=100; best Logistic Regression: {'C': 1.0, 'class_weight': None}, MLP: {'alpha': 0.0001, 'hidden_layer_sizes': [256]}.
- RATIO_7_3_s52 / raw: xong 677.3s; d=raw; best Logistic Regression: {'C': 0.1, 'class_weight': 'balanced'}, MLP: {'alpha': 0.001, 'hidden_layer_sizes': [256]}.
- RATIO_7_3_s52 / pca: xong 191.9s; d=100; best Logistic Regression: {'C': 1.0, 'class_weight': None}, MLP: {'alpha': 0.0001, 'hidden_layer_sizes': [256]}.
- RATIO_6_4_s30 / raw: xong 543.8s; d=raw; best Logistic Regression: {'C': 0.1, 'class_weight': None}, MLP: {'alpha': 0.0001, 'hidden_layer_sizes': [256]}.
- RATIO_6_4_s30 / pca: xong 178.8s; d=100; best Logistic Regression: {'C': 10.0, 'class_weight': None}, MLP: {'alpha': 0.0001, 'hidden_layer_sizes': [256]}.
- RATIO_6_4_s42 / raw: xong 591.8s; d=raw; best Logistic Regression: {'C': 0.1, 'class_weight': None}, MLP: {'alpha': 0.0001, 'hidden_layer_sizes': [256]}.
- RATIO_6_4_s42 / pca: xong 154.3s; d=100; best Logistic Regression: {'C': 0.1, 'class_weight': None}, MLP: {'alpha': 0.0001, 'hidden_layer_sizes': [256]}.
- RATIO_6_4_s52 / raw: xong 552.2s; d=raw; best Logistic Regression: {'C': 0.1, 'class_weight': 'balanced'}, MLP: {'alpha': 0.001, 'hidden_layer_sizes': [256]}.
- RATIO_6_4_s52 / pca: xong 169.3s; d=100; best Logistic Regression: {'C': 0.1, 'class_weight': None}, MLP: {'alpha': 0.001, 'hidden_layer_sizes': [256]}.
- Macro-F1 validation cao nhất: 0.8154 (random/RATIO_4_1_s42, raw, mlp, d=).

## Diễn giải kết quả

- donor: tốt nhất mlp trên raw (0.7794); gap Macro-F1 train−val trung bình 0.149.
- random: tốt nhất mlp trên raw (0.8154); gap Macro-F1 train−val trung bình 0.122.
- Random split dùng lại donor cho cả train và validation nên điểm thường lạc quan hơn donor split; chênh lệch phản ánh cả dịch chuyển donor/site, không chỉ overfitting (§6).
- MLP có early stopping trên validation nội bộ của train (10%), không dùng outer validation; Logistic Regression dùng L2 với C và trọng số lớp chọn bằng CV trong train.

## Hình

### macro_f1_validation

![macro_f1_validation](figures/macro_f1_validation.png)

Cột là Macro-F1 trên outer validation; không dùng để chọn siêu tham số.

### generalization_gap

![generalization_gap](figures/generalization_gap.png)

Gap càng lớn càng gợi ý quá khớp; so sánh trong cùng protocol.

### per_class_f1_donor

![per_class_f1_donor](figures/per_class_f1_donor.png)

F1 theo lớp; hàng là biểu diễn / mô hình, cột là 33 lớp.

### confusion_best_donor

![confusion_best_donor](figures/confusion_best_donor.png)

Chuẩn hóa theo nhãn thật; đường chéo là recall.

### learning_curve

![learning_curve](figures/learning_curve.png)

Điểm validation khi tăng dần số mẫu train (siêu tham số đã khóa).

### dimension_selection

![dimension_selection](figures/dimension_selection.png)

Macro-F1 của Logistic Regression theo d trên các fold donor.

## Bảng

- [`class_mapping.csv`](tables/class_mapping.csv)
- [`skipped_representations.csv`](tables/skipped_representations.csv)
- [`dimension_selection.csv`](tables/dimension_selection.csv)
- [`summary.csv`](tables/summary.csv)
- [`per_class.csv`](tables/per_class.csv)
- [`confusion.csv`](tables/confusion.csv)
- [`cv_results.csv`](tables/cv_results.csv)
- [`predictions_val.csv`](tables/predictions_val.csv)
- [`learning_curve.csv`](tables/learning_curve.csv)
- [`cost.csv`](tables/cost.csv)
