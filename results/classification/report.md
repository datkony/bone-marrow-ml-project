# Phân loại (12 notebook Kaggle, 22 tập kết quả, 63 cấu hình)

Tổng hợp toàn bộ kết quả phân loại từ 12 notebook Kaggle sau khi tái cấu trúc từ `results/results/sets/` sang `results/classification/`. Mọi outputs phân loại nằm dưới `results/classification/`: bảng gộp tại `tables/` (mỗi dòng có `source_set`), artefact từng split/seed tại `seeds/`, kết quả nguyên bản từng notebook tại `sets/<set_name>/`, hình tại `figures/`.

- 22 set thư mục: nb10_raw_RATIO_6_4_s30, nb11_raw_RATIO_6_4_s42, nb12_raw_RATIO_6_4_s52, nb1_dummy_logistic, nb2_RATIO_4_1_s30, nb2_RATIO_4_1_s42, nb2_RATIO_4_1_s52, nb2_RATIO_6_4_s30, nb2_RATIO_6_4_s42, nb2_RATIO_6_4_s52, nb2_RATIO_7_3_s30, nb2_RATIO_7_3_s42, nb2_RATIO_7_3_s52, nb2_donor_pca, nb2_donor_totalvi, nb3_donor_raw, nb4_raw_RATIO_4_1_s30, nb5_raw_RATIO_4_1_s42, nb6_raw_RATIO_4_1_s52, nb7_raw_RATIO_7_3_s30, nb8_raw_RATIO_7_3_s42, nb9_raw_RATIO_7_3_s52
- 63 cấu hình chi tiết trong `tables/summary.csv` (3 donor × 3 mô hình = 9; 9 random split × 2 replicate × 3 mô hình = 54).
- Mô hình bật theo `configs/classification.yaml`: `dummy`, `logistic_regression`, `linear_svc` (không chạy `decision_tree`, `gaussian_nb`).
- Biểu diễn: `raw`, `pca`, `totalvi` (donor); `raw`, `pca` (random). Không dùng fold CV cho classifier; 3 seed random 30/42/52.

## Lý thuyết và phương pháp

### Mục đích

So sánh baseline `DummyClassifier` và **bốn classifier chính** của `Proposal_do_an_hoc_may_ban_cuoi_cung.md` §5.3, §6 (Bảng 3 TN6): Decision Tree, Gaussian Naïve Bayes, Softmax–Logistic (`LogisticRegression` multinomial L2), Linear SVM (`LinearSVC`) — trên ba biểu diễn: ma trận $P=2.134$ đặc trưng, PCA-90 và totalVI; theo hai giao thức chia độc lập của §6 (donor-held-out và random cell split). totalVI **chỉ** chạy nhánh donor-held-out. **Không dùng cross-validation cho bất kỳ classifier nào** (§4 dòng 55, §6 dòng 186/190/223): lưới siêu tham số được chấm trực tiếp trên validation của nhánh tương ứng.

### Lý thuyết

- **Dummy (most_frequent)**: luôn dự đoán lớp phổ biến nhất ở train; mốc không dùng feature (§5.3).
- **Decision Tree**: chia đệ quy theo ngưỡng một đặc trưng, chọn phép chia giảm nhiều nhất độ vẩn đục Gini hoặc entropy; lưới `criterion`, `max_depth`, `min_samples_leaf`, `class_weight`.
- **Gaussian NB**: giả định các đặc trưng độc lập có điều kiện theo nhãn, xác suất hậu nghiệm tỉ lệ $\pi_k\prod_j \mathcal N(x_j\mid\mu_{kj},\sigma^2_{kj})$; lưới `var_smoothing`. Không có `class_weight`.
- **Softmax–Logistic**: $p(y=c\mid x)=\frac{\exp(w_c^\top x+b_c)}{\sum_{c'}\exp(w_{c'}^\top x+b_{c'})}$, huấn luyện multinomial L2 bằng `lbfgs`; lưới $C\in\{0{,}1;1;10\}$ × `class_weight`, nghiệm biên mở rộng đúng một lần (0,01 hoặc 100); `predict_proba` tổng mỗi mẫu bằng 1, dùng làm teacher xác suất cho hồi quy (Giai đoạn 6) và đánh giá calibration (Brier, log-loss, reliability 10 bin).
- **Linear SVM**: `sklearn.svm.LinearSVC` (squared hinge, one-vs-rest tuyến tính), trả decision score **không** phải xác suất nên không so calibration như Softmax; lưới $C$ × `class_weight`, mở rộng biên một lần.
- **Không dùng** K-NN, MLP, SVM-RBF, K-Means trong thực nghiệm chính. `ConvergenceWarning` → nhân đôi `max_iter` đúng một lần; vẫn không hội tụ thì đánh dấu không hợp lệ (§5.3).

### Cách thực hiện

- Đọc split từ `results/splits/tables/assignments.csv`: donor `7/1/1` (fit = 7 donor train, validation = `13272`, **không đọc test `28045`**); random = 3 tỷ lệ `4:1, 7:3, 6:4` × 3 seed `30, 42, 52` trên **toàn bộ 9 donor** ($C_{train}$), 9 split. Tập nhãn cố định $C_{train}$ (§4).
- Mọi bước fit từ dữ liệu (HVG `seurat_v3`, normalize/log1p, CLR, z-score, trọng số khối, PCA, classifier) chỉ fit trên training partition của split đang chạy rồi áp dụng cho validation (§5.1, §5.3). raw giữ trọng số A; PCA dùng trọng số B.
- **Chọn siêu tham số trên validation của nhánh tương ứng** (donor `13272`; random validation của từng tỷ lệ × seed): Macro-F1 cao nhất; chênh $\le 0{,}01$ coi là hòa → recall nhóm lớp ít mẫu train → **SD Macro-F1 qua 3 seed random** → thời gian predict → peak RAM (§5.3 dòng 152). Nhánh random dùng cùng cấu hình cho 3 seed của một tỷ lệ, được chọn từ toàn bộ 3 seed; donor chỉ có một donor validation (hạn chế đã công bố).
- **Lưu theo seed:** các seed chạy tuần tự 30 → 42 → 52; ngay sau mỗi seed ghi `seeds/<split_name>/` gồm `log.txt`, `tables/grid_results_<rep>.csv`, `tables/predictions_val_<rep>_preliminary.csv`, rồi sau khi chọn cấu hình chung của tỷ lệ ghi `tables/summary_<rep>.csv`, `tables/predictions_val_<rep>_selected.csv` và mô hình `models/<rep>__<model>__<hash>.joblib` (không ghi đè, §6 dòng 190 / Task 2).
- Metric chính: Macro-F1 trên `labels=C_train`, `zero_division=0`; bổ sung Accuracy, Weighted-F1, per-class precision/recall/F1/support, confusion matrix chuẩn hóa theo nhãn thật, Macro-F1_observed, `Coverage=|C_observed|/|C_train|`, $G_{F1,\text{obs}}=\text{MacroF1}_{train}(C^{val}_{obs})-\text{MacroF1}_{val}(C^{val}_{obs})$, thời gian fit/predict, peak RAM. Random báo mean ± SD và từng seed; donor báo kết quả đơn lẻ.

### Cách kiểm chứng

- Macro-F1 hữu hạn trong [0, 1]; Softmax–Logistic `predict_proba` mỗi mẫu tổng = 1; mô hình hội tụ sau tối đa một lần tăng `max_iter`; Brier/log-loss hữu hạn.
- Không dùng donor test `28045`; train/validation không giao nhau; **không có fold CV** trong bảng lưới; random dùng đúng 3 seed 30/42/52 và cả 9 donor.
- Cờ overfitting §6 (nhánh random): $G_{F1,\text{obs}}\ge 0{,}05$ (validation thấp hơn train) ở tối thiểu 2 trong 3 seed của cùng tỷ lệ / biểu diễn / mô hình; mức 0,05 là ngưỡng vận hành, không phải kiểm định.

### Cách đọc hình và bảng

- `figures/macro_f1_gap_donor.png`: Macro-F1 donor validation và gap từng (biểu diễn, mô hình).
- `figures/macro_f1_gap_random.png`, `figures/random_seed_curves.png`: mean ± SD qua 3 seed và đường từng seed theo tỷ lệ.
- `figures/confusion_best_donor.png`: chuẩn hóa theo nhãn thật (đường chéo = recall).
- `figures/reliability_donor_val.png`: reliability one-vs-rest 10 bin của Softmax trên donor validation (không OOF train do không CV).
- `tables/summary.csv` (cấu hình chọn), `tables/grid_results.csv` (mọi ô lưới), `tables/random_seed_results.csv` (từng seed), `tables/per_class.csv`, `tables/confusion.csv`, `tables/predictions_val.csv`, `tables/regularization.csv` (phản ứng train vs validation theo mức regularization), `tables/grid_expansion.csv`, `tables/reliability.csv`; artefact từng seed trong `seeds/`.

### Hạn chế

- Chọn siêu tham số trực tiếp trên validation của nhánh tương ứng (không CV) có thể làm điểm validation lạc quan hơn quy trình có tuning lồng nhau; không dùng donor test để điều chỉnh.
- Random split để cùng donor ở train và validation nên lạc quan hơn donor-held-out; chịu ảnh hưởng dịch chuyển donor/site, không chỉ overfitting (§6).
- Nhánh donor chỉ có một donor validation (`13272`) và một donor test (`28045`), không bootstrap tế bào như quan sát độc lập; mean ± SD qua 3 seed là mô tả độ biến thiên, không phải kiểm định thống kê.
- `LinearSVC` trả decision score, không có xác suất hậu nghiệm; chỉ Softmax–Logistic được đánh giá calibration và dùng làm teacher hồi quy.

## Kiểm chứng tự động (9/9 đạt, gộp từ 22 báo cáo set)

| Kiểm tra | Kết quả | Số set | Chi tiết |
|---|---|---|---|
| Nhánh donor-held-out không dùng tế bào donor test 28045 (§6; nhánh random dùng cả 9 donor) | ĐẠT | 22/22 | donor dùng ở nhánh donor: ['10886', '11466', '12710', '13272', '15078', '16710', '18303', '19593'] |
| Train/validation không giao nhau; không fold CV cho classifier (§6 dòng 186/190/223) | ĐẠT | 22/22 | 10 split; không có fold |
| Random: đúng tỷ lệ × seed đã cấu hình trên toàn bộ 9 donor (§6 dòng 190) | ĐẠT | 22/22 | tỷ lệ ['RATIO_4_1', 'RATIO_6_4', 'RATIO_7_3']; seed [30, 42, 52]; 9 donor; 9 split |
| Metric hữu hạn, Macro-F1 ∈ [0, 1] | ĐẠT | 22/22 | 42 cấu hình |
| Mô hình cuối hội tụ (sau tối đa 1 lần nhân đôi max_iter, §5.3) | ĐẠT | 22/22 | tất cả hội tụ |
| Không dùng cross-validation/fold cho classifier (§6 dòng 186/190/223) | ĐẠT | 22/22 | 167 ô lưới trên validation trực tiếp, 0 fold |
| Thời gian fit cấu hình chọn không bất thường so với lưới cùng split (I4) | ĐẠT | 22/22 | mọi cấu hình chọn nằm trong phân phối thời gian ô lưới |
| Softmax–Logistic: predict_proba mỗi mẫu tổng = 1 (§5.3) | ĐẠT | 1/22 | 21 mô hình |
| Calibration Softmax: Brier/log-loss hữu hạn trên validation (§5.3, §6) | ĐẠT | 1/22 | 21 mô hình; Brier validation 0.153–0.299 |

## Tổng hợp kết quả theo nhánh / biểu diễn / mô hình

| Giao thức | Biểu diễn | Mô hình | Số cấu hình | Macro-F1 val (mean ± SD) | Gap F1 (mean ± SD) |
|---|---|---|---:|---:|---:|
| donor | pca | dummy | 1 | 0.001 ± nan | 0.012 ± nan |
| donor | pca | linear_svc | 1 | 0.775 ± nan | 0.129 ± nan |
| donor | pca | logistic_regression | 1 | 0.781 ± nan | 0.124 ± nan |
| donor | raw | dummy | 1 | 0.001 ± nan | 0.012 ± nan |
| donor | raw | linear_svc | 1 | 0.729 ± nan | 0.238 ± nan |
| donor | raw | logistic_regression | 1 | 0.753 ± nan | 0.247 ± nan |
| donor | totalvi | dummy | 1 | 0.001 ± nan | 0.012 ± nan |
| donor | totalvi | linear_svc | 1 | 0.696 ± nan | 0.062 ± nan |
| donor | totalvi | logistic_regression | 1 | 0.714 ± nan | 0.064 ± nan |
| random | pca | dummy | 9 | 0.012 ± 0.000 | -0.000 ± 0.000 |
| random | pca | linear_svc | 9 | 0.817 ± 0.005 | 0.068 ± 0.006 |
| random | pca | logistic_regression | 9 | 0.820 ± 0.005 | 0.088 ± 0.006 |
| random | raw | dummy | 9 | 0.012 ± 0.000 | -0.000 ± 0.000 |
| random | raw | linear_svc | 9 | 0.791 ± 0.010 | 0.155 ± 0.019 |
| random | raw | logistic_regression | 9 | 0.803 ± 0.003 | 0.185 ± 0.003 |

## Bảng gộp

- [`confusion.csv`](tables/confusion.csv) (72,828 dòng)
- [`grid_expansion.csv`](tables/grid_expansion.csv) (29 dòng)
- [`grid_results.csv`](tables/grid_results.csv) (331 dòng)
- [`per_class.csv`](tables/per_class.csv) (2,142 dòng)
- [`predictions_val.csv`](tables/predictions_val.csv) (1,461,087 dòng)
- [`random_seed_results.csv`](tables/random_seed_results.csv) (54 dòng)
- [`regularization.csv`](tables/regularization.csv) (226 dòng)
- [`reliability.csv`](tables/reliability.csv) (904 dòng)
- [`summary.csv`](tables/summary.csv) (63 dòng)

## Hình (theo set)

- 47 ảnh trong `figures/`, đặt tên `<set_name>__<tên_hình>.png` để tránh trùng tên giữa các set; báo cáo nguyên bản kèm chú thích tại `sets/<set_name>/report.md`.

## Artefact từng split/seed

- `seeds/<split_name>/` gồm `tables/`, `models/*.joblib` và `log.txt`, gộp từ các set có cùng split.

## Báo cáo nguyên bản theo set

| Set | Báo cáo | Số cấu hình |
|---|---|---:|
| `nb10_raw_RATIO_6_4_s30` | [report.md](sets/nb10_raw_RATIO_6_4_s30/report.md) | 1 |
| `nb11_raw_RATIO_6_4_s42` | [report.md](sets/nb11_raw_RATIO_6_4_s42/report.md) | 1 |
| `nb12_raw_RATIO_6_4_s52` | [report.md](sets/nb12_raw_RATIO_6_4_s52/report.md) | 1 |
| `nb1_dummy_logistic` | [report.md](sets/nb1_dummy_logistic/report.md) | 42 |
| `nb2_RATIO_4_1_s30` | [report.md](sets/nb2_RATIO_4_1_s30/report.md) | 1 |
| `nb2_RATIO_4_1_s42` | [report.md](sets/nb2_RATIO_4_1_s42/report.md) | 1 |
| `nb2_RATIO_4_1_s52` | [report.md](sets/nb2_RATIO_4_1_s52/report.md) | 1 |
| `nb2_RATIO_6_4_s30` | [report.md](sets/nb2_RATIO_6_4_s30/report.md) | 1 |
| `nb2_RATIO_6_4_s42` | [report.md](sets/nb2_RATIO_6_4_s42/report.md) | 1 |
| `nb2_RATIO_6_4_s52` | [report.md](sets/nb2_RATIO_6_4_s52/report.md) | 1 |
| `nb2_RATIO_7_3_s30` | [report.md](sets/nb2_RATIO_7_3_s30/report.md) | 1 |
| `nb2_RATIO_7_3_s42` | [report.md](sets/nb2_RATIO_7_3_s42/report.md) | 1 |
| `nb2_RATIO_7_3_s52` | [report.md](sets/nb2_RATIO_7_3_s52/report.md) | 1 |
| `nb2_donor_pca` | [report.md](sets/nb2_donor_pca/report.md) | 1 |
| `nb2_donor_totalvi` | [report.md](sets/nb2_donor_totalvi/report.md) | 1 |
| `nb3_donor_raw` | [report.md](sets/nb3_donor_raw/report.md) | 1 |
| `nb4_raw_RATIO_4_1_s30` | [report.md](sets/nb4_raw_RATIO_4_1_s30/report.md) | 1 |
| `nb5_raw_RATIO_4_1_s42` | [report.md](sets/nb5_raw_RATIO_4_1_s42/report.md) | 1 |
| `nb6_raw_RATIO_4_1_s52` | [report.md](sets/nb6_raw_RATIO_4_1_s52/report.md) | 1 |
| `nb7_raw_RATIO_7_3_s30` | [report.md](sets/nb7_raw_RATIO_7_3_s30/report.md) | 1 |
| `nb8_raw_RATIO_7_3_s42` | [report.md](sets/nb8_raw_RATIO_7_3_s42/report.md) | 1 |
| `nb9_raw_RATIO_7_3_s52` | [report.md](sets/nb9_raw_RATIO_7_3_s52/report.md) | 1 |
