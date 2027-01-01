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
