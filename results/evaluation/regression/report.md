# Hồi quy từ xác suất teacher: Ridge và RandomForestRegressor (GĐ6)

Bước `regression` · 90,261 tế bào × 14,087 đặc trưng · seed 30
· tham số: `{'verbose': False}`

## Lý thuyết và phương pháp

### Mục đích

Mô phỏng xác suất của bộ phân loại Softmax–Logistic (teacher) bằng Ridge Regression và RandomForestRegressor (student) theo §6 dòng 227–243 và Giai đoạn 6. Mọi thao tác học tham số chỉ dùng training partition của từng split; **không cross-validation, không OOF target** cho cả teacher lẫn student. Donor test `28045` chưa mở.

### Class-support preflight và teacher target

Trước khi chọn lớp đích $c^*$, chỉ xét các lớp trong $\Ctrain$ có ít nhất một tế bào trong training partition của split đang chạy, xếp theo số tế bào train giảm dần. Fit teacher `LogisticRegression` multinomial **một lần** trên ma trận raw $P=2\,134$ đặc trưng (chấu A) của đúng training partition, với cấu hình đã khóa trước từ validation của nhánh tương ứng: donor `C=10, class_weight=balanced`, random `C=0.01, class_weight=balanced` (lấy từ `results/classification/tables/summary.csv`, không chỉnh theo kết quả hồi quy). Chọn lớp đầu tiên có phương sai xác suất in-sample trên train $\ge 10^{-8}$ và kiểm tra $c^*\in \texttt{teacher.classes\_}$ trước khi chấm validation.

$$y_T(x)=P_{\text{teacher}}(Y=c^*\mid x)=\frac{\exp(w_{c^*}^\top x+b_{c^*})}{\sum_{r=1}^{K}\exp(w_r^\top x+b_r)}.$$

Target train là **in-sample** (có thể lạc quan), target validation do chính teacher ở trên tạo ra; cùng một hàm/teacher được dùng cho raw, PCA-1/3 và totalVI trong cùng split. Bảng `teacher_audit.csv` lưu $c^*$, số tế bào và số donor của $c^*$ trên train, phương sai target train/validation, Brier/log-loss one-vs-rest của teacher, `teacher.classes_` và hash của `teacher_fit_cell_ids` / `teacher_score_cell_ids`; danh sách cell ID đầy đủ nén trong `teacher_audit/<split>.npz`. Không gọi target train là OOF và không diễn giải xác suất này là xác suất hậu nghiệm đã hiệu chỉnh (đặc biệt với `class_weight=balanced`).

### Đầu vào student

- **raw**: $P=2\,134$ đặc trưng đã tiền xử lý (chấu A), `StandardScaler` fit trên student-train cho Ridge và totalVI; RandomForest không cần scaling.
- **PCA-1/3**: $d=\lfloor P/3\rfloor=711$ thành phần sau trọng số khối B, fit trên student-train; báo cáo EVR tích lũy thực tế (không gọi là PCA-90). Với Ridge, so sánh hai cấu hình PC giữ nguyên thang phương sai và PC qua `StandardScaler`; nếu $|RMSE_{\text{scaled}}-RMSE_{\text{unscaled}}|/RMSE_{\text{unscaled}}\le 0{,}01$ thì ưu tiên không chuẩn hóa lại để bảo toàn cấu trúc eigenvalue.
- **totalVI latent**: $d=16$ (`results/reduction/totalvi/selected.json`, embedding từ Drive của Yến), chỉ ở nhánh donor-held-out; `StandardScaler` fit trên student-train cho Ridge.

### Lưới tham số và chọn theo validation

Ridge: $\alpha\in\{0{,}1;1;10;100\}$, `solver="cholesky"`. RandomForest: `max_depth` $\in\{10,20\}$, `min_samples_leaf` $\in\{5,10\}$, `n_estimators=100` sau pilot 50/100/200 (giữ 100 nếu RMSE khi tăng lên 200 không giảm $\ge 1\%$ ở cả hai nhánh); `max_features="sqrt"` và `max_samples=0.8` được khóa trước để giới hạn chi phí trên $711$–$2\,134$ chiều (~46/27 feature mỗi nút), `random_state=30`, `n_jobs=8`. Lưới đầy đủ chạy trên các split đại diện (`donor_7_1_1` và ba random split seed 30), chọn cấu hình theo RMSE trên validation của nhánh tương ứng (donor: donor validation 13272; random: trung bình 9 random validation), sau đó áp dụng cấu hình đã chọn cho **toàn bộ 10 split** (donor + 3 tỷ lệ × 3 seed). Kết quả từng split lưu ngay trong `results/regression/splits/<split>/` trước khi tổng hợp.

Báo cáo MAE, RMSE, $R^2$, Pearson và Spearman trên train và validation cùng baseline hằng số $\hat y_i=\bar y_{\text{train}}$ (trung bình target in-sample của train). $R^2$ âm được giữ nguyên; nếu phương sai target validation gần 0 thì ghi NA. Pearson/Spearman chỉ đo liên hệ, không thay thế MAE/RMSE/R².

## Kiểm chứng tự động (5/5 đạt)

| Kiểm tra | Kết quả | Chi tiết |
|---|---|---|
| Đủ 10 split, teacher fit đúng training partition và không đọc donor test | ĐẠT | 10 split; donor test 28045 không xuất hiện |
| Class-support preflight và phương sai target train ≥ 1e-8 | ĐẠT | min var(target train) = 0.008841 |
| PCA-1/3 đúng d = floor(P/3) và báo cáo EVR tích lũy | ĐẠT | d = 711; EVR = 0.7722–0.7761 |
| Đủ Ridge (4 alpha), RandomForest (4 tổ hợp), naive baseline và 5 metric | ĐẠT | 364 dòng; 10 split × 4 biểu diễn; 4 alpha, 4 tổ hợp RF trên split đại diện |
| Pilot 50/100/200 cây hoàn tất trên cả hai nhánh | ĐẠT | 24 dòng pilot |

## Phát hiện

- Teacher: donor_7_1_1 → B1 B IGKC+ (n_train=654, var=0.0094, Brier_val=0.0071)
- Nhánh donor: tốt nhất random_forest trên totalvi ({"max_depth": 20, "max_features": "sqrt", "max_samples": 0.8, "min_samples_leaf": 5, "n_estimators": 100}), RMSE val = 0.0538 vs baseline 0.0676 (20.4% thấp hơn).
- Nhánh random: tốt nhất random_forest trên raw ({"max_depth": 20, "max_features": "sqrt", "max_samples": 0.8, "min_samples_leaf": 5, "n_estimators": 100}), RMSE val = 0.0589 vs baseline 0.0908 (35.1% thấp hơn).
- EVR PCA-1/3: donor_7_1_1 = 0.7724.

## Diễn giải kết quả

- Target train là in-sample của teacher (không phải OOF), nên RMSE train lạc quan; chỉ dùng RMSE/R²/MAE trên hold-out để so sánh student với baseline.
- Teacher dùng class_weight=balanced nên xác suất không đảm bảo calibration; target được hiểu là teacher score, không phải xác suất hậu nghiệm sinh học độc lập.
- Random split trộn cả 9 donor nên điểm student random cao hơn donor-held-out; không diễn giải chênh lệch này là hiệu ứng nhân quả thuần túy của donor.
- Donor test 28045 vẫn chưa mở; mọi lựa chọn teacher/student chỉ dựa trên train/validation.

## Hình

### student_rmse

![student_rmse](figures/student_rmse.png)

RMSE validation nhỏ nhất của Ridge/RandomForest theo biểu diễn và nhánh.

### ridge_alpha

![ridge_alpha](figures/ridge_alpha.png)

RMSE validation theo alpha Ridge trên raw và PCA-1/3, hai nhánh.

### rf_pilot

![rf_pilot](figures/rf_pilot.png)

RMSE validation theo số cây 50/100/200 trên hai nhánh.

## Bảng

- [`metrics.csv`](tables/metrics.csv)
- [`teacher_audit.csv`](tables/teacher_audit.csv)
- [`pca_evr.csv`](tables/pca_evr.csv)
- [`selection.csv`](tables/selection.csv)
- [`rf_pilot.csv`](tables/rf_pilot.csv)
