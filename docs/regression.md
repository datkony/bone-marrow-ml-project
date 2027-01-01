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
