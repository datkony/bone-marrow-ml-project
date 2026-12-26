# PROJECT PROTOCOL — THIẾT KẾ CHIA DỮ LIỆU VÀ ĐÁNH GIÁ (v2.0)

**Đề tài:** So sánh các phương pháp học máy cổ điển trong phân loại tế bào tủy xương từ dữ liệu RNA và protein đơn bào  
**Phiên bản:** 2.0 (thay thế v1.0 ngày 27-11-2026)  
**Ngày khóa phiên bản:** 25-12-2026  
**Người chịu trách nhiệm:** Nguyễn Hoàng Đạt  
**Nguồn gốc duy nhất:** `Proposal_do_an_hoc_may_ban_cuoi_cung.md` (bản cuối cùng). Mọi quy tắc của v1.0 xung đột với bản cuối cùng đều bị bãi bỏ.

> v1.0 lệch đề cương cuối cùng ở bốn điểm căn bản: (1) random split chỉ lấy 7 donor train, trong khi đề cương yêu cầu **toàn bộ 9 donor**; (2) random classification dùng `StratifiedKFold(3)`, trong khi đề cương **cấm CV cho mọi mô hình ngoài totalVI**; (3) khóa `m=q_max+2` cứng, trong khi đề cương yêu cầu chọn `m_final` từ bảng thống kê train-only `m=1..7`; (4) hồi quy dùng nested OOF teacher, trong khi đề cương khóa teacher fit một lần trên training partition, target train là in-sample. v2.0 sửa toàn bộ các điểm này.

---

## 1. Hai nhánh độc lập

| Nhánh | Phạm vi tế bào | Chia train:validation | Seed | Cross-validation |
|---|---|---|---|---|
| **Donor-held-out** | `in_scope` = nhãn thuộc $C_{train}$ | 7 donor train / donor validation `13272` / donor test `28045` (7/1/1) | 30 (donor-test chỉ mở sau khi khóa) | **Chỉ totalVI** có donor CV 3 fold trên 7 donor train + cell-fold trong `13272` |
| **Random cell split** | **Toàn bộ 9 donor**, $C_{train}$, phân tầng theo `cell_type` | `4:1`, `7:3`, `6:4` (80:20, 70:30, 60:40) | **Đúng 3 seed cố định: 30, 42, 52** | **Không CV cho bất kỳ mô hình nào** |

Hai nhánh báo cáo riêng, không gộp thành các lần lặp tương đương. Donor test `28045` chỉ được dùng trong nhánh donor-held-out sau khi khóa toàn bộ cấu hình; không dùng nhãn `13272`/`28045` để chọn ngưỡng lớp hay đặc trưng, nhưng tế bào của hai donor này **được phép** xuất hiện trong random train/validation.

**Quy tắc lưu kết quả theo seed (Task 2, §6 dòng 190):** các seed chạy tuần tự; ngay sau khi một seed hoàn tất phải lưu đủ metric, dự đoán/artefact cần thiết và log của seed đó trước khi chuyển sang seed kế tiếp, vì thời gian chạy có thể kéo dài hàng giờ. Không ghi đè kết quả cũ.

## 2. Benchmark lớp train-only (§4)

1. Từ nhãn **7 donor train** lập bảng đầy đủ cho $m=1,\dots,7$: số lớp giữ, số tế bào giữ, tỷ lệ tế bào giữ, danh sách lớp giữ/bị loại; kèm độ nhạy ngưỡng số tế bào tối thiểu 10 / 25 / 50 tế bào/lớp/donor.
2. Trong từng donor CV fold của totalVI, lập bảng tương ứng **chỉ từ donor fold-train** ($m_f=2$ chính, sensitivity $m_f=3,\dots,7$ khi số donor fold-train cho phép); tuyệt đối không dùng nhãn fold-validation để chọn tập lớp.
3. Chọn $m_{\text{final}}$ chỉ từ bảng thống kê train-only (ưu tiên ngưỡng thấp nhất loại bỏ lớp độ phủ quá hạn chế mà không mất tỷ lệ lớn lớp/tế bào); **không mặc định** $m=q_{\max}+2$ (chỉ báo cáo như mốc tham chiếu) và **không** dùng Macro-F1 validation/test để chọn ngưỡng. Khóa $C_{train}=\{c:N_{d,c}\ge m_{\text{final}}\}$ và không đổi theo kết quả mô hình.
4. Báo cáo $|C_{train}|$, số tế bào benchmark, số tế bào/lớp ở từng tập, danh sách lớp vắng mặt và lớp bị loại khỏi 45 lớp ban đầu; không giữ cứng con số 33 lớp / 85.787 tế bào.

## 3. Chống rò rỉ dữ liệu (§5.1, §5.3, §6)

- Mọi bước học tham số từ dữ liệu (HVG `seurat_v3` trên counts, RNA normalize/log1p, ADT CLR, z-score, trọng số khối A/B, PCA và số chiều, totalVI, bộ phân loại, bộ hồi quy) chỉ fit trên phần train tương ứng của split đang chạy rồi áp dụng nguyên tham số cho validation/test.
- `cell_type` là nhãn đích; `DonorID` và `Site` **không** dùng làm predictor chính, chỉ dùng để chia nhóm, audit và phân tích dịch chuyển phân bố.
- Không dùng CV cho classifier, regressor, PCA, K-Means; không dùng random validation hay donor test để tuning ngoài quy tắc đã đăng ký cho nhánh tương ứng (§5.3: chọn trên validation của nhánh đó).

## 4. Bộ mô hình, biểu diễn và lựa chọn siêu tham số (§5.3, §6)

**Bốn classifier chính + baseline:** Decision Tree, Gaussian NB, Softmax–Logistic (`LogisticRegression` multinomial, L2, `lbfgs`), Linear SVM (`LinearSVC`); `DummyClassifier(strategy="most_frequent")` là baseline không tính là classifier chính. Không triển khai K-NN, MLP, SVM-RBF trong thực nghiệm chính.

**Biểu diễn:** raw $P=2.134$ (2.000 HVG + 134 ADT, cấu hình A), PCA-90 (trọng số khối B, fit trên train), totalVI latent (`n_latent` đã khóa theo ELBO fold-validation). Latent totalVI **chỉ** dùng ở nhánh donor-held-out; totalVI không được triển khai trong nhánh random dưới bất kỳ hình thức nào.

**Chọn siêu tham số (không CV):** đánh giá lưới trên validation của nhánh tương ứng (donor validation `13272` cho nhánh donor; random validation của từng tỷ lệ–seed cho nhánh random):
1. Ưu tiên Macro-F1 validation cao nhất; chênh lệch $\le 0{,}01$ coi là hòa về hiệu quả thực tiễn.
2. Nếu hòa → recall trung bình của nhóm lớp có số mẫu train thấp hơn median.
3. Nếu vẫn hòa → SD Macro-F1 qua 3 seed random (nhánh random); nhánh donor công bố giới hạn chỉ một donor validation.
4. Nếu vẫn hòa → thời gian predict, rồi peak RAM thấp hơn.

Với Logistic và Linear SVM, lưới $C=\{0{,}1;1;10\}$; nếu nghiệm ở biên `0.1` hoặc `10`, mở rộng **đúng một lần** theo hướng biên tới `0.01` hoặc `100` trên cùng validation; nếu vẫn ở biên, ghi giới hạn tìm kiếm. `ConvergenceWarning` → nhân đôi `max_iter` đúng một lần; vẫn không hội tụ thì đánh dấu không hợp lệ. Phiên bản scikit-learn 1.8.0 đã bỏ tham số `multi_class` của `LogisticRegression` và chuyển `LinearSVC` sang `sklearn.svm`: hành vi mặc định với `solver="lbfgs"` là multinomial, được kiểm chứng bằng `predict_proba` có tổng mỗi mẫu bằng 1; signature/phiên bản lưu trong log lần chạy.

## 5. Chỉ số chính, phụ và cờ overfitting (§6)

- **Chỉ số chính:** Macro-F1 trên danh sách nhãn cố định $C_{train}$ với `labels=C_train`, `zero_division=0`.
- **Bổ sung:** Accuracy, Weighted-F1, precision/recall/F1/support từng lớp, confusion matrix chuẩn hóa theo nhãn thật, `Macro-F1_observed` trên các lớp có mặt trong nhãn thật, `Coverage=|C_observed|/|C_train|` và danh sách lớp vắng mặt, thời gian fit/predict, peak RAM.
- **Generalization gap:** $G_{F1,obs}=\text{MacroF1}_{train}(C^{val}_{observed})-\text{MacroF1}_{val}(C^{val}_{observed})$; ngưỡng cảnh báo $0{,}05$. Gắn cờ overfitting khi gap $\ge 0{,}05$ **và** validation thấp hơn train cùng chiều ở **tối thiểu 2 trong 3 seed random** (mỗi tỷ lệ / biểu diễn / mô hình). Nhánh donor chỉ báo cáo gap của `13272` như kết quả đơn lẻ. Báo cáo mean ± SD qua 3 seed ở nhánh random; không coi đó là kiểm định thống kê.
- **Calibration Softmax:** Brier đa lớp, log-loss và reliability one-vs-rest 10 bin đều trên [0, 1] (train và hold-out); chỉ đánh giá, không fit calibrator. `LinearSVC` trả decision score, không gọi là xác suất và không so calibration như cùng một đại lượng.
- **Distribution shift (§6):** TVD giữa vector tỷ lệ lớp, PSI trên đặc trưng chuẩn hóa (10 bin theo phân vị train, sensitivity 5/10/20), learning curve cho mô hình tốt nhất trên random split; các chỉ số này là mô tả, không chứng minh nguyên nhân.

## 6. Nhánh hồi quy từ xác suất teacher (§6, Giai đoạn 6)

Chọn Softmax–Logistic làm teacher. Preflight class-support **chỉ trên training partition** của từng split: trong $C_{train}$, chọn lớp $c^*$ có số mẫu train lớn nhất (nếu phương sai teacher score in-sample $<10^{-8}$ thì chuyển sang lớp kế tiếp). Fit teacher **một lần** trên toàn bộ training partition của split; target train = xác suất in-sample do teacher đó tạo ra (không gọi là OOF), target validation/test do cùng teacher tạo ra. Không CV teacher/student, không nested OOF. Hai regressor: Ridge Regression và RandomForestRegressor trên raw, PCA-1/3 ($d=\lfloor P/3\rfloor=711$ khi $P=2134$; so sánh PCA scores có/không `StandardScaler` fit trên train) và latent totalVI (chỉ donor-held-out, đối chứng bổ sung); baseline hằng số $\bar y_{train}$. Báo cáo MAE, RMSE, $R^2$, Pearson, Spearman; random split 3 seed trên toàn bộ 9 donor, donor split 7/1/1.

## 7. Giai đoạn 0–4: phân công và cổng nghiệm thu (§8.4)

| GĐ | Đạt (thực hiện lại) | Thành viên khác (báo để thực hiện lại) |
|---|---|---|
| 0 | `project_protocol.md` v2.0 (hai nhánh độc lập, 3 seed, chỉ totalVI CV, chỉ số chính) | Yến: audit AnnData/`data_audit_notes.md`; Trang: repo/hướng dẫn/Colab |
| 1 | Bảng ngưỡng $m=1..7$ train-only + từng fold; khóa `m_final`, `C_train`; cấu hình/mã/kết quả `splits` cho 9 split random | Yến: Bảng 2a donor–site–class; Trang: HVG sensitivity, pipeline tiền xử lý; Cả nhóm: pilot 10%/25% + DT–K-NN |
| 2 | Pipeline đánh giá chung; bốn classifier + Dummy; multinomial API; chọn siêu tham số trên validation của từng nhánh, không CV | Yến: totalVI donor CV + cell-fold trong `13272`, tiêu chí ELBO; Trang: EVR/PCA, DT & GaussianNB |
| 3 | Rà soát EVR, công thức metric, không dùng nhãn fit/chọn cụm, kiểm soát rò rỉ | Trang: trực quan hóa, K-Means trên raw/PCA/totalVI; Yến: latent totalVI PCA-EVR/trực quan hóa |
| 4 | Phần bài toán/lý thuyết Softmax–Logistic & Linear SVM/thiết kế split/chỉ số/baseline; tích hợp mã bốn classifier + config + lệnh chạy | Trang: `HUONG_DAN.txt`, hình/bảng, LaTeX & slide; Yến: kiểm tra notebook totalVI; Cả nhóm: môi trường sạch, review chéo |

Cổng nghiệm thu G0–G4 theo §8.4 dòng 422: không khóa split khi Bảng 2a/audit 36 feature trùng/fold coverage chưa đủ; không khóa tiền xử lý khi chưa có sensitivity; không khóa PCA/totalVI khi chưa có log hội tụ, ELBO fold-validation, reconstruction score, frozen inference và state hash; không khóa $k$ khi chưa có elbow + ba internal metrics + stability; không khóa classifier khi chưa chọn trên validation của nhánh tương ứng và không điều chỉnh theo donor test. Một nhiệm vụ chỉ hoàn thành khi có artifact/commit, người thực hiện kiểm tra và ít nhất một thành viên khác rà soát.

## 8. Giai đoạn 5–7 và lệnh chạy

- `configs/splits.yaml` khóa `random_seeds: [30, 42, 52]`; `src/data/splits.py` tạo 9 cột random trên toàn bộ 9 donor, không CV.
- `python -m src.main --stage splits` → `results/splits/`; `python -m src.main --stage classification` → `results/classification/` (mỗi seed lưu riêng ngay sau khi xong).
- `run.bat` / `run.bat pipeline splits classification` trên Windows; dữ liệu & embedding totalVI tải theo `HUONG_DAN.txt` / `HUONG_DAN_NOTEBOOK.txt` / `README.md`.
- Không đưa dữ liệu gốc, checkpoint, embedding lớn hay cache vào Git/gói nộp; mỗi lần chạy lưu `results/runs/<thời điểm>/run.yaml` (cấu hình, phiên bản, git commit).
