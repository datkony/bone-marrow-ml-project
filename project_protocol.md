# Giao thức thực nghiệm v2 — phân loại tế bào tủy xương

Áp dụng [đề cương cập nhật](Proposal_do_an_hoc_may_ban_cuoi_cung-2.md), §§4–6. Các bảng cũ dùng 34 lớp, random trên bảy donor với seed 30 và CV downstream là kết quả giao thức trước. Giữ riêng các bảng này. Kiểm tra manifest trước khi tái sử dụng bất kỳ mô hình hoặc kết quả nào.

## 1. Phạm vi

So sánh phân loại, phân cụm và hồi quy trên hai nhánh độc lập. Chỉ nhánh donor-held-out đo khả năng tổng quát hóa sang người hiến mới. Khóa thiết kế và lựa chọn của nhánh donor trước khi xem kết quả random vì random có cả tế bào từ donor test.

## 2. Quyết định đã khóa

| Nhánh | Train và đánh giá | Biểu diễn | CV |
|---|---|---|---|
| Donor | 7 train, 13272 validation, 28045 test cuối | Raw, PCA, latent totalVI | Chỉ encoder totalVI |
| Random | 9 donor, 3 tỷ lệ × 3 seed | Raw, PCA | Không |

## 3. Donor-held-out

| Tập | Donor | Trước lọc | Trong benchmark | Lớp quan sát |
|---|---|---:|---:|---:|
| Train | 10886, 11466, 12710, 15078, 16710, 18303, 19593 | 71.861 | 69.088 | 34 |
| Validation | 13272 (site4) | 7.365 | 6.827 | 34 |
| Test | 28045 (site3) | 11.035 | 10.481 | 33 |

Nguồn [metadata theo lớp và donor](results/eda/labels/tables/crosstab_cell_type_DonorID.csv). Kiểm tra các tập rời nhau theo donor và cell ID. Train và validation đủ 34 lớp. Test thiếu T reg. Chỉ dùng metadata để mô tả độ phủ sau khi khóa lớp.

## 4. Random cell split

Tỷ lệ train:validation 4:1, 7:3 và 6:4 tương ứng validation 20%, 30% và 40%. Mỗi tỷ lệ dùng chính xác 30, 42, 52. Lưu chín bộ ID, kết quả từng seed và mean ± SD theo tỷ lệ. Các seed mô tả độ nhạy với cách chia.

Lấy cả chín donor, kể cả 13272 và 28045. Phân loại dùng 86.396 tế bào trong benchmark, phân tầng theo cell_type. Kiểm tra giao ID bằng rỗng và độ lệch tỷ lệ lớp tối đa 0,005. K-Means chia không dùng nhãn, chọn k bằng Silhouette và kiểm tra độ ổn định ở k cuối với 30, 42, 52 trên cùng split. Fit lại mọi bước học từ dữ liệu trong từng train. Không chuyển tham số hoặc kết quả chọn từ random sang donor.

## 5. Đánh giá totalVI

- Dùng RNA/ADT counts hợp lệ trước lọc lớp. Khóa seed 30, thử n_latent = 16, 32, 64. Dùng cùng ba fold donor hiện có trên bảy donor train cho mọi cấu hình. Fit mới theo fold-train. Tính độ phủ lớp từ fold-train với m_f = 2 và kiểm tra thêm 3.
- Với mỗi cấu hình, dùng encoder fit trên bảy donor train để đánh giá riêng các fold tế bào của 13272. Quy ước ba fold không giao nhau, seed 30, mỗi tế bào xuất hiện đúng một lần. Không cập nhật encoder trên 13272. Khớp ID, thứ tự feature và kiểm tra hash tham số trước/sau inference.
- Báo cáo ELBO từng fold và trung bình riêng từng nhóm. Chọn ELBO trung bình cao nhất trên các fold đã đăng ký, ưu tiên chiều nhỏ hơn khi hòa trong sai số đã đo. Ghi reconstruction, hội tụ, thời gian, RAM/GPU và phiên bản. Không ghép latent từ các encoder khác nhau để huấn luyện downstream.
- Dùng encoder đã chọn fit trên cả bảy donor train cho downstream. Mỗi cấu hình downstream fit một lần trên train và đánh giá hold-out. Không dùng fold của encoder để tuning downstream.

## 6. Benchmark lớp

[Danh sách khóa](configs/benchmark_classes.csv) dùng cột keep_m5. Giữ lớp có mặt ở ít nhất 5/7 donor train, được 34/45 lớp và 69.088/71.861 tế bào. Nhóm ưu tiên độ phủ giữa các donor và khả năng so sánh với giữa kỳ. So với m=4, loại thêm 2.206 tế bào. Ngưỡng được khóa độc lập với số donor trong fold. Bảng §4 đề cương trình bày m=1…7. Khi yêu cầu 10, 25, 50 tế bào mỗi donor, còn 31, 28, 17 lớp. Không dùng hiệu quả hold-out để đổi ngưỡng.

## 7. Metric và báo cáo kết quả phân loại

### 7.1. Metric chính: Macro-F1

**Macro-F1 là metric chính** để so sánh classifier và chọn hyperparameter trên validation. Macro-F1 tính F1 cho từng lớp rồi lấy trung bình không trọng số, do đó mỗi lớp có trọng số ngang nhau, không để lớp phổ biến chi phối hoàn toàn kết quả.

Dùng cùng 34 nhãn cho cả hai nhánh và đặt `zero_division=0`.

### 7.2. Metric bổ sung bắt buộc

Báo cáo cùng Macro-F1:

- Accuracy;
- Weighted-F1;
- precision, recall và F1 theo từng lớp;
- số mẫu thực tế của từng lớp;
- confusion matrix, ưu tiên thêm phiên bản chuẩn hóa theo nhãn thật;
- coverage lớp và danh sách lớp vắng mặt;
- thời gian fit, thời gian predict và mức sử dụng bộ nhớ khi có thể đo nhất quán.

Định nghĩa coverage:

\[
 Coverage=\frac{|C_{observed}|}{|C_{train}|},
\]

trong đó `C_observed` là tập lớp xuất hiện ít nhất một lần trong nhãn thật của tập đang đánh giá. Báo cáo thêm `Macro-F1_observed` trên các lớp có mặt trong nhãn thật như metric bổ sung có điều kiện.

Nếu một lớp thuộc `C_train` nhưng không có mẫu thật trong hold-out, không được diễn giải F1 của lớp đó là hiệu năng đã được kiểm chứng. Phải đọc Macro-F1 toàn bộ nhãn cố định cùng coverage và Macro-F1 observed. Mẫu thuộc lớp ngoài `C_train` không nằm trong bài toán closed-set chính; thống kê riêng, không âm thầm gán vào một lớp đã học.

### 7.3. Chọn hyperparameter và tie-break

- Ưu tiên cấu hình có **Macro-F1 validation (trung bình ba seed theo từng tỷ lệ random, một điểm cho donor) cao nhất**.
- Coi chênh lệch Macro-F1 không quá `0.01` là tương đương về hiệu quả thực tiễn cho mục đích lựa chọn của đề tài.
- Nếu hòa, ưu tiên recall trung bình tốt hơn ở nhóm lớp có số mẫu train thấp hơn median.
- Nếu vẫn hòa, ưu tiên độ lệch chuẩn Macro-F1 qua ba seed nhỏ hơn cho nhánh random.
- Nếu vẫn hòa, ưu tiên thời gian predict và peak RAM thấp hơn.

Đây là quy tắc ra quyết định thực tiễn đã định trước, không phải kiểm định ý nghĩa thống kê. Không chọn mô hình chỉ dựa trên chênh lệch nhỏ tại một seed hoặc một fold.

Với Logistic và Linear SVM, nếu nghiệm ở biên lưới C, mở rộng một lần theo hướng tương ứng tới 0,01 hoặc 100.

### 7.4. Baseline và calibration

Chạy `DummyClassifier(strategy="most_frequent")` trên cùng split và tính các metric phân loại tương ứng. Nếu classifier chính không vượt baseline theo Macro-F1 trên cùng split, cần nêu rõ lợi ích dự đoán chưa được chứng minh.

Báo cáo Brier đa lớp, log-loss và reliability diagram 10 bin cho Softmax–Logistic trên hold-out.

`LinearSVC` cung cấp decision score qua `decision_function`, không trực tiếp cung cấp xác suất qua `predict_proba`. Không gọi decision score là xác suất và không so sánh calibration của decision score với xác suất Softmax như cùng một đại lượng.

### 7.5. Generalization gap

Để so sánh train và validation trên cùng tập lớp, đặt `C_observed_val` là các lớp có ít nhất một mẫu thật trong validation và tính:

\[
G_{F1,obs}=MacroF1_{train}(C_{observed}^{val})-MacroF1_{validation}(C_{observed}^{val}).
\]

Cảnh báo ở từng tỷ lệ random nếu gap ≥ 0,05 và validation thấp hơn train trong ít nhất 2/3 seed. Với donor, báo riêng gap trên 13272 và giới hạn của một donor validation.

## 8. Mô hình và biểu diễn trong phạm vi chính

### 8.1. Classifier

| Mô hình | Lưới tham số chính theo proposal |
|---|---|
| Decision Tree | `criterion`: `gini`, `entropy`; `max_depth`: `10`, `20`, `None`; `min_samples_leaf`: `5`, `20`; `class_weight`: `None`, `balanced` |
| Gaussian Naïve Bayes | `var_smoothing`: `1e-9`, `1e-8`, `1e-7` |
| Softmax–Logistic | Multinomial softmax, L2, `C`: `0.1`, `1`, `10`; `class_weight`: `None`, `balanced`; `solver="lbfgs"` |
| Linear SVM (`LinearSVC`) | `C`: `0.1`, `1`, `10`; `class_weight`: `None`, `balanced` |
| Baseline | `DummyClassifier(strategy="most_frequent")`, không tuning |

Các tham số ngoài lưới và giới hạn hội tụ phải được lưu trong YAML cùng phiên bản scikit-learn. Nếu gặp `ConvergenceWarning`, ghi lại cấu hình và thực hiện đúng một lần tăng `max_iter` gấp đôi với cùng split/seed/tolerance; nếu vẫn không hội tụ, đánh dấu cấu hình không hội tụ.

### 8.2. Biểu diễn đầu vào

Bốn classifier chính được đánh giá trên:

1. **Raw P features:** ma trận đặc trưng sau tiền xử lý, trước giảm chiều; cấu hình chính dự kiến gồm 2.000 HVG RNA và 134 ADT, tức `P=2.134` sau khi feature audit được xác nhận.
2. **PCA-90:** PCA chọn số thành phần theo ngưỡng explained variance 90%, fit chỉ trên train.
3. **totalVI latent (chỉ donor):** latent representation học từ RNA/ADT; dùng trung bình hậu nghiệm của latent variable làm tọa độ, tuân thủ quy trình inductive/frozen inference trong proposal.

Không coi totalVI là classifier. Không nhầm PCA-90 (nhánh phân loại/phân cụm) với PCA-1/3 (đối chứng giảm còn khoảng một phần ba số chiều trong nhánh hồi quy).

### 8.3. Nguyên tắc tiền xử lý chống leakage

Mọi phép biến đổi học tham số từ dữ liệu phải chỉ fit trên phần train tương ứng:

- HVG selection;
- scaling/standardization và các tham số chuẩn hóa;
- PCA và lựa chọn số chiều;
- totalVI và các tham số latent;
- mọi thống kê/biến đổi dùng trong feature selection;

Sau khi fit, áp dụng nguyên tham số lên fold-validation hoặc hold-out tương ứng. Không fit preprocessing trên toàn bộ dữ liệu rồi mới chia fold.

`cell_type` là nhãn đích, không phải predictor. `DonorID` và `Site` không được đưa vào predictor chính; chỉ dùng làm nhóm chia dữ liệu, audit và phân tích phân bố/dịch chuyển.


## 9. Tái lập

Seed tham chiếu donor là 30. Với random, random_state theo seed của split. Không chọn seed theo điểm số.

### Hồ sơ split và fold phải lưu

Mỗi split/fold phải có manifest bất biến, tối thiểu gồm:

- `protocol_version`, `config_id`, nhánh (`random_cell` hoặc `donor_heldout`);
- `split_id`, tỷ lệ, seed và tên splitter;
- danh sách cell ID của train/validation/test;
- donor ID xuất hiện ở mỗi phần;
- danh sách lớp, số mẫu/lớp và coverage;
- fold ID và donor groups (đối với donor CV);
- hash/checksum của manifest và dữ liệu đầu vào nếu có.

Không ghi đè manifest hoặc kết quả cũ. Nếu phải thay đổi split, lưu phiên bản mới, lý do và tác động vào decision register.

## 10. Hồi quy score

Chọn lớp có nhiều tế bào nhất trong train thuộc benchmark và có support theo §6. Kiểm tra lớp trong teacher.classes_. Nếu phương sai score train dưới 1e-8, xét lớp kế tiếp. Khóa cấu hình Softmax–Logistic trước khi fit một lần trên raw train cho mỗi split. Cùng teacher tạo xác suất lớp mục tiêu cho train (in-sample, có thể lạc quan) và hold-out. Không tạo OOF hoặc CV teacher/student.

So sánh Ridge và Random Forest với baseline trung bình train, dùng raw, PCA-1/3 và latent totalVI chỉ ở nhánh donor. Báo cáo MAE, RMSE, R², Pearson, Spearman và gap. Score đo khả năng mô phỏng teacher, không phải tín hiệu sinh học độc lập.

## 11. Điều kiện mở donor test và cổng nghiệm thu

Trong nhánh donor, donor test `28045` chỉ được mở khi tất cả nội dung sau đã được khóa và lưu phiên bản:

1. data audit, feature audit và donor–site–class audit;
2. danh sách lớp `C_train`, coverage và các quyết định class-support;
3. preprocessing, HVG, scaling, PCA/totalVI và số chiều;
4. splitter, fold manifest, seed và split manifest;
5. hyperparameter được chọn bằng validation và quy tắc tie-break;
6. mô hình cuối và baseline;
7. metric, cách tính coverage và cách báo cáo lớp vắng mặt.

Sau khi mở test, chỉ thực hiện đánh giá cuối theo cấu hình đã khóa. Không quay lại thay đổi protocol, benchmark, preprocessing, hyperparameter hoặc chọn mô hình dựa trên donor test. Nếu phát hiện lỗi kỹ thuật buộc phải sửa, phải lưu rõ lỗi, lần test đã mở, thay đổi và phân biệt kết quả trước/sau sửa; không được trình bày như đánh giá test độc lập mới.


- **G0** — Đối chiếu nhóm donor, tỷ lệ và seed ở §3–4. Chỉ totalVI có fold.
- **G1** — Đối chiếu đúng danh sách lớp với keep_m5, kiểm tra support theo từng train.
- **G2** — Kiểm tra ID fit, thứ tự feature, hash encoder và nguồn target teacher.
- **G3** — Lưu lựa chọn theo validation, tiêu chí hòa và hạn chế khi dùng cùng validation để chọn và báo cáo.
- **G4 — Test lock:** donor test của nhánh donor chỉ được mở sau khi toàn bộ cấu hình được đóng băng.
- **G5 — Reproducibility:** chạy lại được từ config/manifest; lưu package versions, logs, output artifacts và reviewer check.

Một hạng mục chỉ được đánh dấu hoàn thành khi có artifact/commit, người thực hiện đã kiểm tra và ít nhất một thành viên khác rà soát. Hạng mục chưa chạy hoặc chưa có bằng chứng phải được ghi là pending, không trình bày như kết quả đã nghiệm thu.


## 12. Giai đoạn 0–4: phân công và cổng nghiệm thu (§8.4)

| GĐ | Đạt (thực hiện lại) | Thành viên khác (báo để thực hiện lại) |
|---|---|---|
| 0 | `project_protocol.md` v2.0 (hai nhánh độc lập, 3 seed, chỉ totalVI CV, chỉ số chính) | Yến: audit AnnData/`data_audit_notes.md`; Trang: repo/hướng dẫn/Colab |
| 1 | Bảng ngưỡng $m=1..7$ train-only + từng fold; khóa `m_final`, `C_train`; cấu hình/mã/kết quả `splits` cho 9 split random | Yến: Bảng 2a donor–site–class; Trang: HVG sensitivity, pipeline tiền xử lý; Cả nhóm: pilot 10%/25% + DT–K-NN |
| 2 | Pipeline đánh giá chung; bốn classifier + Dummy; multinomial API; chọn siêu tham số trên validation của từng nhánh, không CV | Yến: totalVI donor CV + cell-fold trong `13272`, tiêu chí ELBO; Trang: EVR/PCA, DT & GaussianNB |
| 3 | Rà soát EVR, công thức metric, không dùng nhãn fit/chọn cụm, kiểm soát rò rỉ | Trang: trực quan hóa, K-Means trên raw/PCA/totalVI; Yến: latent totalVI PCA-EVR/trực quan hóa |
| 4 | Phần bài toán/lý thuyết Softmax–Logistic & Linear SVM/thiết kế split/chỉ số/baseline; tích hợp mã bốn classifier + config + lệnh chạy | Trang: `HUONG_DAN.txt`, hình/bảng, LaTeX & slide; Yến: kiểm tra notebook totalVI; Cả nhóm: môi trường sạch, review chéo |

Cổng nghiệm thu G0–G4 theo §8.4 dòng 422: không khóa split khi Bảng 2a/audit 36 feature trùng/fold coverage chưa đủ; không khóa tiền xử lý khi chưa có sensitivity; không khóa PCA/totalVI khi chưa có log hội tụ, ELBO fold-validation, reconstruction score, frozen inference và state hash; không khóa $k$ khi chưa có elbow + ba internal metrics + stability; không khóa classifier khi chưa chọn trên validation của nhánh tương ứng và không điều chỉnh theo donor test. Một nhiệm vụ chỉ hoàn thành khi có artifact/commit, người thực hiện kiểm tra và ít nhất một thành viên khác rà soát.

## 13. Giai đoạn 5–7 và lệnh chạy

- `configs/splits.yaml` khóa `random_seeds: [30, 42, 52]`; `src/data/splits.py` tạo 9 cột random trên toàn bộ 9 donor, không CV.
- `python -m src.main --stage splits` → `results/splits/`; `python -m src.main --stage classification` → `results/classification/` (mỗi seed lưu riêng ngay sau khi xong).
- `run.bat` / `run.bat pipeline splits classification` trên Windows; dữ liệu & embedding totalVI tải theo `HUONG_DAN.txt` / `HUONG_DAN_NOTEBOOK.txt` / `README.md`.
- Không đưa dữ liệu gốc, checkpoint, embedding lớn hay cache vào Git/gói nộp; mỗi lần chạy lưu `results/runs/<thời điểm>/run.yaml` (cấu hình, phiên bản, git commit).
