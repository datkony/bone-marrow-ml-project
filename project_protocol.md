# PROJECT PROTOCOL — THIẾT KẾ CHIA DỮ LIỆU VÀ ĐÁNH GIÁ

**Đề tài:** So sánh các phương pháp học máy cổ điển trong phân loại tế bào tủy xương từ dữ liệu RNA và protein đơn bào  
**Phiên bản:** 1.0  
**Ngày khóa phiên bản:** 27-11-2026  
**Trạng thái:** Protocol đã chốt các quyết định chia dữ liệu, cross-validation, metric và seed; các bước audit dữ liệu và chạy thực nghiệm vẫn phải được thực hiện, không được xem là kết quả đã có.

> Tài liệu này chuyển các quy tắc thực nghiệm liên quan đến chia dữ liệu và đánh giá trong proposal cuối cùng thành quy trình triển khai thống nhất. Hai quyết định được xác nhận bổ sung là: (1) random split phân tầng theo `cell_type`; và (2) cross-validation bên trong tập train của random classification dùng `StratifiedKFold`, 3 folds. Đây là protocol tiền đăng ký, không phải báo cáo kết quả thực nghiệm.

---

## 1. Mục tiêu và phạm vi

Protocol này quy định:

1. donor nào được dùng cho train, validation và test;
2. cách tạo random cell split theo ba tỷ lệ train:validation 4:1, 7:3 và 6:4;
3. cách thực hiện cross-validation bên trong tập train của random split và donor split;
4. quy tắc xác định tập lớp benchmark mà không sử dụng nhãn donor validation/test;
5. metric chính, metric bổ sung và quy tắc chọn mô hình;
6. seed, quy tắc chống rò rỉ dữ liệu, lưu manifest và điều kiện mở donor test.

Bài toán chính là **phân loại đa lớp có giám sát**. Các mô hình phân loại chính gồm Decision Tree, Gaussian Naïve Bayes, Softmax–Logistic và Linear SVM (`LinearSVC`). `DummyClassifier(strategy="most_frequent")` là baseline đối chứng, không tính là classifier chính.

Protocol có hai loại đánh giá với mục đích khác nhau:

- **Random cell split:** đánh giá dự đoán tế bào khi donor có thể xuất hiện ở cả train và validation. Đây không phải phép đo tổng quát hóa sang donor chưa thấy.
- **Donor-held-out split:** đánh giá khả năng chuyển sang donor không xuất hiện trong train; đây là giao thức chính để xem xét donor generalization.

Không gộp hai loại kết quả thành các lần lặp tương đương trong cùng một thống kê tổng hợp.

## 2. Các quyết định đã khóa

| Hạng mục | Quyết định chính thức |
|---|---|
| Donor partition | 7 donor train / 1 donor validation / 1 donor test |
| Donor train | `10886`, `11466`, `12710`, `15078`, `16710`, `18303`, `19593` |
| Donor validation | `13272` |
| Donor test | `28045` |
| Random split | Chỉ lấy tế bào từ 7 donor train; không lấy tế bào từ `13272` hoặc `28045` |
| Random train:validation | `4:1`, `7:3`, `6:4` tương ứng 80:20, 70:30, 60:40 |
| Stratification của random split | Phân tầng ở mức tế bào theo `cell_type` |
| CV trong random classification | `StratifiedKFold`, 3 folds, phân tầng theo `cell_type` |
| CV trong donor classification | Ưu tiên `StratifiedGroupKFold`, 3 folds, nhóm theo `DonorID`; fallback `GroupKFold` nếu không khả thi |
| Metric phân loại chính | Macro-F1 |
| Seed chính | `30` |
| Seed độ nhạy | `42`, `52` |
| Benchmark lớp | Chỉ xác định từ bảy donor train; không dùng nhãn donor `13272` hoặc `28045` |

## 3. Phân chia donor-held-out 7/1/1

### 3.1. Phân chia cố định

| Tập | Donor ID | Số tế bào ban đầu theo proposal (trước khi lọc benchmark) |
|---|---|---:|
| Train | `10886`, `11466`, `12710`, `15078`, `16710`, `18303`, `19593` | 68.539 |
| Validation | `13272` | 6.767 |
| Test | `28045` | 10.481 |

Các số lượng trong bảng là số tế bào trước khi lọc theo benchmark lớp. Sau khi khóa tập lớp, phải tính lại số tế bào và số mẫu từng lớp thực tế trong mỗi tập. Không được coi các số ban đầu là số lượng cuối cùng của benchmark.

### 3.2. Quy tắc sử dụng

- Chỉ bảy donor train được dùng để fit mô hình, fit preprocessing/representation và thực hiện CV.
- Donor `13272` là donor validation, được dùng để đánh giá và chọn cấu hình cuối theo protocol.
- Donor `28045` là donor test cuối cùng. Không dùng donor này để chọn feature, chọn lớp, chọn hyperparameter, chọn số chiều, hiệu chỉnh xác suất hay đưa ra bất kỳ quyết định thiết kế nào.
- Không donor nào được xuất hiện ở nhiều hơn một tập trong donor-held-out split.
- Trước khi khóa split, phải hoàn thành bảng audit donor–site–class cho cả 9 donor: `Site`, số tế bào, số lớp quan sát và phân bố các lớp chính. Lý do sử dụng `13272` làm validation và `28045` làm test phải dựa trên thông tin có trước huấn luyện, không dựa trên điểm mô hình.
- Vì chỉ có một donor validation và một donor test, kết quả donor test là kết quả trên donor `28045` cụ thể; không diễn giải số tế bào trong donor này như số quan sát donor độc lập hoặc như ước lượng ổn định cho toàn bộ quần thể donor mới.

## 4. Random cell split — classification

### 4.1. Phạm vi dữ liệu được phép

Mỗi random split chỉ được tạo từ các tế bào thỏa mãn đồng thời:

1. `DonorID` thuộc đúng bảy donor train: `10886`, `11466`, `12710`, `15078`, `16710`, `18303`, `19593`;
2. `cell_type` thuộc benchmark lớp `C_train` đã được khóa bằng quy tắc train-only tại Mục 6;
3. dữ liệu đầu vào vượt qua các kiểm tra chất lượng đã định trước.

**Tuyệt đối không đưa bất kỳ tế bào nào từ donor `13272` hoặc `28045` vào random train hoặc random validation.** Quy tắc bảo vệ này áp dụng cho cả ba tỷ lệ, cả ba seed, tất cả classifier và mọi bước tiền xử lý/representation của nhánh random.

### 4.2. Tỷ lệ và seed

| Tên cấu hình | Train | Validation | `test_size` tương ứng |
|---|---:|---:|---:|
| `RATIO_4_1` | 80% | 20% | `0.20` |
| `RATIO_7_3` | 70% | 30% | `0.30` |
| `RATIO_6_4` | 60% | 40% | `0.40` |

Mỗi tỷ lệ được chạy với ba seed cố định:

- **Seed chính:** `30`.
- **Seed độ nhạy:** `42` và `52`.

Tổng cộng có 9 cấu hình random split cho mỗi nhánh thực nghiệm (3 tỷ lệ × 3 seed). Seed `30` là cấu hình tham chiếu; không được chọn seed vì cho điểm tốt hơn.

### 4.3. Phương pháp chia và phân tầng

Dùng random split ở **mức tế bào**, phân tầng theo `cell_type` trong `C_train`. Trong triển khai scikit-learn, có thể dùng `train_test_split` với:

- `stratify=y`, trong đó `y` là `cell_type`;
- `test_size` lần lượt là `0.20`, `0.30`, `0.40`;
- `random_state` lần lượt là `30`, `42`, `52`.

Mỗi cặp tỷ lệ–seed được tạo thành một split riêng, độc lập; không giả định các tập validation của ba tỷ lệ là tập con lồng nhau. Vì vậy, khi so sánh giữa các tỷ lệ, cần ghi nhận rằng thành phần tế bào validation có thể khác nhau.

Trước khi chia, phải kiểm tra số tế bào của từng lớp và tính khả thi của stratification ở cả hai phía. Nếu thuật toán không thể tạo split phân tầng hợp lệ do lớp quá ít mẫu hoặc do kích thước partition, phải dừng cấu hình đó, lưu lỗi/preflight và báo cáo rõ. Không tự động bỏ lớp, gộp lớp, đổi seed liên tục hoặc lựa chọn split dựa trên kết quả mô hình để làm cho cấu hình chạy được. Mọi thay đổi protocol (nếu thật sự cần) phải được ghi vào decision register trước khi xem metric hold-out.

### 4.4. Diễn giải random split

Do mỗi donor train có thể đóng góp tế bào vào cả random train và random validation, kết quả nhánh này đo hiệu quả dự đoán tế bào trong bối cảnh đã có thể quan sát cùng donor ở train. Không gọi kết quả này là donor-independent/generalization to unseen donors. Không sử dụng random validation để mở donor test hoặc thay đổi kết luận dựa trên donor test.

## 5. Cross-validation và quy trình chọn mô hình

### 5.1. Random classification: StratifiedKFold 3 folds

Với **từng** random split (mỗi tỷ lệ và mỗi seed), chỉ lấy phần random train của split đó để thực hiện CV:

- Splitter: `StratifiedKFold`.
- Số fold: `n_splits=3`.
- Phân tầng: `cell_type`.
- Để tái lập: dùng `shuffle=True` và `random_state` bằng seed của random split tương ứng (`30`, `42` hoặc `52`).
- Đơn vị chia: tế bào; **không nhóm theo `DonorID`** trong CV này.

Vì đây là cell-level CV, cùng một donor có thể có tế bào ở cả fold-train và fold-validation. Đây là lựa chọn có chủ đích, nhất quán với mục tiêu của random cell split; nó không thay thế group CV của donor protocol.

CV được dùng để chọn hyperparameter. Random validation bên ngoài CV chỉ được dùng để đánh giá hold-out sau khi đã khóa cấu hình được chọn từ CV; không dùng random validation để tìm hyperparameter.

Trong mỗi fold, mọi bước học từ dữ liệu phải được fit lại chỉ trên fold-train, bao gồm chọn HVG, scaler, PCA, totalVI, chọn số chiều và classifier. Áp dụng nguyên các tham số đã fit đó lên fold-validation. Sau khi chọn hyperparameter, fit lại pipeline và classifier từ đầu trên toàn bộ random train, rồi đánh giá đúng một lần trên random validation của split tương ứng.

Nếu một lớp trong `C_train` không có đủ mẫu để tạo ba fold phân tầng hợp lệ, phải ghi rõ cấu hình không đáp ứng preflight; không âm thầm thay bằng CV không phân tầng hoặc bỏ lớp khỏi metric.

### 5.2. Donor classification: StratifiedGroupKFold 3 folds

CV donor được thực hiện **chỉ trên bảy donor train**. Ưu tiên:

- Splitter: `StratifiedGroupKFold`.
- `n_splits=3`.
- `groups=DonorID` để donor không giao nhau giữa fold-train và fold-validation.
- Cố gắng giữ phân bố lớp cân bằng nhất có thể trong giới hạn donor grouping; không giả định cân bằng tuyệt đối.

Nếu cấu trúc lớp–donor khiến `StratifiedGroupKFold` không tạo được fold khả thi, fallback sang `GroupKFold` 3 folds. Khi fallback, phải ghi lý do, phiên bản scikit-learn, fold manifest, các lớp thiếu và coverage; không được trình bày các fold đó như thể đã phân tầng thành công.

CV donor dùng để chọn hyperparameter bên trong bảy donor train. Donor `13272` chỉ dùng để chọn/đánh giá cấu hình cuối theo thiết kế donor-held-out. Donor `28045` chỉ được mở sau khi khóa toàn bộ pipeline, benchmark, hyperparameter và mô hình cuối.

### 5.3. Khác biệt bắt buộc giữa hai loại CV

| Nhánh | Splitter | Đơn vị chia | Có donor overlap giữa hai phía fold? | Mục tiêu đánh giá |
|---|---|---|---|---|
| Random cell split | `StratifiedKFold(3)` | Tế bào, stratify `cell_type` | Có thể có | Cell-level prediction khi donor có thể đã xuất hiện trong train |
| Donor-held-out | `StratifiedGroupKFold(3)`; fallback `GroupKFold(3)` | Nhóm donor (`DonorID`) | Không | Tổng quát hóa sang donor chưa thấy |

Không dùng `StratifiedKFold` cho donor protocol vì điều đó có thể để tế bào cùng donor xuất hiện ở hai phía fold. Không dùng `StratifiedGroupKFold` thay cho random CV đã được xác nhận, vì hai splitter trả lời hai câu hỏi đánh giá khác nhau.

## 6. Quy tắc xác định benchmark lớp và chống rò rỉ nhãn

### 6.1. Quy tắc trong từng fold donor CV

Với mỗi lớp `c` và fold `f`, tính số donor trong **fold-train** có ít nhất một tế bào thuộc lớp đó, ký hiệu `N_d,c^(f)`. Chỉ sử dụng donor và nhãn thuộc fold-train để xác định:

- `N_d,c^(f)`;
- ngưỡng hỗ trợ `m_f`;
- tập lớp `C_train^(f)` được dùng để fit/đánh giá fold.

Quy tắc chính là `m_f = 2`: lớp phải xuất hiện ở ít nhất hai donor của fold-train. Đây là điều kiện hỗ trợ tối thiểu, không phải bằng chứng rằng hai donor đã đại diện đầy đủ cho biến thiên sinh học.

Nếu lớp không đủ hai donor trong fold-train, lớp đó không thuộc `C_train^(f)`. Phải báo cáo số lớp, số tế bào, danh sách lớp bị loại/thiếu và coverage của fold-validation. Không sử dụng nhãn fold-validation để quyết định `C_train^(f)`.

Thực hiện sensitivity analysis với `m_f = 3` khi cấu trúc fold cho phép. So sánh số lớp, số tế bào, coverage và Macro-F1 trên giao các lớp có mặt trong cả hai cấu hình. Coi kết luận nhạy với ngưỡng donor nếu xảy ra ít nhất một điều kiện đã định trong proposal:

1. coverage lớp giảm ít nhất 10 điểm phần trăm; hoặc
2. Macro-F1 trên giao lớp thay đổi tuyệt đối ít nhất `0.01` ở tối thiểu hai phần ba fold; hoặc
3. recall của nhóm lớp ít mẫu thay đổi ít nhất `0.02` ở tối thiểu hai phần ba fold.

Nếu có điều kiện nhạy, trình bày song song `m_f=2` và `m_f=3`, đồng thời giới hạn kết luận ở các lớp có coverage đủ. Các ngưỡng trên là tiêu chí vận hành đã đăng ký trước, không phải định luật thống kê.

### 6.2. Khóa benchmark cuối cùng trên toàn bộ bảy donor train

Sau khi hoàn tất CV và khóa quy trình chọn hyperparameter, mới xác định benchmark cuối cùng trên toàn bộ bảy donor train.

Gọi:

- `N_d,c`: số donor trong bảy donor train có ít nhất một tế bào thuộc lớp `c`;
- `q_max`: số donor-validation lớn nhất ở một fold donor CV đã tạo.

Áp dụng:

\[
 m = q_{max}+2, \qquad C_{train}=\{c:N_{d,c}\ge m\}.
\]

Với 7 donor và 3 folds, `q_max` dự kiến không vượt quá 3, nên `m` dự kiến là 5; **giá trị chính thức phải được tính từ fold manifest thực tế**, không mặc định điền 5 trước khi tạo fold.

Quy tắc này chỉ được sử dụng để khóa benchmark cuối cùng từ toàn bộ bảy donor train. Không sử dụng công thức trên để tạo `C_train^(f)` khi chấm điểm CV của từng fold, vì như vậy nhãn fold-validation sẽ tham gia quyết định tập lớp của fold đó.

Ngoài ngưỡng donor, báo cáo số tế bào mỗi lớp trong fold-train và độ nhạy với ngưỡng tối thiểu 10, 25 và 50 tế bào/lớp/fold-train nếu dữ liệu cho phép. Không chọn `m` theo Macro-F1 của validation hoặc test. Sau khi `C_train` được khóa, không thay đổi danh sách lớp theo kết quả mô hình.

### 6.3. Áp dụng tập lớp trong random split

Nhánh random classification sử dụng cùng benchmark `C_train` đã được xác định chỉ từ bảy donor train. Các random split và random CV không được đọc nhãn donor `13272` hoặc `28045` để sửa danh sách lớp. Trong các fold random, báo cáo các lớp không quan sát được nếu có; không âm thầm thay đổi `C_train` theo kết quả fold.

### 6.4. Công bố quy mô benchmark

Sau khi khóa `C_train`, phải tính lại và báo cáo:

- số lớp `|C_train|`;
- tổng số tế bào của benchmark;
- số tế bào/lớp ở train, validation và test;
- các lớp không xuất hiện trong validation/test;
- số lớp bị loại khỏi 45 lớp ban đầu và danh sách tên cụ thể.

Không sử dụng mặc định con số 33 lớp, 85.787 tế bào hoặc 12 lớp bị loại trong thống kê cũ nếu phép lọc train-only thực tế không cho ra đúng các giá trị này.

## 7. Metric và báo cáo kết quả phân loại

### 7.1. Metric chính: Macro-F1

**Macro-F1 là metric chính** để so sánh classifier và chọn hyperparameter trong CV. Macro-F1 tính F1 cho từng lớp rồi lấy trung bình không trọng số, do đó mỗi lớp có trọng số ngang nhau, không để lớp phổ biến chi phối hoàn toàn kết quả.

Đối với random split, sử dụng danh sách nhãn cố định `C_train` khi tính Macro-F1. Đối với donor CV, mỗi fold sử dụng danh sách nhãn `C_train^(f)` được xác định riêng từ fold-train theo Mục 6.1.

Khi tính bằng scikit-learn, phải truyền danh sách nhãn cố định tương ứng và `zero_division=0`. Ghi rõ danh sách nhãn được tính điểm trong từng metric.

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

- Ưu tiên cấu hình có **Macro-F1 trung bình CV cao nhất**.
- Coi chênh lệch Macro-F1 không quá `0.01` là tương đương về hiệu quả thực tiễn cho mục đích lựa chọn của đề tài.
- Nếu hòa, ưu tiên recall trung bình tốt hơn ở nhóm lớp có số mẫu train thấp hơn median.
- Nếu vẫn hòa, ưu tiên độ lệch chuẩn Macro-F1 qua fold/seed nhỏ hơn.
- Nếu vẫn hòa, ưu tiên thời gian predict và peak RAM thấp hơn.

Đây là quy tắc ra quyết định thực tiễn đã định trước, không phải kiểm định ý nghĩa thống kê. Không chọn mô hình chỉ dựa trên chênh lệch nhỏ tại một seed hoặc một fold.

Với Softmax–Logistic và Linear SVM, lưới `C` chính là `0.1`, `1`, `10`. Nếu nghiệm tốt nhất nằm ở biên `0.1` hoặc `10`, mở rộng đúng một lần theo hướng tương ứng tới `0.01` hoặc `100` bằng train-CV; không dùng validation/test để mở rộng tiếp.

### 7.4. Baseline và calibration

Chạy `DummyClassifier(strategy="most_frequent")` trên cùng split/fold và tính các metric phân loại tương ứng. Nếu classifier chính không vượt baseline theo Macro-F1 trên cùng split, cần nêu rõ lợi ích dự đoán chưa được chứng minh.

Với Softmax–Logistic, bổ sung multiclass Brier score, log-loss và reliability diagram trên train-CV và donor validation. Đây là đánh giá calibration, không phải bước hiệu chỉnh xác suất. Không dùng donor test để hiệu chỉnh/chọn mô hình.

`LinearSVC` cung cấp decision score qua `decision_function`, không trực tiếp cung cấp xác suất qua `predict_proba`. Không gọi decision score là xác suất và không so sánh calibration của decision score với xác suất Softmax như cùng một đại lượng.

### 7.5. Generalization gap

Để so sánh train và validation trên cùng tập lớp, đặt `C_observed_val` là các lớp có ít nhất một mẫu thật trong validation và tính:

\[
G_{F1,obs}=MacroF1_{train}(C_{observed}^{val})-MacroF1_{validation}(C_{observed}^{val}).
\]

Đồng thời báo cáo Macro-F1 trên toàn bộ `C_train`, coverage và danh sách lớp vắng mặt. Dùng `G_F1,obs >= 0.05` như ngưỡng cảnh báo vận hành; chỉ gắn cờ nguy cơ overfitting khi gap đạt ngưỡng và validation/CV thấp hơn train cùng chiều ở tối thiểu hai phần ba seed/fold. Gap lớn không tự nó chứng minh overfitting; cần đọc cùng CV, hold-out, độ ổn định và phân bố lớp.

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
2. **PCA-90:** PCA chọn số thành phần theo ngưỡng explained variance 90%, fit chỉ trên train/fold-train.
3. **totalVI latent:** latent representation học từ RNA/ADT; dùng trung bình hậu nghiệm của latent variable làm tọa độ, tuân thủ quy trình inductive/frozen inference trong proposal.

Không coi totalVI là classifier. Không nhầm PCA-90 (nhánh phân loại/phân cụm) với PCA-1/3 (đối chứng giảm còn khoảng một phần ba số chiều trong nhánh hồi quy).

### 8.3. Nguyên tắc tiền xử lý chống leakage

Mọi phép biến đổi học tham số từ dữ liệu phải chỉ fit trên phần train tương ứng:

- HVG selection;
- scaling/standardization và các tham số chuẩn hóa;
- PCA và lựa chọn số chiều;
- totalVI và các tham số latent;
- mọi thống kê/biến đổi dùng trong feature selection;
- hyperparameter tuning.

Sau khi fit, áp dụng nguyên tham số lên fold-validation hoặc hold-out tương ứng. Không fit preprocessing trên toàn bộ dữ liệu rồi mới chia fold.

`cell_type` là nhãn đích, không phải predictor. `DonorID` và `Site` không được đưa vào predictor chính; chỉ dùng làm nhóm chia dữ liệu, audit và phân tích phân bố/dịch chuyển.

Quy trình tiền xử lý chi tiết (HVG, RNA normalization/log1p, ADT CLR, modality weighting và totalVI) phải nhất quán với proposal cuối cùng và được triển khai bên trong pipeline CV để tránh fit ngoài fold.

## 9. Seed và quy tắc tái lập

### 9.1. Quy tắc seed

| Nhánh | Seed chính | Seed sensitivity | Ghi chú |
|---|---:|---|---|
| Random split classification, random split regression và classical classifiers | `30` | `42`, `52` | Tất cả 3 tỷ lệ của từng nhánh random đều chạy trên cả 3 seed |
| Random `StratifiedKFold` | Theo seed của random split | Theo seed của random split | `shuffle=True`, `random_state=seed` |
| Donor CV | `30` cho cấu hình tham chiếu | Ghi riêng nếu có lần lặp bổ sung | Không tự động xem 42/52 là bắt buộc cho donor CV nếu chưa đăng ký thêm |
| totalVI | `30` | Seed bổ sung ở cấu hình cuối nếu tài nguyên cho phép | Ghi rõ mọi ngoại lệ do chi phí huấn luyện |

Không chọn seed sau khi xem kết quả. Báo cáo kết quả riêng từng seed, đồng thời báo cáo mean ± SD cho nhánh random khi phù hợp. Mean ± SD qua seed là độ nhạy với phép chia ngẫu nhiên, không phải bằng chứng về phân bố quần thể hay kiểm định ý nghĩa thống kê.

### 9.2. Hồ sơ split và fold phải lưu

Mỗi split/fold phải có manifest bất biến, tối thiểu gồm:

- `protocol_version`, `config_id`, nhánh (`random_cell` hoặc `donor_heldout`);
- `split_id`, tỷ lệ, seed và tên splitter;
- danh sách cell ID của train/validation/test;
- donor ID xuất hiện ở mỗi phần;
- danh sách lớp, số mẫu/lớp và coverage;
- fold ID và donor groups (đối với donor CV);
- hash/checksum của manifest và dữ liệu đầu vào nếu có.

Không ghi đè manifest hoặc kết quả cũ. Nếu phải thay đổi split, lưu phiên bản mới, lý do và tác động vào decision register.

## 10. Nhánh hồi quy từ Softmax–Logistic teacher

Để tránh nhầm splitter phân loại với nhánh hồi quy, quy tắc `StratifiedKFold` theo `cell_type` ở Mục 5.1 được áp dụng cho **random classification**. Nhánh hồi quy sử dụng target liên tục do Softmax–Logistic teacher tạo ra và phải tuân thủ quy trình nested OOF trong proposal; không được stratify trực tiếp target liên tục như thể đó là nhãn `cell_type`.

Các split random train:test của nhánh hồi quy (4:1, 7:3, 6:4) cũng chỉ sử dụng tế bào của bảy donor train và tuyệt đối không lấy donor `13272` hoặc `28045`. Chạy ba seed `30`, `42`, `52` cho từng tỷ lệ; seed `30` là tham chiếu, `42` và `52` là sensitivity. Hold-out ở đây là test nội bộ của thí nghiệm hồi quy, không phải donor test chính thức.

OOF teacher target là target train chính; full-data teacher chỉ tạo target cho validation/test. Trong nested student CV, phải tạo lại teacher targets bên trong từng student split, không tái sử dụng OOF scores đã tạo trên toàn bộ training partition. Lưu cell IDs teacher-fit/teacher-score, fold ID, `teacher.classes_` và class support để audit.

Hai regressor chính là Ridge Regression và RandomForestRegressor. Báo cáo MAE, RMSE, R², Pearson và Spearman cùng baseline dự đoán trung bình train. Không diễn giải target teacher score như phép đo sinh học liên tục độc lập hoặc mặc định là xác suất đã calibration hoàn hảo.

## 11. Điều kiện mở donor test và cổng nghiệm thu

Donor test `28045` chỉ được mở khi tất cả nội dung sau đã được khóa và lưu phiên bản:

1. data audit, feature audit và donor–site–class audit;
2. danh sách lớp `C_train`, coverage và các quyết định class-support;
3. preprocessing, HVG, scaling, PCA/totalVI và số chiều;
4. splitter, fold manifest, seed và split manifest;
5. hyperparameter được chọn bằng train-CV và quy tắc tie-break;
6. mô hình cuối và baseline;
7. metric, cách tính coverage và cách báo cáo lớp vắng mặt.

Sau khi mở test, chỉ thực hiện đánh giá cuối theo cấu hình đã khóa. Không quay lại thay đổi protocol, benchmark, preprocessing, hyperparameter hoặc chọn mô hình dựa trên donor test. Nếu phát hiện lỗi kỹ thuật buộc phải sửa, phải lưu rõ lỗi, lần test đã mở, thay đổi và phân biệt kết quả trước/sau sửa; không được trình bày như đánh giá test độc lập mới.

Các cổng nghiệm thu chính:

- **G0 — Protocol/split:** donor audit đầy đủ; donor disjointness được kiểm tra; 2 donor hold-out không xuất hiện trong random split; CV manifest hợp lệ.
- **G1 — Benchmark:** class support và `C_train` được tính đúng từ train-only; fold-specific class set không dùng nhãn fold-validation.
- **G2 — Pipeline:** preprocessing/representation fit bên trong từng train/fold-train; không có leakage.
- **G3 — Model selection:** hyperparameter chọn bằng CV, áp dụng đúng quy tắc metric/tie-break; không dùng random validation hay donor test để tuning.
- **G4 — Test lock:** donor test chỉ được mở sau khi toàn bộ cấu hình được đóng băng.
- **G5 — Reproducibility:** chạy lại được từ config/manifest; lưu package versions, logs, output artifacts và reviewer check.

Một hạng mục chỉ được đánh dấu hoàn thành khi có artifact/commit, người thực hiện đã kiểm tra và ít nhất một thành viên khác rà soát. Hạng mục chưa chạy hoặc chưa có bằng chứng phải được ghi là pending, không trình bày như kết quả đã nghiệm thu.

## 12. Danh sách kiểm tra trước khi chạy

### Data và donor

- [ ] Đọc đúng AnnData và xác minh `obs_names`, counts, feature types, `DonorID`, `Site`, `cell_type`.
- [ ] Audit tên feature trùng; không gộp chỉ dựa trên tên hoặc tương quan.
- [ ] Điền bảng donor–site–class cho cả 9 donor và được reviewer kiểm tra.
- [ ] Xác nhận donor groups tách biệt đúng 7/1/1.
- [ ] Xác nhận không có cell ID từ donor `13272` hoặc `28045` trong bất kỳ random split nào.

### Random split và CV

- [ ] Tạo đủ 3 tỷ lệ × 3 seed trong random classification.
- [ ] Kiểm tra phân tầng theo `cell_type` và tính khả thi của từng partition.
- [ ] Với từng random split, tạo `StratifiedKFold(3)` bên trong random train.
- [ ] Với donor protocol, tạo `StratifiedGroupKFold(3)` theo `DonorID`; fallback `GroupKFold(3)` chỉ khi cần và phải ghi rõ.
- [ ] Kiểm tra donor overlap bằng code assertion, không chỉ bằng quan sát bảng.
- [ ] Lưu split/fold manifest và checksum.

### Class, metric và model

- [ ] Tính fold-specific `C_train^(f)` chỉ từ fold-train donor.
- [ ] Sau CV, tính `q_max`, `m=q_max+2` và khóa `C_train` từ 7 donor train.
- [ ] Không dùng donor validation/test để chọn benchmark class.
- [ ] Tính Macro-F1 với label list cố định và `zero_division=0`.
- [ ] Báo cáo Accuracy, Weighted-F1, per-class metrics, confusion matrix và coverage.
- [ ] Chạy Dummy baseline cùng split/fold.
- [ ] Lưu hyperparameter, thời gian fit/predict, bộ nhớ và warnings.

### Test và tái lập

- [ ] Xác nhận preprocessing fit riêng trong từng train/fold-train.
- [ ] Khóa protocol, benchmark, preprocessing, hyperparameter và model trước khi mở donor test.
- [ ] Không dùng donor test để hiệu chỉnh, lựa chọn hoặc quyết định thay đổi.
- [ ] Lưu environment/package versions, config, logs, artifacts và kết quả reviewer review.

---

## 13. Tham chiếu nội bộ

Protocol này dựa trên tài liệu **`Proposal_do_an_hoc_may_ban_cuoi_cung.md`**, đặc biệt các nội dung về: benchmark lớp train-only; donor-held-out split; random cell split; class coverage; Macro-F1 và generalization gap; classifier grid; quy trình chống leakage; nested OOF teacher regression; seed và cổng nghiệm thu.

Các quy tắc được xác nhận bổ sung trong quá trình chốt protocol:

1. Random split stratification: **Stratified random split theo `cell_type`**.
2. Random classification CV: **`StratifiedKFold`, 3 folds, phân tầng theo `cell_type`**.

Nếu có thay đổi sau phiên bản này, phải tạo phiên bản protocol mới và ghi rõ ngày, mục thay đổi, lý do, người phê duyệt và ảnh hưởng tới các kết quả đã chạy.
