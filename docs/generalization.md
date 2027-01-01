### Mục đích

Đánh giá tổng quát hóa giữa hai nhánh (donor-held-out 7/1/1 và random cell split 3 seed trên toàn bộ 9 donor) theo §6 dòng 220: generalization gap, distribution shift, phản ứng regularization và learning curve của mô hình đại diện. Không dùng donor test `28045` để chọn cấu hình hay ngưỡng; mọi số liệu phân loại lấy từ `results/classification/` (12 notebook Kaggle, 22 set, 63 cấu hình).

### Distribution shift: TVD và PSI

Với phân bố nhãn (hoặc phân bố của một biến số liệu bị ràng buộc vào 10 khoảng trên train) $p$ ở train và $q$ ở validation, định nghĩa

$$\mathrm{TVD}(p,q)=\tfrac12\sum_k |p_k-q_k|,\qquad \mathrm{PSI}(p,q)=\sum_k (q_k-p_k)\ln\frac{q_k}{p_k},$$

dùng $\varepsilon=10^{-6}$ cho các khoảng có tần số 0. TVD đo mức độ lệch tuyệt đối; PSI là độ lệch đối xứng của phân bố validation so với train, với mốc diễn giải thường dùng $<0{,}1$ nhỏ, $0{,}1$--$0{,}25$ trung bình, $>0{,}25$ đáng kể. Bảng `shift.csv` báo đồng thời: (i) TVD/PSI của phân bố `cell_type` trên $\Ctrain$ giữa train và validation; (ii) TVD/PSI giữa nhãn thật và nhãn dự đoán của mô hình có Macro-F1 validation cao nhất trong từng split (prediction shift); (iii) TVD/PSI của hai covariate kỹ thuật `GEX_size_factors` và `ADT_total_counts` chia 10 bins theo phân vị train. Random split phân tầng theo nhãn nên TVD nhãn gần 0, nhưng TVD covariate vẫn phản ánh khác biệt donor/site; donor-held-out chịu cả hai.

### Regularization

Từ `grid_results.csv`, nhóm các ô lưới theo `(protocol, representation, model, params)` để xem phản ứng của Macro-F1 train, Macro-F1 validation và gap $G_{F1,\text{obs}}$ theo $C\in\{0{,}01,0{,}1,1{,}10{,}100\}$ và `class_weight` (`null`/`balanced`), kèm tóm tắt `grid_expansion.csv`. Không cross-validation: mọi so sánh chỉ trên validation của đúng nhánh.

### Learning curve

Để phân biệt quá khớp do năng lực mô hình với dịch chuyển phân bố, chọn một cấu hình đại diện đã khóa (Softmax–Logistic trên PCA-90, $C=1$, không CV) và huấn luyện lại trên các tỷ lệ $f\in\{0{,}2,0{,}4,0{,}6,0{,}8,1{,}0\}$ của phần train (phân tầng theo nhãn, cùng seed), fit lại toàn bộ tiền xử lý/PCA trên đúng tập con đó rồi đánh giá trên cùng validation. Đường train/validation cho thấy gap tăng hay giảm khi thêm dữ liệu.

### Hạn chế

PSI/TVD ở mức nhãn và covariate không tách được nguyên nhân sinh học khỏi hiệu ứng kỹ thuật; learning curve chỉ chạy cho một mô hình/biểu diễn đại diện nên không thay thế được so sánh đầy đủ giữa các mô hình. Donor test vẫn chưa mở.
