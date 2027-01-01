# Tổng quát hóa: distribution shift, regularization và learning curve (GĐ5)

Bước `generalization` · 90,261 tế bào × 14,087 đặc trưng · seed 30
· tham số: `{'curve_fractions': [0.2, 0.4, 0.6, 0.8, 1.0], 'curve_random_split': 'RATIO_7_3_s30'}`

## Lý thuyết và phương pháp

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

## Kiểm chứng tự động (5/5 đạt)

| Kiểm tra | Kết quả | Chi tiết |
|---|---|---|
| Đủ 10 split (donor + 9 random), mỗi split có TVD/PSI nhãn và covariate | ĐẠT | 10 split |
| Random split phân tầng nên TVD nhãn gần 0 (≤ 0,01) | ĐẠT | max TVD nhãn random = 0.00030 |
| Donor validation khác donor train và TVD nhãn vượt ngưỡng PSI 0,1 | ĐẠT | donors 7→1, TVD 0.3778, PSI 1.1719 |
| Bảng regularization đầy đủ C và class_weight cho hai mô hình tuyến tính | ĐẠT | 132 tổ hợp; mở rộng biên 29 lần |
| Learning curve 5 mức × 2 split hội tụ (val Macro-F1 > 0) | ĐẠT | 10 điểm; val cuối = RATIO_7_3_s30: 0.815, donor_7_1_1: 0.781 |

## Phát hiện

- Donor 13272: TVD nhãn 0.3778, PSI 1.1719; độ sâu RNA TVD 0.2760, ADT TVD 0.5145; prediction shift TVD 0.0763.
- Random 9 split: TVD nhãn tối đa 0.00030 nhưng TVD độ sâu RNA 0.0059--0.0125 và ADT 0.0089--0.0142 do donor/site trộn.
- Learning curve RATIO_7_3_s30: f=0,2→1,0, val 0.789→0.815, gap 0.143→0.094.
- Learning curve donor_7_1_1: f=0,2→1,0, val 0.758→0.781, gap 0.159→0.124.

## Diễn giải kết quả

- Donor-held-out vừa chịu dịch chuyển nhãn vừa chịu dịch chuyển covariate giữa người hiến/site, nên gap lớn ở raw không tự đồng nghĩa với quá khớp thuần túy; PCA thu hẹp gap trong mọi nhánh.
- Random split phân tầng gần như không lệch nhãn nhưng vẫn lệch phân bố kỹ thuật; điểm random cao hơn donor phản ánh cùng donor xuất hiện ở hai phía, không phải bằng chứng tổng quát hóa tốt hơn.
- Kết quả chỉ dùng donor validation 13272; donor test 28045 chưa được mở để điều chỉnh.

## Hình

### shift_label

![shift_label](figures/shift_label.png)

TVD và PSI giữa phân bố nhãn train/validation trên mỗi split; donor có dịch chuyển lớn nhất.

### regularization

![regularization](figures/regularization.png)

Macro-F1 validation và generalization gap theo C và class_weight trên PCA.

### learning_curve

![learning_curve](figures/learning_curve.png)

Train/validation Macro-F1 khi tăng dần số tế bào train; vùng xám là gap.

## Bảng

- [`shift.csv`](tables/shift.csv)
- [`regularization_summary.csv`](tables/regularization_summary.csv)
- [`grid_expansion_summary.csv`](tables/grid_expansion_summary.csv)
- [`learning_curve.csv`](tables/learning_curve.csv)
