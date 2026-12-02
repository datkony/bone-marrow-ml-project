# Tiền xử lý nhánh PCA (fit trên train donor split)

Bước `preprocessing` · 90,261 tế bào × 14,087 đặc trưng · seed 30
· tham số: `{'target_sum': 10000, 'n_hvg': 2000, 'hvg_flavor': 'seurat'}`

## Lý thuyết và phương pháp

### Mục đích

Tạo ma trận 2.134 đặc trưng (2.000 HVG + 134 ADT) cho nhánh PCA và các mô hình trên dữ liệu chưa giảm chiều (§5, §5.1). Mọi tham số chỉ học trên train (§5, §6).

### Phương pháp

| Khối | Bước (mục đề cương) | Hàm |
|---|---|---|
| RNA | Chuẩn hóa tổng số đếm mỗi tế bào về 10.000, log1p (§5.1) | `scanpy.pp.normalize_total`, `scanpy.pp.log1p` |
| RNA | Chọn đúng 2.000 HVG theo độ phân tán trên dữ liệu log, chỉ trên train (§5, §5.1) | `scanpy.pp.highly_variable_genes(flavor="seurat")` |
| ADT | CLR theo tế bào: $\mathrm{CLR}_{ij}=\log(x_{ij}+1)-\frac{1}{134}\sum_{k}\log(x_{ik}+1)$ (§5.1) | `base.clr` |
| Cả hai | z-score từng đặc trưng bằng mean/SD của train, áp dụng nguyên cho validation (§5.1) | `sklearn.preprocessing.StandardScaler` |
| Ghép | $X=[X_{RNA},X_{ADT}]$, mỗi khối đã chuẩn hóa trước khi ghép (§5.1) | `numpy.hstack` |

- Tập fit: tế bào train của donor split trong phạm vi 33 lớp (`results/splits`). Validation chỉ được transform. Donor test không dùng ở bước này.
- `normalize_total` tính trên toàn bộ 13.953 gene của tế bào, rồi mới lấy 2.000 HVG.

### Cách kiểm chứng

- $P = 2.000 + 134 = 2.134$; ma trận hữu hạn.
- Train sau z-score: mean ≈ 0, SD ≈ 1 cho từng đặc trưng.
- Validation chuẩn hóa bằng thống kê train nên mean/SD lệch khỏi 0/1; độ lệch phản ánh khác biệt donor.

### Đầu ra

- `tables/hvg.csv` (mean, độ phân tán, độ phân tán chuẩn hóa, cờ HVG), `tables/scaler.csv` (mean/SD train từng đặc trưng).
- Hình: trung bình vs độ phân tán chuẩn hóa (HVG tô màu); phân bố mean/SD đặc trưng của validation.

### Cách đọc kết quả

- Lệch mean của validation > 0,2 SD (đơn vị z-score của train) được coi là khác biệt đáng kể (hiệu ứng nhỏ theo Cohen, 1988).

### Hạn chế

- HVG và thống kê chuẩn hóa được học lại trong từng split/fold khi chạy mô hình (§5); bảng ở đây chỉ cho donor split.

## Kiểm chứng tự động (3/3 đạt)

| Kiểm tra | Kết quả | Chi tiết |
|---|---|---|
| Số đặc trưng = n_hvg + 134 ADT (§5) | ĐẠT | P = 2134 |
| Ma trận sau tiền xử lý hữu hạn | ĐẠT | train và val |
| Train sau z-score: mean ≈ 0, SD ≈ 1 | ĐẠT | max|mean| = 9.5e-05; max|SD−1| = 6.1e-04 |

## Phát hiện

- Fit trên 68,539 tế bào train, áp dụng cho 6,767 tế bào validation; P = 2134 đặc trưng; 0 đặc trưng có phương sai train = 0.
- Validation sau chuẩn hóa bằng thống kê train: mean đặc trưng trong [-1.04, 1.55], SD trong [0.00, 3.44].

## Diễn giải kết quả

- 27% đặc trưng của validation lệch > 0,2 SD so với train (RNA 25%, ADT 67%): donor validation khác phân bố train, nên điểm donor split sẽ phản ánh cả dịch chuyển phân bố chứ không chỉ quá khớp (§6).
- Sau z-score mỗi đặc trưng có phương sai 1, nên RNA (2000 đặc trưng) chiếm 94% tổng phương sai đầu vào PCA; ADT ít đặc trưng nên đóng góp ít vào các PC đầu dù mang tín hiệu protein rõ.

## Hình

### hvg_dispersion

![hvg_dispersion](figures/hvg_dispersion.png)

Trung bình vs độ phân tán chuẩn hóa của 13,953 gene, train n = 68,539.

### validation_shift

![validation_shift](figures/validation_shift.png)

Phân bố mean/SD từng đặc trưng của validation, n = 6,767.

## Bảng

- [`hvg.csv`](tables/hvg.csv)
- [`scaler.csv`](tables/scaler.csv)
