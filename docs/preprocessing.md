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
