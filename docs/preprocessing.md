### Mục đích

Tạo ma trận 2.134 đặc trưng (2.000 HVG + 134 ADT) cho nhánh PCA và các mô hình trên dữ liệu chưa giảm chiều (§5.1 "Chọn đặc trưng", "Nhánh PCA và các mô hình classical"). Mọi tham số chỉ học trên train (§5.1, §6).

### Phương pháp

| Khối | Bước (mục bản cuối cùng) | Hàm |
|---|---|---|
| RNA | Chọn 2.000 HVG trên counts của train, flavor Seurat v3 (§5.1 "Chọn đặc trưng") | `scanpy.pp.highly_variable_genes(flavor="seurat_v3", n_top_genes=2000)` trên `layers["counts"]` |
| RNA | Chuẩn hóa tổng số đếm mỗi tế bào trên toàn bộ 13.953 gene về 10.000, `log1p`, rồi mới lấy HVG đã khóa (§5.1) | `scanpy.pp.normalize_total`, `scanpy.pp.log1p` (`base.lognorm`) |
| ADT | CLR theo tế bào, pseudocount 1: $\mathrm{CLR}_{ij}=\log(x_{ij}+1)-\frac{1}{134}\sum_{k}\log(x_{ik}+1)$ (§5.1) | `base.clr` |
| Cả hai | z-score từng đặc trưng bằng mean/SD của train, áp dụng nguyên cho validation (§5.1) | `sklearn.preprocessing.StandardScaler` |
| Ghép | Cấu hình A (baseline): $X=[X_{RNA},X_{ADT}]$ (§5.1 "Kiểm tra cân bằng hai modality") | `numpy.hstack` |

- Tập fit: **toàn bộ** tế bào của 7 donor train (71.861 tế bào, theo cột `donor_part` của `results/splits/tables/assignments.csv`); validation = toàn bộ donor 13272 (7.365), chỉ transform. Donor test không dùng. Không lọc theo `cell_type`/$C_{train}$: lựa chọn của nhóm, vì HVG, scaler và totalVI là bước không giám sát và §5.1 yêu cầu totalVI dùng toàn bộ tế bào train không lọc theo lớp; dùng chung một tập để danh sách HVG không phụ thuộc phạm vi lớp. Bộ phân loại tự lọc lớp ở bước sau.
- Seurat v3 cần counts, nên không trộn với workflow độ phân tán trên dữ liệu log (§5.1). So với flavor `seurat` cũ (dispersion trên log), danh sách mới chỉ trùng 785/2.000 gene.
- Cấu hình B, độ nhạy 1.000/3.000 HVG, target sum 5.000/20.000 và pseudocount 0,5/2 (§5.1) chưa làm ở bước này.

### Cách kiểm chứng

- $P = 2.000 + 134 = 2.134$; ma trận hữu hạn.
- Train sau z-score: mean ≈ 0, SD ≈ 1 cho từng đặc trưng; số đặc trưng có SD train = 0 được báo cáo.
- Validation chuẩn hóa bằng thống kê train nên mean/SD lệch khỏi 0/1; độ lệch phản ánh khác biệt donor.

### Đầu ra

- `tables/hvg.csv` (bảng trả về của scanpy: means, variances, variances_norm, highly_variable_rank, highly_variable), `tables/scaler.csv` (mean/SD train từng đặc trưng).
- Hình: trung bình vs phương sai chuẩn hóa (HVG tô màu); phân bố mean/SD đặc trưng của validation.

### Cách đọc kết quả

- Lệch mean của validation > 0,2 SD (đơn vị z-score của train) được coi là khác biệt đáng kể (hiệu ứng nhỏ theo Cohen, 1988; ngưỡng là lựa chọn của nhóm).

### Hạn chế

- HVG và thống kê chuẩn hóa được học lại trong từng split/fold khi chạy mô hình (§5.1, §6); bảng ở đây chỉ cho donor split.
