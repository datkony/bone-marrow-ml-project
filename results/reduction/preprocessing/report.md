# Tiền xử lý nhánh PCA (fit trên train donor split)

Bước `preprocessing` · 90,261 tế bào × 14,087 đặc trưng · seed 30
· tham số: `{'target_sum': 10000, 'n_hvg': 2000, 'hvg_flavor': 'seurat_v3'}`

## Lý thuyết và phương pháp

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

## Kiểm chứng tự động (3/3 đạt)

| Kiểm tra | Kết quả | Chi tiết |
|---|---|---|
| Số đặc trưng = n_hvg + 134 ADT (§5.1) | ĐẠT | P = 2134 |
| Ma trận sau tiền xử lý hữu hạn | ĐẠT | train và val |
| Train sau z-score: mean ≈ 0, SD ≈ 1 | ĐẠT | max|mean| = 1.1e-04; max|SD−1| = 7.1e-04 |

## Phát hiện

- Fit trên 71,861 tế bào train, áp dụng cho 7,365 tế bào validation; P = 2134 đặc trưng; 0 đặc trưng có phương sai train = 0.
- Validation sau chuẩn hóa bằng thống kê train: mean đặc trưng trong [-1.02, 1.56], SD trong [0.00, 3.44].

## Diễn giải kết quả

- 28% đặc trưng của validation lệch > 0,2 SD so với train (RNA 25%, ADT 69%): donor validation khác phân bố train, nên điểm donor split sẽ phản ánh cả dịch chuyển phân bố chứ không chỉ quá khớp (§6).
- Sau z-score mỗi đặc trưng có phương sai 1, nên RNA (2000 đặc trưng) chiếm 94% tổng phương sai đầu vào PCA; ADT ít đặc trưng nên đóng góp ít vào các PC đầu dù mang tín hiệu protein rõ.

## Hình

### hvg_dispersion

![hvg_dispersion](figures/hvg_dispersion.png)

Trung bình vs variances_norm của 13,953 gene, train n = 71,861.

### validation_shift

![validation_shift](figures/validation_shift.png)

Phân bố mean/SD từng đặc trưng của validation, n = 7,365.

## Bảng

- [`hvg.csv`](tables/hvg.csv)
- [`scaler.csv`](tables/scaler.csv)
