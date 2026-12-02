# Chia dữ liệu train / validation / test

Bước `splits` · 90,261 tế bào × 14,087 đặc trưng · seed 30
· tham số: `{'class_scope_min_donors': 7, 'donors': {'train': ['10886', '11466', '12710', '15078', '16710', '18303', '19593'], 'val': '13272', 'test': '28045'}, 'donor_cv_folds': 3, 'random_ratios': {'RATIO_4_1': 0.2, 'RATIO_7_3': 0.3, 'RATIO_6_4': 0.4}, 'random_seeds': [30, 42, 52], 'random_cv_folds': 3, 'max_prop_diff': 0.005}`

## Lý thuyết và phương pháp

### Mục đích

Tạo các phép chia của đề cương (`Proposal_hoan_thien_ke_hoach_va_phan_cong3.md` §4, §6) một lần và lưu mã tế bào từng split.

### Kịch bản

| Kịch bản | Quy tắc (mục đề cương) | Hàm |
|---|---|---|
| Phạm vi lớp | Lớp có mặt ở ≥ 7/9 donor → 33 lớp; benchmark khám phá vì dùng nhãn toàn bộ dữ liệu (§4) | `pd.crosstab` |
| Donor-held-out | Train 7 donor / validation `13272` / test `28045`; mỗi tập đủ 33 lớp (§6 Bảng 2) | — |
| Donor CV | GroupKFold 3 fold trên 7 donor train, nhóm theo `DonorID`; báo cáo độ phủ lớp từng fold (§6) | `GroupKFold` |
| Random split | Phân tầng theo `cell_type`, train:validation 4:1 / 7:3 / 6:4, ≥ 3 seed (§6) | `train_test_split(stratify=…)` |
| CV trong random train | Chọn siêu tham số bằng CV bên trong train (§6) | `StratifiedKFold(shuffle=True)` |

Lựa chọn của nhóm (đề cương không nêu số cụ thể): seed 30/42/52; 3 fold cho CV trong random train; random split lấy mọi tế bào trong phạm vi 33 lớp.

### Cách kiểm chứng

- Donor không lặp giữa train/validation/test; mỗi tập donor có đủ 33 lớp.
- Mỗi donor train nằm ở fold-validation của đúng một fold.
- Mỗi random split: cùng tập lớp ở hai phía và $\max_c |p_{train}(c)-p_{val}(c)| \le 0{,}005$.

### Đầu ra (§6: seed, checksum, danh sách lớp, mã tế bào từng split)

- `tables/assignments.csv`: mỗi tế bào một dòng — `in_scope`, `donor_part`, `donor_cv_fold`, mỗi cột `<RATIO>_s<seed>`: rỗng = ngoài phạm vi, `V` = validation, `0/1/2` = fold CV.
- `tables/class_scope.csv`, `donor_partition.csv`, `donor_cv_folds.csv`, `random_split_summary.csv`, `manifest.csv` (sha256).

### Hạn chế

- Phạm vi 33 lớp dùng nhãn của cả 9 donor nên là benchmark khám phá (§4).
- Random split để cùng donor ở train và validation nên kết quả có thể lạc quan (§6).
- Chỉ một donor validation, một donor test; donor và site bị trộn lẫn (§6).

## Kiểm chứng tự động (14/14 đạt)

| Kiểm tra | Kết quả | Chi tiết |
|---|---|---|
| Donor không lặp giữa train/val/test | ĐẠT | {'test': ['28045'], 'train': ['10886', '11466', '12710', '15078', '16710', '18303', '19593'], 'val': ['13272']} |
| Tập test có đủ 33 lớp (§6 Bảng 2) | ĐẠT | 33 lớp, 10,481 tế bào |
| Tập train có đủ 33 lớp (§6 Bảng 2) | ĐẠT | 33 lớp, 68,539 tế bào |
| Tập val có đủ 33 lớp (§6 Bảng 2) | ĐẠT | 33 lớp, 6,767 tế bào |
| Mỗi donor train nằm ở fold-validation của đúng một fold | ĐẠT | GroupKFold theo DonorID |
| RATIO_4_1_s30: phân tầng giữ tỷ lệ lớp | ĐẠT | max|Δp| = 0.0000; lớp train/val = 33/33 |
| RATIO_4_1_s42: phân tầng giữ tỷ lệ lớp | ĐẠT | max|Δp| = 0.0000; lớp train/val = 33/33 |
| RATIO_4_1_s52: phân tầng giữ tỷ lệ lớp | ĐẠT | max|Δp| = 0.0000; lớp train/val = 33/33 |
| RATIO_7_3_s30: phân tầng giữ tỷ lệ lớp | ĐẠT | max|Δp| = 0.0000; lớp train/val = 33/33 |
| RATIO_7_3_s42: phân tầng giữ tỷ lệ lớp | ĐẠT | max|Δp| = 0.0000; lớp train/val = 33/33 |
| RATIO_7_3_s52: phân tầng giữ tỷ lệ lớp | ĐẠT | max|Δp| = 0.0000; lớp train/val = 33/33 |
| RATIO_6_4_s30: phân tầng giữ tỷ lệ lớp | ĐẠT | max|Δp| = 0.0000; lớp train/val = 33/33 |
| RATIO_6_4_s42: phân tầng giữ tỷ lệ lớp | ĐẠT | max|Δp| = 0.0000; lớp train/val = 33/33 |
| RATIO_6_4_s52: phân tầng giữ tỷ lệ lớp | ĐẠT | max|Δp| = 0.0000; lớp train/val = 33/33 |

## Phát hiện

- Phạm vi lớp (≥ 7/9 donor): 33/45 lớp, 85,787 tế bào (95.0%).
- Donor 7/1/1 trong phạm vi lớp: test 10,481, train 68,539, val 6,767.
- Độ phủ lớp mỗi fold (§6): fold-val có 33–33/33 lớp.

## Diễn giải kết quả

- Loại 12 lớp hiếm phủ ít donor chỉ mất 5.0% tế bào: kết quả chỉ có giá trị cho 33 lớp này và là benchmark khám phá vì dùng nhãn cả 9 donor (§4).
- Validation (6,767) và test (10,481) mỗi tập chỉ một donor: điểm donor split là điểm trên đúng donor đó, không đại diện cho mọi donor mới (§6).
- Fold-validation lớn nhất gấp 1.6 lần fold nhỏ nhất (GroupKFold giữ nguyên donor): độ tin cậy điểm từng fold khác nhau, nên báo cáo cả điểm từng fold và độ phân tán (§6).
- Phân tầng giữ tỷ lệ lớp gần như tuyệt đối (max|Δp| ≤ 0.0000): khác biệt giữa 4:1, 7:3, 6:4 chủ yếu do lượng dữ liệu train, không do thành phần lớp.
- Random split để tế bào cùng donor ở cả train và validation: dự kiến điểm lạc quan hơn donor split; chênh lệch giữa hai chiến lược phản ánh ảnh hưởng của donor (§6).

## Hình

### donor_cv_folds

![donor_cv_folds](figures/donor_cv_folds.png)

Số tế bào donor train theo fold-validation, n = 68,539.

### random_stratification

![random_stratification](figures/random_stratification.png)

Tỷ lệ từng lớp train vs validation, 3 tỷ lệ × 3 seed, n = 85,787.

## Bảng

- [`class_scope.csv`](tables/class_scope.csv)
- [`donor_partition.csv`](tables/donor_partition.csv)
- [`donor_cv_folds.csv`](tables/donor_cv_folds.csv)
- [`random_split_summary.csv`](tables/random_split_summary.csv)
- [`assignments.csv`](tables/assignments.csv)
- [`manifest.csv`](tables/manifest.csv)
