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
