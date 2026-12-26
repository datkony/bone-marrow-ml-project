# Chia dữ liệu train / validation / test và benchmark lớp C_train

Bước `splits` · 90,261 tế bào × 14,087 đặc trưng · seed 30
· tham số: `{'donors': {'train': ['10886', '11466', '12710', '15078', '16710', '18303', '19593'], 'val': '13272', 'test': '28045'}, 'donor_cv_folds': 3, 'm_offset': 2, 'fold_min_donors': 2, 'fold_min_donors_sensitivity': 3, 'min_cells_sensitivity': [10, 25, 50], 'm_select_min_class_cells': 200, 'm_select_min_cell_fraction': 0.95, 'random_ratios': {'RATIO_4_1': 0.2, 'RATIO_7_3': 0.3, 'RATIO_6_4': 0.4}, 'random_seeds': [30, 42, 52], 'max_prop_diff': 0.005}`

## Lý thuyết và phương pháp

### Mục đích

Tạo các phép chia của `Proposal_do_an_hoc_may_ban_cuoi_cung.md` (§4 dòng 50–60, §6 dòng 147–185) một lần, khóa benchmark lớp $C_{train}$ chỉ từ nhãn 7 donor train và lưu mã tế bào từng split.

### Kịch bản

| Kịch bản | Quy tắc (mục kế hoạch) | Hàm |
|---|---|---|
| Donor-held-out | Train 7 donor / validation `13272` / test `28045`; không giả định validation/test đủ lớp (§6 Bảng 2) | — |
| Donor CV | 3 fold trên 7 donor train, nhóm theo `DonorID`; ưu tiên `StratifiedGroupKFold`, không khả thi thì `GroupKFold`; báo coverage từng fold (§6) | `StratifiedGroupKFold`, `GroupKFold` |
| Tập lớp mỗi fold | $C^{(f)}_{train}=\{c: N^{(f)}_{d,c}\ge m_f\}$, $m_f=2$, chỉ từ donor fold-train; độ nhạy $m_f=3$ (§4) | `classes_in_donors` |
| Benchmark | $m=q_{max}+2$, $q_{max}$ = số donor validation lớn nhất trong một fold đã tạo; $C_{train}=\{c: N_{d,c}\ge m\}$ trên 7 donor train; không dùng nhãn `13272`/`28045` (§4) | `classes_in_donors` |
| Độ nhạy ngưỡng tế bào | Số lớp đạt $m$ khi donor chỉ được tính nếu có ≥ 10 / 25 / 50 tế bào của lớp (§4) | `pd.crosstab` |
| Random split | Chỉ tế bào $C_{train}$ của 7 donor train, phân tầng theo `cell_type`, train:validation 4:1 / 7:3 / 6:4 (§6) | `train_test_split(stratify=…)` |
| CV trong random train | Chọn siêu tham số bằng CV trong train (§6) | `StratifiedKFold(shuffle=True)` |

Lựa chọn của nhóm (kế hoạch không nêu cụ thể):

- "Khả thi, độ phủ hợp lý" của `StratifiedGroupKFold` = đủ 3 fold khác rỗng và coverage fold-validation thấp nhất (với $m_f=2$) không kém `GroupKFold`.
- **Chỉ seed 30** cho random split (seed tham chiếu). Kế hoạch §6 ghi 30, 42, 52 — đây là độ lệch có chủ đích để giảm chi phí; thêm seed = sửa `random_seeds` trong `configs/splits.yaml`.
- 3 fold cho CV trong random train; ngưỡng kiểm chứng phân tầng 0,005.
- `donor_cv_fold` gán cho mọi tế bào donor train (mọi nhãn); bước phân loại lọc theo $C^{(f)}_{train}$ của từng fold.

### Cách kiểm chứng

- Donor không lặp giữa train/validation/test; mỗi donor train nằm ở fold-validation của đúng một fold.
- $C_{train}$ khác rỗng, $m \le 7$.
- Mỗi random split: cùng tập lớp ở hai phía, $\max_c |p_{train}(c)-p_{val}(c)| \le 0{,}005$, chỉ chứa tế bào 7 donor train.

### Đầu ra (§6: seed, checksum, danh sách lớp, mã tế bào từng split)

- `tables/assignments.csv`: mỗi tế bào một dòng — `in_scope` (nhãn ∈ $C_{train}$), `donor_part`, `donor_cv_fold`, mỗi cột `<RATIO>_s<seed>`: rỗng = ngoài random split, `V` = validation, `0/1/2` = fold CV.
- `class_scope.csv` ($N_{d,c}$, độ nhạy ngưỡng tế bào, cờ $C_{train}$), `donor_cv_folds.csv` (tập lớp, coverage, lớp thiếu, số tế bào ngoài tập lớp từng fold với $m_f=2$ và $3$), `donor_cv_candidates.csv` (cả hai splitter), `donor_partition.csv` (quy mô sau tuyển chọn, coverage, lớp vắng), `class_counts_by_part.csv`, `random_split_summary.csv`, `manifest.csv` (splitter, $q_{max}$, $m$, $C_{train}$, sha256).

### Hạn chế

- Benchmark chỉ đại diện các lớp đủ độ phủ ở donor train, không đại diện toàn bộ 45 lớp (§4).
- $m_f=2$ chỉ là điều kiện tối thiểu, không chứng minh hai donor đủ đại diện biến thiên sinh học (§4). So sánh Macro-F1 giữa $m_f=2$ và $3$ chưa làm (bảng chỉ báo số lớp/coverage).
- Random split để cùng donor ở train và validation nên kết quả có thể lạc quan (§6); chỉ một seed nên không có độ lệch chuẩn theo seed.
- Chỉ một donor validation, một donor test (§6).

## Kiểm chứng tự động (22/22 đạt)

| Kiểm tra | Kết quả | Chi tiết |
|---|---|---|
| Mỗi donor train nằm ở fold-validation của đúng một fold (donor không giao nhau) | ĐẠT | GroupKFold: 15078 | 11466,12710,19593 | 10886,16710,18303 |
| Bảng ngưỡng m = 1..7 đầy đủ (số lớp, tế bào, tỷ lệ, danh sách giữ/bị loại) | ĐẠT | m = 1,...,7 từ nhãn 7 donor train |
| C_train khác rỗng, m_final ≤ 7 và tiêu chí train-only đạt | ĐẠT | m_final = 5 (mốc q_max + 2 = 5); |C_train| = 34; tiêu chí: mỗi lớp giữ ≥ 200 tế bào, giữ ≥ 95% tế bào train |
| Donor không lặp giữa train/val/test | ĐẠT | {'train': ['10886', '11466', '12710', '15078', '16710', '18303', '19593'], 'val': ['13272'], 'test': ['28045']} |
| RATIO_4_1_s30: phân tầng giữ tỷ lệ lớp | ĐẠT | max|Δp| = 0.0000; lớp train/val = 34/34 |
| RATIO_4_1_s30: dùng toàn bộ 9 donor (không tách 13272/28045) | ĐẠT | donor_part = ['test', 'train', 'val']; train/val donors = 9/9 |
| RATIO_4_1_s42: phân tầng giữ tỷ lệ lớp | ĐẠT | max|Δp| = 0.0000; lớp train/val = 34/34 |
| RATIO_4_1_s42: dùng toàn bộ 9 donor (không tách 13272/28045) | ĐẠT | donor_part = ['test', 'train', 'val']; train/val donors = 9/9 |
| RATIO_4_1_s52: phân tầng giữ tỷ lệ lớp | ĐẠT | max|Δp| = 0.0000; lớp train/val = 34/34 |
| RATIO_4_1_s52: dùng toàn bộ 9 donor (không tách 13272/28045) | ĐẠT | donor_part = ['test', 'train', 'val']; train/val donors = 9/9 |
| RATIO_7_3_s30: phân tầng giữ tỷ lệ lớp | ĐẠT | max|Δp| = 0.0000; lớp train/val = 34/34 |
| RATIO_7_3_s30: dùng toàn bộ 9 donor (không tách 13272/28045) | ĐẠT | donor_part = ['test', 'train', 'val']; train/val donors = 9/9 |
| RATIO_7_3_s42: phân tầng giữ tỷ lệ lớp | ĐẠT | max|Δp| = 0.0000; lớp train/val = 34/34 |
| RATIO_7_3_s42: dùng toàn bộ 9 donor (không tách 13272/28045) | ĐẠT | donor_part = ['test', 'train', 'val']; train/val donors = 9/9 |
| RATIO_7_3_s52: phân tầng giữ tỷ lệ lớp | ĐẠT | max|Δp| = 0.0000; lớp train/val = 34/34 |
| RATIO_7_3_s52: dùng toàn bộ 9 donor (không tách 13272/28045) | ĐẠT | donor_part = ['test', 'train', 'val']; train/val donors = 9/9 |
| RATIO_6_4_s30: phân tầng giữ tỷ lệ lớp | ĐẠT | max|Δp| = 0.0000; lớp train/val = 34/34 |
| RATIO_6_4_s30: dùng toàn bộ 9 donor (không tách 13272/28045) | ĐẠT | donor_part = ['test', 'train', 'val']; train/val donors = 9/9 |
| RATIO_6_4_s42: phân tầng giữ tỷ lệ lớp | ĐẠT | max|Δp| = 0.0000; lớp train/val = 34/34 |
| RATIO_6_4_s42: dùng toàn bộ 9 donor (không tách 13272/28045) | ĐẠT | donor_part = ['test', 'train', 'val']; train/val donors = 9/9 |
| RATIO_6_4_s52: phân tầng giữ tỷ lệ lớp | ĐẠT | max|Δp| = 0.0000; lớp train/val = 34/34 |
| RATIO_6_4_s52: dùng toàn bộ 9 donor (không tách 13272/28045) | ĐẠT | donor_part = ['test', 'train', 'val']; train/val donors = 9/9 |

## Phát hiện

- Donor CV dùng GroupKFold (độ phủ fold-val thấp nhất, m_f=2: StratifiedGroupKFold 92.5%, GroupKFold 92.7%); q_max = 3 donor validation/fold.
- C^(f)_train (m_f=2): fold 0 42 lớp, coverage 95.2%, 0 tế bào fold-val ngoài tập lớp, fold 1 41 lớp, coverage 92.7%, 65 tế bào fold-val ngoài tập lớp, fold 2 39 lớp, coverage 100.0%, 244 tế bào fold-val ngoài tập lớp.
- Khóa m_final = 5 chỉ từ thống kê 7 donor train (mốc q_max + 2 = 5): 34 lớp, 69,088/71,861 tế bào (96.14%), lớp giữ ít nhất 205 tế bào; độ nhạy ngưỡng tế bào: ≥10 tế bào/donor: 31 lớp, ≥25 tế bào/donor: 28 lớp, ≥50 tế bào/donor: 17 lớp.
- Bảng m = 1..7 (train-only): m=1: 45 lớp / 71,861 tế bào (100.0%); m=2: 42 lớp / 71,777 tế bào (99.9%); m=3: 41 lớp / 71,684 tế bào (99.8%); m=4: 38 lớp / 71,294 tế bào (99.2%); m=5: 34 lớp / 69,088 tế bào (96.1%); m=6: 27 lớp / 65,072 tế bào (90.6%); m=7: 21 lớp / 59,561 tế bào (82.9%).
- Sau lọc C_train: train 69,088 tế bào (ngoài C_train 2,773), coverage 100.0%; val 6,827 tế bào (ngoài C_train 538), coverage 100.0%; test 10,481 tế bào (ngoài C_train 554), coverage 97.1%, vắng: T reg.

## Diễn giải kết quả

- Khóa m_final = 5 từ bảng thống kê train-only (34 lớp, 96.1% tế bào train, lớp nhỏ nhất 205 tế bào); m = 6 trở lên làm mất thêm nhiều lớp/tế bào, m ≤ 4 để lại lớp có độ phủ thấp (§4).
- Loại 11 lớp (3.9% tế bào train) khỏi benchmark: kết quả chỉ đại diện các lớp đủ độ phủ ở donor train, không đại diện toàn bộ 45 lớp (§4).
- Validation (6,827) và test (10,481) mỗi tập chỉ một donor; coverage 100% / 97%: đọc Macro-F1 trên C_train cùng coverage và Macro-F1_observed, không xem là ước lượng cho mọi donor mới (§6).
- Fold-validation lớn nhất gấp 1.5 lần fold nhỏ nhất (giữ nguyên donor): độ tin cậy điểm từng fold khác nhau, nên báo cáo điểm và tập lớp từng fold (§6).
- Random split chạy trên toàn bộ 9 donor với 3 tỷ lệ × 3 seed (30, 42, 52), không CV; tế bào cùng donor có thể ở cả train và validation, nên báo cáo riêng với nhánh donor-held-out (§6).

## Hình

### donor_cv_folds

![donor_cv_folds](figures/donor_cv_folds.png)

Số tế bào donor train theo fold-validation, n = 71,861.

### random_stratification

![random_stratification](figures/random_stratification.png)

Tỷ lệ từng lớp train vs validation, 3 tỷ lệ × 3 seed, n = 86,396 (toàn bộ 9 donor).

## Bảng

- [`donor_cv_folds.csv`](tables/donor_cv_folds.csv)
- [`donor_cv_candidates.csv`](tables/donor_cv_candidates.csv)
- [`fold_threshold_m.csv`](tables/fold_threshold_m.csv)
- [`donor_threshold_m.csv`](tables/donor_threshold_m.csv)
- [`donor_threshold_m_detail.csv`](tables/donor_threshold_m_detail.csv)
- [`class_scope.csv`](tables/class_scope.csv)
- [`donor_partition.csv`](tables/donor_partition.csv)
- [`class_counts_by_part.csv`](tables/class_counts_by_part.csv)
- [`random_split_summary.csv`](tables/random_split_summary.csv)
- [`assignments.csv`](tables/assignments.csv)
- [`manifest.csv`](tables/manifest.csv)
