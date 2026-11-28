# Chia dữ liệu train / validation / test theo protocol

Bước `splits` · 90,261 tế bào × 14,087 đặc trưng · seed 30
· tham số: `{'protocol_version': '1.0', 'donors': {'train': ['10886', '11466', '12710', '15078', '16710', '18303', '19593'], 'val': '13272', 'test': '28045'}, 'cv_folds': 3, 'donor_cv_seed': 30, 'm_f': [2, 3], 'random_ratios': {'RATIO_4_1': 0.2, 'RATIO_7_3': 0.3, 'RATIO_6_4': 0.4}, 'random_seeds': [30, 42, 52], 'max_prop_diff': 0.005}`

## Lý thuyết và phương pháp

### Mục đích

Tạo mọi phép chia dữ liệu của protocol (§2–6, §9.2) một lần, lưu manifest bất biến để mọi giai đoạn sau dùng chung.

### Kịch bản

| Kịch bản | Cách chia | Hàm thư viện |
|---|---|---|
| Donor-held-out | 7 donor train / `13272` validation / `28045` test | — (theo `configs/splits.yaml`) |
| Donor CV | 3 fold trên 7 donor train, nhóm theo `DonorID`, phân tầng theo `cell_type` | `StratifiedGroupKFold(shuffle=True, random_state=30)`; lỗi thì `GroupKFold` |
| Tập lớp theo fold | $C^{(f)}_{train}=\{c: N^{(f)}_{d,c}\ge m_f\}$, $m_f=2$ (chính), $3$ (độ nhạy) | `pd.crosstab` |
| Tập lớp cuối | $C_{train}=\{c: N_{d,c}\ge m\}$, $m=q_{max}+2$ | `pd.crosstab` |
| Random split | 7 donor train ∩ $C_{train}$; `test_size` 0,2 / 0,3 / 0,4 × seed 30 / 42 / 52 | `train_test_split(stratify=cell_type)` |
| CV trong random train | 3 fold, phân tầng theo `cell_type`, seed = seed của split | `StratifiedKFold(shuffle=True)` |

- $N_{d,c}$: số donor có ≥ 1 tế bào lớp $c$. $N^{(f)}_{d,c}$ chỉ đếm donor của fold-train, nên nhãn fold-validation không quyết định tập lớp của fold.
- $q_{max}$: số donor lớn nhất trong một fold-validation, lấy từ fold thật (không điền sẵn).
- Random split không lấy tế bào của `13272` hoặc `28045`.

### Cách kiểm chứng

- Donor không lặp giữa train/val/test; mỗi donor train nằm trong fold-validation của đúng một fold.
- Mỗi random split: không có tế bào donor val/test; $\max_c |p_{train}(c)-p_{val}(c)| \le 0{,}005$ và đủ lớp ở hai phía.
- Chia phân tầng không khả thi → ghi lỗi, dừng cấu hình đó, không tự bỏ/gộp lớp (§4.3).
- Tái lập: chạy lại phải cho cùng `assignments_sha256`; khác thì dừng, không ghi đè (§9.2).

### Đầu ra

- `tables/assignments.csv`: mỗi tế bào một dòng — `donor_part`, `donor_cv_fold`, và mỗi cột `<RATIO>_s<seed>`: rỗng = ngoài pool, `V` = validation, `0/1/2` = fold CV chứa tế bào.
- `tables/class_benchmark.csv` ($N_{d,c}$, `in_C_train`), `donor_cv_class_sets.csv`, `random_split_summary.csv`, `manifest.csv`.

### Hạn chế

- Chỉ 7 donor train và 3 fold: $C^{(f)}_{train}$ và coverage dao động mạnh theo donor được giữ lại.
- Random split cho phép cùng donor ở train và validation: không đo tổng quát hóa sang donor mới (§4.4).

## Kiểm chứng tự động (22/22 đạt)

| Kiểm tra | Kết quả | Chi tiết |
|---|---|---|
| Donor không lặp giữa train/val/test | ĐẠT | {'test': ['28045'], 'train': ['10886', '11466', '12710', '15078', '16710', '18303', '19593'], 'val': ['13272']} |
| Mọi tế bào thuộc đúng một phần donor | ĐẠT | 0 tế bào ngoài protocol |
| Mỗi donor train nằm trong fold-validation của đúng một fold | ĐẠT | nhóm theo DonorID |
| RATIO_4_1_s30: không có tế bào donor val/test | ĐẠT | pool = 7 donor train |
| RATIO_4_1_s30: phân tầng giữ tỷ lệ lớp | ĐẠT | max|Δp| = 0.0001; lớp train/val = 27/27; lớp nhỏ nhất train = 180 |
| RATIO_4_1_s42: không có tế bào donor val/test | ĐẠT | pool = 7 donor train |
| RATIO_4_1_s42: phân tầng giữ tỷ lệ lớp | ĐẠT | max|Δp| = 0.0001; lớp train/val = 27/27; lớp nhỏ nhất train = 180 |
| RATIO_4_1_s52: không có tế bào donor val/test | ĐẠT | pool = 7 donor train |
| RATIO_4_1_s52: phân tầng giữ tỷ lệ lớp | ĐẠT | max|Δp| = 0.0001; lớp train/val = 27/27; lớp nhỏ nhất train = 180 |
| RATIO_7_3_s30: không có tế bào donor val/test | ĐẠT | pool = 7 donor train |
| RATIO_7_3_s30: phân tầng giữ tỷ lệ lớp | ĐẠT | max|Δp| = 0.0000; lớp train/val = 27/27; lớp nhỏ nhất train = 157 |
| RATIO_7_3_s42: không có tế bào donor val/test | ĐẠT | pool = 7 donor train |
| RATIO_7_3_s42: phân tầng giữ tỷ lệ lớp | ĐẠT | max|Δp| = 0.0000; lớp train/val = 27/27; lớp nhỏ nhất train = 157 |
| RATIO_7_3_s52: không có tế bào donor val/test | ĐẠT | pool = 7 donor train |
| RATIO_7_3_s52: phân tầng giữ tỷ lệ lớp | ĐẠT | max|Δp| = 0.0000; lớp train/val = 27/27; lớp nhỏ nhất train = 157 |
| RATIO_6_4_s30: không có tế bào donor val/test | ĐẠT | pool = 7 donor train |
| RATIO_6_4_s30: phân tầng giữ tỷ lệ lớp | ĐẠT | max|Δp| = 0.0000; lớp train/val = 27/27; lớp nhỏ nhất train = 135 |
| RATIO_6_4_s42: không có tế bào donor val/test | ĐẠT | pool = 7 donor train |
| RATIO_6_4_s42: phân tầng giữ tỷ lệ lớp | ĐẠT | max|Δp| = 0.0000; lớp train/val = 27/27; lớp nhỏ nhất train = 135 |
| RATIO_6_4_s52: không có tế bào donor val/test | ĐẠT | pool = 7 donor train |
| RATIO_6_4_s52: phân tầng giữ tỷ lệ lớp | ĐẠT | max|Δp| = 0.0000; lớp train/val = 27/27; lớp nhỏ nhất train = 135 |
| Tái lập: trùng hash manifest đã lưu | ĐẠT | 243ba699e1601e6e |

## Phát hiện

- Donor 7/1/1: test 11,035 tế bào, train 71,861 tế bào, val 7,365 tế bào.
- Donor CV (m_f=2): coverage tế bào fold-val 94.7%–99.7%.
- q_max = 4 ⇒ m = 6: C_train có 27/45 lớp; tế bào giữ lại test 9,021, train 65,072, val 6,323.

## Hình

### donor_cv_folds

![donor_cv_folds](figures/donor_cv_folds.png)

Số tế bào donor train theo fold-validation, n = 71,861.

### random_stratification

![random_stratification](figures/random_stratification.png)

Tỷ lệ từng lớp train vs validation, 3 tỷ lệ × 3 seed, pool n = 65,072.

## Bảng

- [`donor_partition.csv`](tables/donor_partition.csv)
- [`donor_cv_class_sets.csv`](tables/donor_cv_class_sets.csv)
- [`class_benchmark.csv`](tables/class_benchmark.csv)
- [`random_split_summary.csv`](tables/random_split_summary.csv)
- [`assignments.csv`](tables/assignments.csv)
- [`manifest.csv`](tables/manifest.csv)
