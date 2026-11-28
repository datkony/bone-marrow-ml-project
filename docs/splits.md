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
