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
