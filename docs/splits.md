### Mục đích

Tạo các phép chia của `Proposal_do_an_hoc_may_ban_cuoi_cung.md` (§4, §6) một lần, khóa benchmark lớp $C_{train}$ **chỉ từ nhãn 7 donor train** và lưu mã tế bào từng split.

### Kịch bản

| Kịch bản | Quy tắc (đề cương cuối cùng) | Hàm |
|---|---|---|
| Donor-held-out | Train 7 donor / validation `13272` / test `28045`; không giả định validation/test đủ lớp (§6 Bảng 2) | — |
| Donor CV | 3 fold trên 7 donor train, nhóm theo `DonorID`; ưu tiên `StratifiedGroupKFold`, không khả thi thì `GroupKFold`; **chỉ totalVI dùng CV này** (§4, §6) | `StratifiedGroupKFold`, `GroupKFold` |
| Tập lớp mỗi fold | $C^{(f)}_{train}=\{c: N^{(f)}_{d,c}\ge m_f\}$, $m_f=2$, **chỉ từ donor fold-train**; độ nhạy $m_f=3,4,5,6,7$ khi số donor fold-train cho phép (§4) | `classes_in_donors` |
| Bảng ngưỡng train-only | Bảng đầy đủ cho $m=1,\dots,7$ từ 7 donor train: số lớp, số tế bào, tỷ lệ, danh sách giữ/bị loại; độ nhạy 10/25/50 tế bào/lớp/donor (§4) | `threshold_table` |
| Benchmark | Chọn $m_{\text{final}}$ nhỏ nhất từ bảng train-only có mỗi lớp giữ $\ge 200$ tế bào và giữ $\ge 95\%$ tế bào train; báo $q_{\max}+2$ chỉ như mốc tham chiếu, **không mặc định**; $C_{train}=\{c:N_{d,c}\ge m_{\text{final}}\}$ (§4) | `classes_in_donors` |
| Random split | **Toàn bộ 9 donor**, tế bào thuộc $C_{train}$, phân tầng theo `cell_type`, train:validation `4:1 / 7:3 / 6:4` × **3 seed 30, 42, 52** = 9 split; **không CV** (§6) | `train_test_split(stratify=…)` |

Lựa chọn của nhóm (kế hoạch không nêu cụ thể):

- "Khả thi, độ phủ hợp lý" của `StratifiedGroupKFold` = đủ 3 fold khác rỗng và coverage fold-validation thấp nhất (với $m_f=2$) không kém `GroupKFold`.
- Tiêu chí train-only để khóa $m_{\text{final}}$: ngưỡng thấp nhất có `min_cells_per_kept_class >= 200` và `cell_fraction_kept >= 0.95` (không dùng nhãn `13272`/`28045`, không dùng Macro-F1). Ngưỡng kiểm chứng phân tầng random $\max_c|\Delta p_c|\le 0{,}005$.
- `donor_cv_fold` gán cho mọi tế bào donor train (mọi nhãn); bước phân loại **không** dùng fold này (không CV classifier).

### Cách kiểm chứng

- Donor không lặp giữa train/validation/test; mỗi donor train nằm ở fold-validation của đúng một fold.
- Bảng $m=1,\dots,7$ đầy đủ; $C_{train}\ne\emptyset$, $m_{\text{final}}\le 7$, tiêu chí train-only đạt.
- Mỗi random split: cùng tập lớp ở hai phía, $\max_c |p_{train}(c)-p_{val}(c)| \le 0{,}005$, **dùng cả 3 phần `donor_part` (`train`, `val`, `test`)** — tức toàn bộ 9 donor.

### Đầu ra (§6: seed, checksum, danh sách lớp, mã tế bào từng split)

- `tables/assignments.csv`: mỗi tế bào một dòng — `in_scope` (nhãn $\in C_{train}$), `donor_part`, `donor_cv_fold`, mỗi cột random `<RATIO>_s<seed>`: rỗng = ngoài random split, `T` = random train, `V` = random validation (**không còn cột fold CV trong nhánh random**).
- `donor_threshold_m.csv`, `donor_threshold_m_detail.csv`, `fold_threshold_m.csv`, `class_scope.csv`, `donor_cv_folds.csv`, `donor_cv_candidates.csv`, `donor_partition.csv`, `class_counts_by_part.csv`, `random_split_summary.csv`, `manifest.csv` (splitter, $q_{\max}$, $m_{\text{ref}}$, $m_{\text{final}}$, $m_f$, danh sách seed, rule lưu theo seed, $C_{train}$, sha256).

### Hạn chế

- Benchmark chỉ đại diện các lớp đủ độ phủ ở donor train, không đại diện toàn bộ 45 lớp (§4).
- $m_f=2$ chỉ là điều kiện tối thiểu, không chứng minh hai donor đủ đại diện biến thiên sinh học (§4).
- Random split để cùng donor ở train và validation nên kết quả có thể lạc quan hơn donor-held-out (§6); báo cáo mean ± SD qua 3 seed và từng seed riêng.
- Chỉ một donor validation, một donor test (§6); không bootstrap tế bào như quan sát độc lập.
