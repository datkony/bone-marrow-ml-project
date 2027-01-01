# Danh sách kiểm tra đối chiếu đề cương cuối cùng (v2.0)

Cập nhật: 30/12/2026 theo `Proposal_do_an_hoc_may_ban_cuoi_cung.md` (bản cuối cùng) và
`project_protocol.md` v2.0 (25/12/2026 — nguồn quy tắc thay thế mọi v1.0). Các checklist cũ
(`docs/todo_giua_ky.md`, 06/12/2026) chỉ còn giá trị lịch sử.

Quy ước: `[x]` = có artifact/commit và tự kiểm chứng đạt (vẫn chờ reviewer độc lập theo §8.4);
`[ ]` = chưa xong hoặc chưa đạt cổng G0–G6; **[KHÁC]** = đầu việc của thành viên khác cần thực hiện lại.

## Giai đoạn 0 — Giao thức và môi trường

- [x] **Đạt:** `project_protocol.md` v2.0 — hai nhánh độc lập, random 3 seed (30/42/52) trên 9 donor,
  chỉ totalVI được CV, không CV classifier/regressor/PCA/K-Means, chỉ số chính Macro-F1.
- [x] **Yến:** `data_audit_notes.md`, `results/eda/integrity/report.md` (19/19),
  `results/eda/audit/report.md` (7/7) — xác nhận nguồn counts, 36 tên trùng GEX↔ADT, data dictionary.
- **[KHÁC — Trang]** Repository/hướng dẫn/Colab: `README.md`, `HUONG_DAN.txt`, `HUONG_DAN_NOTEBOOK.txt`,
  `run.bat` còn mô tả giao thức v1 (seed 30, 7 donor random, CV classifier, 34 lớp, bỏ K-Means,
  LinearSVC để cuối kỳ); cần cập nhật theo v2.0 và notebook `bone_narrow_ml_complete.nb`.

## Giai đoạn 1 — Audit, benchmark và tiền xử lý (G0, G1)

- [x] **Đạt:** `configs/splits.yaml`, `src/data/splits.py`, `docs/splits.md` và `results/splits/`
  (22/22 kiểm chứng, chạy lại 30/12/2026): bảng m=1..7 và bảng fold chỉ từ fold-train,
  `m_final = 5` chọn từ tiêu chí train-only (mỗi lớp ≥ 200 tế bào, giữ ≥ 95%),
  `|C_train| = 34`, 9 random split (4:1/7:3/6:4 × seed 30/42/52) trên toàn bộ 9 donor, không CV.
- [x] **Yến:** Bảng 2a donor–site–class đầy đủ 9 donor (`results/eda/audit/tables/bang_2a_donor_site_class.csv`,
  không ô "Chờ audit"), data dictionary 38 trường; căn cứ giữ 13272/28045 trong `data_audit_notes.md`.
- **[KHÁC — Trang]** G1 tiền xử lý: `results/reduction/preprocessing/report.md` ghi rõ độ nhạy
  1.000/3.000 HVG, target_sum 5.000/20.000, pseudocount 0,5/2 và A/B **chưa làm ở bước này**;
  `docs/preprocessing_sensitivity.md`, `docs/modality_weighting.md`, `docs/pca_dimension.md`
  vẫn dùng donor CV 3 fold cho classifier (v2.0 cấm CV ngoài totalVI) → phải chạy lại độ nhạy
  trên validation của nhánh tương ứng, không CV, trước khi khóa G1.
- **[KHÁC — Cả nhóm]** Pilot 10%/25% của 7 donor train + đối chứng Decision Tree–K-NN
  (5.000 train / 1.000 query, cùng seed/feature), lưu cell ID, thời gian, peak RAM/GPU, phần cứng
  và ước lượng chi phí vào `results/logs/resource_benchmark.csv` (hiện chưa có); `configs/totalvi.yaml`
  ghi "bỏ pilot §8.4" — lệch GĐ1 và G0 (khóa split khi chưa có pilot).

## Giai đoạn 2 — PCA, totalVI và classifier baseline (G2, G4)

- [x] **Đạt:** `src/classification/{data,representations,models,step,kaggle}.py`,
  `configs/classification.yaml`, `docs/classification.md`, `results/classification/report.md`
  (22 set / 63 cấu hình từ 12 notebook Kaggle, 9/9 kiểm chứng): bốn classifier + Dummy,
  `lbfgs` multinomial (sklearn 1.8.0), chọn trên validation của từng nhánh, **không CV**,
  totalVI chỉ nhánh donor, lưu artefact theo seed. `decision_tree`/`gaussian_nb` tắt theo quyết định
  thay thế bằng 12 notebook đã chạy → vẫn phải bật/chạy bởi Trang (xem GĐ5).
- [x] **Trang (hiện có):** PCA-90, EVR 80/90/95%, PC1–PC4, 6 cặp scatter, MI, silhouette
  (`results/reduction/pca/report.md`, 2/2); EVR công thức đã rà soát đúng (§5.2).
- **[KHÁC — Yến]** G2 totalVI chưa đạt: `configs/totalvi.yaml` và `src/totalvi/step.py` huấn luyện
  **một lần trên cả 7 donor train**, chọn `n_latent` bằng ELBO trên donor validation 13272;
  v2.0/§8.4 GĐ2–3 yêu cầu **donor CV 3 fold trên 7 donor train + cell-fold trong 13272**,
  chọn theo ELBO trung bình trên fold-validation, ghi log hội tụ/API/version/frozen inference/state hash.
- **[KHÁC — Trang]** Decision Tree và Gaussian NB chưa có kết quả v2.0 (config tắt;
  `src/models/04_decisiontree.py`, `05_naivebayes.py` lỗi `KeyError` và bị loại khỏi pipeline).

## Giai đoạn 3 — Trực quan hóa, K-Means và rà soát (G3)

- [x] **Đạt:** rà soát EVR (`\mathrm{EVR}(d)=\sum_{j\le d}\lambda_j/\sum_j\lambda_j`),
  công thức Macro-F1 trên `labels=C_train`, `zero_division=0`, gap $G_{F1,obs}$, calibration,
  và kiểm soát rò rỉ (`docs/classification.md`, `docs/splits.md`, `results/classification/report.md`).
- **[KHÁC — Trang]** K-Means chưa triển khai (`src/clustering/` chỉ có `.gitkeep`): cần chạy trên
  raw/PCA/totalVI (totalVI chỉ donor), chọn k bằng elbow + 3 metric nội tại trên train,
  Silhouette trên 3.000 cell ID chung, 3 seed cho cấu hình cuối, NMI/purity/entropy, **không dùng nhãn**
  để fit/chọn k; trực quan hóa đầy đủ và cập nhật hình/bảng.
- **[KHÁC — Yến]** Tổng hợp latent totalVI theo fold-validation (hiện `results/reduction/totalvi_eval/`
  dùng embedding train-once), PCA trên latent để tính latent-space EVR và trực quan hóa 4 trục đầu.
- [x] **Đạt (một phần):** `results/classification/figures/` đã gộp 47 ảnh theo set;
  **[KHÁC — Trang]** đối chiếu caption/legend và làm mới hình báo cáo/slide theo kết quả v2.0.

## Giai đoạn 4 — Bộ sản phẩm giữa kỳ

- [x] **Đạt:** phần bài toán/lý thuyết Softmax–Logistic & Linear SVM, thiết kế split, chỉ số,
  baseline và kết quả phân loại v2.0 trong `report/chapters/ch2_ly_thuyet.tex`, `ch5_phan_loai.tex`,
  `ch7_ket_luan.tex` và các slide tương ứng; tích hợp mã bốn classifier + config + lệnh chạy.
- **[KHÁC — Trang]** `HUONG_DAN.txt`/`README.md` còn v1; biên dịch lại `report/report.pdf` và
  `presentation/presentation.pdf` sau khi cập nhật số liệu và hình của Yến/Trang; rà soát caption/legend.
- **[KHÁC — Yến]** Kiểm tra notebook totalVI và khả năng tái chạy theo hướng dẫn.
- **[KHÁC — Cả nhóm]** Chạy thử trên môi trường sạch (Windows/Colab), review chéo G0–G4,
  tạo tag/commit phát hành; `docs/todo_giua_ky.md` và các báo cáo chương của Yến/Trang còn số liệu v1.

## Giai đoạn 5–7 (xem tiếp khi sang Work II)

- [ ] GĐ5: hoàn thiện phân loại 4 classifier + totalVI donor CV; distribution shift (TVD, PSI),
      learning curve, regularization; chốt bảng mean ± SD 3 seed.
- [ ] GĐ6: `configs/regression.yaml` đang rỗng; triển khai teacher Softmax (fit một lần trên train
      partition, target train = in-sample), Ridge/RandomForestRegressor trên raw/PCA-711/totalVI.
- [ ] GĐ7: gộp toàn bộ mã vào một notebook `bone_narrow_ml_complete.nb`, kiểm tra tái lập, PDF/slide cuối.

## Cổng nghiệm thu

| Cổng | Trạng thái hiện tại |
|---|---|
| G0 | Chưa khóa đầy đủ: Bảng 2a và audit 36 trùng đã xong (Yến), nhưng fold coverage/pilot chưa đạt yêu cầu đầy đủ |
| G1 | Chưa khóa: sensitivity tiền xử lý v2.0 + pilot `resource_benchmark.csv` của nhóm còn thiếu |
| G2 | Chưa khóa: totalVI donor CV + cell-fold của Yến chưa có; DT/GNB của Trang chưa có kết quả v2.0 |
| G3 | Chưa khóa: K-Means (elbow, 3 internal metrics, stability) của Trang chưa có |
| G4 | Chưa khóa: chọn cấu hình trên validation v2.0 đã đạt cho 3 mô hình bật; chờ DT/GNB và review chéo |
| G5–G6 | Chưa bắt đầu |
