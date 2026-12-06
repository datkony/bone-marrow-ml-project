# Danh sách cần kiểm tra lại (đối chiếu Proposal_do_an_hoc_may_ban_cuoi_cung.md)

Cập nhật: 06/12/2026, theo bản cuối cùng. Mốc giữa kỳ 14/12, cuối kỳ 28/12 (§8.4).
Đánh dấu `[x]` khi có tệp đầu ra/commit, người phụ trách đã tự chạy và một thành viên khác đã rà soát (§8.4).
Quyết định của nhóm: bỏ K-Means; LinearSVC để cuối kỳ (§8.4 xếp trước giữa kỳ — lệch kế hoạch); notebook/script Colab không dùng; random split chỉ seed 30.

## 1. Tích hợp và chia sẻ

- [x] Gộp nhánh tích hợp (`Yen`, `Hoàng-Đạt`, `maitrang`) vào `main`.
- [x] Chia sẻ dữ liệu, embedding và mô hình totalVI qua Drive (link trong README, mục "Dữ liệu").
- [x] Tải lên Drive embedding/mô hình totalVI mới (n_latent 16/32/64) và điền Drive ID vào khối đầu `run.bat`.
- [x] Script `src/models/04_decisiontree.py`, `05_naivebayes.py`, `src/reduction/03_pca.py` (Trang) giữ để tham khảo, không dùng; 04/05 đang lỗi `KeyError` (`target_col`, `train_donors` không còn trong `configs/classification.yaml`) — không sửa.

## 2. Chia dữ liệu và benchmark lớp (§4, §6)

- [x] $C_{train}$ train-only: $m = q_{max}+2$, tập lớp từng fold với $m_f=2$, độ nhạy $m_f=3$ và ngưỡng 10/25/50 tế bào (bảng); `results/splits/`.
- [x] Donor CV: StratifiedGroupKFold/GroupKFold theo tiêu chí độ phủ, báo coverage từng fold.
- [x] Random split chỉ trong $C_{train}$ của 7 donor train, 4:1 / 7:3 / 6:4.
- [ ] Seed 42, 52 cho random split (kế hoạch §6; nhóm hiện chỉ chạy seed 30).
- [ ] Bảng 2a audit donor (Site, số tế bào, số lớp, phân bố lớp 9 donor) và thành viên khác kiểm tra (§6).
- [ ] So sánh Macro-F1 giữa $m_f=2$ và $m_f=3$ (tiêu chí nhạy ngưỡng §4).

## 3. Tiền xử lý và giảm chiều (§5.1, §5.2)

- [x] HVG `seurat_v3` trên counts; tiền xử lý fit train-only (Task tiền xử lý/totalVI).
- [x] PCA-90 (báo 80/95%), PC1–PC4 6 cặp trên mẫu chung, MI kNN k = 3/5/10, silhouette; `results/reduction/pca/`.
- [x] Độ nhạy HVG 1.000/3.000, target_sum 5.000/20.000, pseudocount CLR 0,5/2, cấu hình A/B cân bằng modality (§5.1); B khóa cho nhánh PCA.
- [x] So sánh Macro-F1 PCA-80/90/95 (§5.2): `results/classification/pca_dimension/` (tương đương, giữ PCA-90).
- [x] totalVI: chọn n_latent ∈ {16, 32, 64} bằng ELBO validation, PCA-latent Z-PC1–Z-PC4 (cặp theo cell_type/DonorID/Site + boxplot), hash trước/sau inference (Task totalVI).

## 4. Phân loại (§5.3, §6)

- [x] Dummy + Gaussian NB + Softmax–Logistic (Decision Tree cài sẵn, tắt) với lưới §5.3; raw / PCA-90 / totalVI (totalVI chỉ donor); Macro-F1 trên $C_{train}$ + coverage + Macro-F1_observed, $G_{F1,obs}$ outer + từng fold, cờ overfitting §6, bảng từng fold donor CV.
- [ ] LinearSVC (cuối kỳ).
- [x] Calibration Softmax–Logistic: Brier, log-loss, reliability diagram trên train-CV và donor validation (§5.3, §6).
- [x] Mở rộng lưới `C` (0,01 / 100) khi nghiệm ở biên (§5.3): tự động một lần (`expand_at_edge`); raw/totalVI vẫn ở biên 0,01 → giới hạn tìm kiếm.
- [ ] Learning curve cho mô hình tốt nhất trên random split, fit lại HVG/scaling/PCA theo subset (§6).
- [ ] Pilot K-NN vs Decision Tree (thời gian, RAM, Macro-F1) (§3).
- [ ] Distribution shift: TVD tỷ lệ lớp, PSI đặc trưng (§6).
- [x] totalVI trong CV: encoder đã thấy tế bào fold-validation (không nhãn) — đã ghi hạn chế (docs/classification.md); không train theo fold (ngoài ngân sách). Random split không chạy totalVI (B1).
- [ ] Đánh giá donor test 28045: chỉ sau khi khóa toàn bộ cấu hình (§6).

## 5. Thí nghiệm cuối kỳ

- [x] K-Means (§5.3): nhóm quyết định bỏ khỏi đồ án.
- [ ] Hồi quy (§6): teacher Softmax–Logistic OOF, Ridge + RandomForestRegressor, raw / PCA-1/3 / totalVI.

## 6. Bộ sản phẩm (§7.4, §8.4)

- [x] `HUONG_DAN.txt`, `run.bat` (Windows trọn gói), UI `app.py`, README cập nhật lệnh chạy. (UI đã bỏ)
- [x] Báo cáo (`report/report.tex`, thân 28 trang) và slide (`presentation/presentation.tex`, 10 phút) theo bản cuối cùng; còn nhóm điền bảng Phân công + tên GVHD.
- [ ] Test tự động tối thiểu (a)–(h) của §7 (hiện chỉ có kiểm chứng trong từng bước).
- [ ] Chạy thử `run.bat` trên máy Windows sạch.
