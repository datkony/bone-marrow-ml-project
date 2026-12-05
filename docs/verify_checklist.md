# Danh sách cần kiểm tra lại (đối chiếu Proposal_hoan_thien_ke_hoach_va_phan_cong3.md)

Cập nhật: 05/12/2026, trên nhánh tích hợp `Yen` + `Hoàng-Đạt` + `maitrang`. Mốc giữa kỳ 14/12, cuối kỳ 28/12 (§8.4).
Đánh dấu `[x]` khi có tệp đầu ra/commit, người phụ trách đã tự chạy và một thành viên khác đã rà soát (§8.4, điều kiện hoàn thành).

## 1. Tích hợp và chia sẻ

- [ ] Đưa nhánh tích hợp lên `main` (cần quyền push hoặc pull request). Người phụ trách: Đạt (§8.4 GĐ4 "tích hợp mã nguồn").
- [ ] Chia sẻ embedding totalVI cho nhóm: `results/reduction/totalvi/embeddings/d{30,50,100}.npz` bị `.gitignore` nên chưa từng được push. Chọn một cách: gửi qua Drive, hoặc mỗi máy tự chạy `python -m src.main` (~2 giờ CPU, mô hình cuối giữ ở `checkpoints/totalvi/*/final/`).
- [ ] Notebook của Trang (`03_pca`, `04_decisiontree`, `05_naivebayes`) và pipeline cùng đọc khối `pca` trong `configs/pca.yaml`; kiểm tra notebook vẫn chạy sau khi gộp.

## 2. Phân loại (§5.3, §6.2, Bảng 3 TN3, TN5, TN6; GĐ2, GĐ5)

- [ ] RBF SVM chưa có; thiếu mô hình nhóm 3 nên chưa đạt "ít nhất một mô hình cho mỗi nhóm" (GĐ5). Người phụ trách: Yến + Đạt.
- [ ] GaussianNB nằm trong notebook, chưa vào pipeline phân loại; chạy trên raw và PCA-90 (không phải d ∈ {30, 50, 100}), chưa có totalVI. Người phụ trách: Trang.
- [ ] Decision Tree và MLP không thuộc bộ cơ sở GaussianNB / Logistic Regression / RBF SVM (§5.3 cho phép chọn lại): nhóm cần chốt bộ ba classifier cho bảng chính.
- [ ] totalVI trong phân loại chỉ chạy được cho split donor; random split bị bỏ qua vì embedding chỉ phủ donor train + validation.
- [ ] §6.2: biểu diễn "không dùng lại giữa các fold có train khác nhau". Embedding totalVI hiện học trên cả 7 donor train rồi dùng cho GroupKFold chọn d và tuning, nên encoder đã thấy tế bào fold-validation. Cần train lại totalVI theo fold/split (chi phí ~1–2 giờ CPU mỗi lần) hoặc ghi rõ hạn chế.
- [ ] Seed random split: code dùng 30/42/52, §6.2 ghi {0, 1, 2}. Đổi sẽ làm thay đổi mọi random split.
- [ ] Đánh giá donor test 28045: chỉ chạy sau khi khóa cấu hình (§6).

## 3. Thí nghiệm chưa làm

- [ ] TN4 phương thức RNA / ADT / kết hợp (Bảng 3): chưa có.
- [ ] TN7 K-Means (§5.3, §6.2): chỉ có bản sơ bộ trong notebook của Trang (k = 2–33, trên PCA). Còn thiếu lưới k {10, 20, 33, 40, 50}, chạy trên totalVI, purity/entropy/homogeneity/completeness/V-measure, Silhouette trên cùng 5.000 tế bào giữa các biểu diễn.
- [ ] TN9 hồi quy (GĐ6): chưa bắt đầu (`configs/regression.yaml`, `scripts/run_regression.py` rỗng); thiếu teacher score, Ridge + RandomForestRegressor, pilot totalVI 711 chiều.

## 4. Giảm chiều

- [ ] Bỏ ΔNLL hoán vị, chọn 6 chiều và 15 cặp scatter của totalVI là quyết định của nhóm, lệch §5.2: cần xin xác nhận của giảng viên (§6.2 "ghi rõ quyết định giảng viên trước khi thay thiết kế").
- [ ] totalVI chưa xác nhận hội tụ: cả 3 cấu hình chạy hết 400 epoch, early stopping không kích hoạt (`results/reduction/totalvi/report.md`).
- [ ] `results/reduction/pca/tables/plot_sample_cells.csv` (5.000 tế bào) được hứa dùng chung cho totalVI (§5.2, §6.2) nhưng chưa bước nào dùng.
- [ ] Sửa bước PCA theo kết quả rà soát: chữ đè/nhãn bị cắt ở hình scree và heatmap; bảng màu 33 lớp khó phân biệt; caption scree/boxplot; bỏ hai câu diễn giải tự đặt (K-Means, "cần bộ phân loại có giám sát"); diễn giải thêm η²_H; ghi rõ không chuẩn hóa điểm PC (§6.2); header report ghi 90.261 × 14.087 thay vì 68.539 × 2.134. Có thể bỏ hình 15 cặp theo Site và heatmap η²/MI (không bắt buộc).
- [ ] Notebook PCA của Trang dùng HVG `seurat_v3` và chọn số PC theo EVR 90%, khác §5.1/§5.2 (HVG theo độ phân tán, d ∈ {30, 50, 100}); trùng với bước PCA của pipeline. Nhóm chốt dùng một bản.
- [ ] DBSCAN, UMAP, kNN purity (notebook/hình của Trang) không có trong đề cương (§5.3: "chỉ dùng K-Means").

## 5. Bộ sản phẩm giữa kỳ (GĐ4, hạn 14/12)

- [ ] Báo cáo (`report/report.tex`) và slide (`presentation/presentation.tex`) chưa cập nhật từ 20/11.
- [ ] `HUONG_DAN.txt` (tạo môi trường, đặt dữ liệu, cấu trúc thư mục, cách chạy) chưa có; README cần lệnh chạy lại kết quả.
- [ ] Tệp đầu ra theo tên trong kế hoạch: `data_audit_notes.md`, `preprocessing_spec.md`, `evaluation_protocol.md` chưa có (nội dung phần lớn đã nằm trong `docs/` và `results/eda/`).
- [ ] `project_protocol.md` mâu thuẫn với đề cương chính: sửa hoặc ghi rõ không dùng.
- [ ] Chạy thử gói bàn giao trên máy khác/môi trường sạch (Windows là môi trường mặc định).
