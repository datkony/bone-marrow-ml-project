# Todo giữa kỳ (hạn 14/12/2026) — LƯU TRỮ LỊCH SỬ, ĐÃ BỊ THAY THẾ

> Tài liệu này phản ánh kế hoạch v1 (06/12/2026: seed 30, CV classifier, 7 donor random, bỏ K-Means).
> Mọi quy tắc hiện hành lấy từ `project_protocol.md` v2.0 (25/12/2026) và
> [`docs/verify_checklist.md`](verify_checklist.md) (30/12/2026). Không dùng số liệu/trạng thái ở file này để báo cáo.

Đối chiếu `Proposal_do_an_hoc_may_ban_cuoi_cung.md` §8.4, giai đoạn 0–4. Cập nhật 06/12/2026.
Yêu cầu giữa kỳ của học phần: giảm chiều + trực quan hóa; phân loại hoặc hồi quy xong ít nhất 2 mô hình. Quyết định của nhóm: bỏ K-Means; giữa kỳ chạy GaussianNB + Softmax–Logistic (+ Dummy); Decision Tree có code nhưng tắt trong config; LinearSVC để cuối kỳ (đề cương §8.4 GĐ2, GĐ4 ghi bốn classifier trước giữa kỳ: ghi rõ lệch kế hoạch); random split chỉ dùng seed 30; notebook giữ lại nhưng không dùng; bỏ pilot 10%/25% và đối chứng K-NN (GĐ1); độ nhạy + A/B làm cho giữa kỳ; báo cáo và slide làm sau bước review (#18–20).

| # | Việc | § | Người/agent | Phụ thuộc | Trạng thái |
|---|---|---|---|---|---|
| 1 | Tiền xử lý HVG `seurat_v3`; train lại totalVI `n_latent` 16/32/64, chọn theo ELBO validation | §5.1, §5.2 | Task 1 | — | xong (400 epoch cả 3, chưa early stop; chọn d = 16, ELBO −1.379,7; 0 check fail) |
| 2 | Upload embedding + mô hình d16/32/64 lên Drive, cập nhật README | §7.4 | Task 1 | 1 | xong (6 file trên Drive, link trong README; `selected.json` nằm trong git) |
| 3 | totalVI: latent-space EVR (PCA trên latent), trực quan hóa 4 trục đầu, reconstruction score | §5.2, GĐ3 | Task 1 | 1 | xong (Z-PC đạt 90%: 14/18/18) |
| 4 | Splits `C_train` (m = q_max + 2), StratifiedGroupKFold, random split trong 7 donor train | §4, §6 | Task 2 | — | xong (34 lớp, GroupKFold, q_max 3, m 5) |
| 5 | PCA theo EVR 90% (báo 80/95), PC1–PC4 sáu cặp | §5.2 | Task 2 | 1 (Preprocessor) | xong; sau khóa B (#18): d90 = 1.347; 80%: 838; 95%: 1.657 (A cũ: 1.586 / 1.251 / 1.789) |
| 6 | Phân loại Dummy + GaussianNB + Softmax–Logistic (Decision Tree tắt, LinearSVC cuối kỳ), chọn siêu tham số bằng CV | §5.3, §6 | Task 2 | 4, 5 | xong (chạy đầy đủ ở #10/#18; DT tắt) |
| 7 | Ghi hạn chế: encoder totalVI học trên cả 7 donor train rồi dùng lại trong CV | §6 | Task 2 | — | xong |
| 8 | UI Streamlit (chọn config, chạy từng giai đoạn, xem kết quả), `run.bat`, `HUONG_DAN.txt` | §7.3, §7.4 | Task 2 | — | xong (Drive ID d16/32/64 = TODO) (UI đã bỏ) |
| 9 | Audit: bảng donor–site–class 9 donor, data dictionary, `data_audit_notes.md` | GĐ0, GĐ1 | Task 3 | — | xong (0 check fail; chờ thành viên khác kiểm tra chéo Bảng 2a) |
| 10 | **Chạy phân loại trên totalVI** (n_latent đã chọn; donor + random split) | §5.3 | điều phối | 1, 6 | xong; chạy lại sau review (#18): donor LR raw 0,776, LR PCA-B 0,765, NB totalVI 0,712; random chỉ raw/PCA |
| 11 | Điền Drive id d16/32/64 vào `run.bat` | §7.4 | điều phối | 2, 8 | xong (đã kiểm tra tải bằng gdown khớp từng byte) |
| 12 | Phân tích độ nhạy: HVG 1.000/2.000/3.000, pseudocount 0,5/1/2, target sum 5.000/10.000/20.000 | §5.1, GĐ1 | Task 4 | 1, 6 | xong (6/6 check; 6 biến thể đều tương đương baseline, \|Δ\| ≤ 0,01) |
| 13 | Đối chứng A/B cân bằng hai modality RNA/ADT | §5.1 | Task 4 | 1, 6 | xong (B +0,037 Macro-F1, 3/3 fold) → nhóm khóa B cho nhánh PCA, raw giữ A (#18) |
| 14 | Pilot 10%/25% train, đối chứng Decision Tree vs K-NN (5.000 train / 1.000 query) | GĐ1 | Task 4 | 6 | bỏ (quyết định nhóm); `TotalVIPilotStep` giữ code, gỡ khỏi `src/main.py` |
| 15 | Chạy lại toàn bộ `python -m src.main`, 0 check fail | GĐ4 | điều phối | tất cả | xong (lần chốt sau review: 94/94 check, `results/runs/20261206_113706/run.yaml`) |
| 16 | Commit + push | — | điều phối | 15, 18–20 | chờ user chọn nhánh (`main` hay `Yen`) |
| 17 | Chạy thử `run.bat` trên Windows sạch | GĐ4 | nhóm | 8, 11 | chờ (cần máy Windows) |
| 21 | Test + review UI/UX (`app.py`, `run.bat`) bằng skill `codex`; sửa theo feedback | §7.3 | điều phối (codex) | 8 | xong (Codex FAIL → đã sửa 6 P1 + P2 rẻ; AppTest đạt; run.bat chưa chạy trên Windows) (UI đã bỏ) |
| 18 | Review độc lập toàn bộ kết quả, feedback điều chỉnh mô hình; áp dụng điều chỉnh rồi chạy lại phần bị ảnh hưởng | GĐ4 | Task 5 (review) | 15 | xong (`.agents/review/review.md`; áp dụng B1, I1–I9 + minor; chạy lại `caffeinate -i python -m src.main`, 0 check fail, `results/runs/20261206_113706/run.yaml`). Còn: B2 báo cáo/slide (#19–20), M8 commit trước lần chạy chốt, M10 chốt cấu hình cuối, M11 Macro-F1 m_f = 3 |
| 19 | Báo cáo LaTeX `report/report.tex` theo template `KLTN_Diabetes_NĐQ.zip` (Times New Roman 13pt theo yêu cầu môn, lề trái 2,5 cm, thân < 30 trang), xuất PDF | §7.1 | 6 agent chương + tích hợp | 18 | xong (61 trang, thân 28; còn: nhóm điền 3 ô Phân công, tên GVHD) |
| 20 | Slide Beamer `presentation/presentation.tex` bằng skill `latex-slides`, xuất PDF | §7.2 | Task 7 (slide) | 18 | xong (10 phút: 9 slide nội dung + phụ lục A1–A11) |
