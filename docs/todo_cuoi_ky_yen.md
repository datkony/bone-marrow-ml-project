# Todo cuối kỳ – phần của Nguyễn Hải Yến (hạn 28/12/2026)

Đối chiếu `Proposal_do_an_hoc_may_ban_cuoi_cung.md` §8.1 (vai trò Yến: dữ liệu, totalVI inductive, DonorID/Site) và §8.4 giai đoạn 5–7. Lập 21/12/2026.
Việc của Đạt (LinearSVC, seed 42/52, hồi quy) và của Trang (Decision Tree, PCA d = 711) không nằm trong file này; chỉ ghi chỗ phần của Yến phụ thuộc vào chúng.

## 0. Hiện trạng sau giữa kỳ

| Hạng mục | Trạng thái | Bằng chứng |
|---|---|---|
| Audit AnnData/counts/metadata, data dictionary | xong | `data_audit_notes.md`, `results/eda/` |
| totalVI d = 16/32/64 trên 71.861 tế bào donor train, chọn theo ELBO donor validation | xong, chọn d = 16 (ELBO −1.379,7) | `results/reduction/totalvi/selected.json` |
| Log hội tụ, thời gian, RAM | xong; cả 3 cấu hình chạy hết 400 epoch, early stopping **chưa** kích hoạt (~100 phút/cấu hình, 3 tiến trình song song) | `checkpoints/totalvi/*/final/train_info.json`, `results/reduction/totalvi/tables/training.csv` |
| Reconstruction (Gayoso 2021), scIB, latent EVR, Z-PC1–4 | xong | `results/reduction/totalvi_eval/` |
| Frozen inference + state hash trên donor validation | xong (check trong bước `totalvi`) | `results/reduction/totalvi/report.md` |
| **Hạn chế đang công bố**: encoder train trên cả 7 donor train rồi dùng lại trong donor CV; random split không dùng totalVI | mở → việc A | `configs/classification.yaml` (`representations_by_protocol`) |

## A. totalVI inductive theo từng phần train (GĐ5, việc chính)

Mục tiêu §5.1/§6: encoder của mỗi fold/split chỉ học trên đúng phần train của nó ("train partition tương ứng"); phần validation chỉ đi qua encoder đã đóng băng. Dùng d = 16 đã khóa, cùng tham số train trong `configs/totalvi.yaml`; không chọn lại n_latent trong fold.

**A1. Phạm vi đã chốt (21/12/2026): chỉ 3 fold donor CV.** Random split giữ nguyên quyết định cũ: không dùng totalVI (encoder outer thấy tế bào random validation; vẫn ghi là hạn chế).

Fold lấy từ `results/splits/tables/donor_cv_folds.csv` (GroupKFold, 3 fold trên 7 donor train; số tế bào và site từ Bảng 2a, `data_audit_notes.md`). totalVI fit trên **mọi** tế bào của donor fold-train, không lọc theo `cell_type` (§5.1), giống mô hình outer.

| Mô hình | Donor fold-train (totalVI fit) | Tế bào fit | Donor fold-val (chỉ encode) | Tế bào val | Lớp C^(f) (m_f = 2) | Coverage fold-val |
|---|---|---:|---|---:|---:|---:|
| fold_0 | 10886, 11466, 12710, 16710, 18303, 19593 | 41.192 | 15078 (cả 4 site) | 30.669 | 42 | 95,2% (thiếu CD4+ T CD314+ CD45RA+, dnT) |
| fold_1 | 10886, 15078, 16710, 18303 | 50.875 | 11466 (site3), 12710 (site2), 19593 (site4) | 20.986 | 41 | 92,7% (thiếu CD4+ T CD314+ CD45RA+, ILC, Plasmablast IGKC−) |
| fold_2 | 11466, 12710, 15078, 19593 | 51.655 | 10886 (site1), 16710 (site2), 18303 (site1) | 20.206 | 39 | 100% |
| outer (đã có, giữ nguyên) | cả 7 donor train | 71.861 | 13272 (site4, donor validation) | 7.365 | 34 (C_train) | 100% |

Lưu ý:
- 3 mô hình mới, d = 16, cùng tham số `configs/totalvi.yaml` (400 epoch, early stopping 45, seed 30). Tối đa 2 mô hình song song (`n_jobs: 2`), tổng ≤ 8 lõi CPU (`max_cores: 8`, 4 luồng/tiến trình), fold thứ ba chạy sau → 2 lượt, ước lượng ~2–3 giờ (tuyến tính theo số tế bào từ lần train 71.861 tế bào ~100 phút; chưa đo).
- fold_0 đặt donor lớn nhất 15078 (30.669 tế bào, 4 site) vào validation: fold-train chỉ 41.192 tế bào và mất 3 site của 15078 ở các donor còn lại → chênh lệch giữa fold có thể lớn; báo cáo từng fold, không chỉ trung bình.
- HVG học lại trên donor fold-train (như raw/PCA ở cùng fold), nên mỗi fold có danh sách 2.000 gene riêng.

| # | Việc | Chi tiết | Đầu ra | Phụ thuộc |
|---|---|---|---|---|
| A2 | Bước mới `totalvi_folds` | Làm trước trong `bone_marrow_ml_complete.ipynb` mục 9.1 (đã có, smoke test 2 epoch đạt 12/12 check), sau đó chuyển sang `src/totalvi/step.py`; dùng lại `to_anndata`, `_fit`, `ckpt_dir`, `_state_hash`. Mỗi fold ở bảng trên: `Preprocessor` fit trên đúng tế bào donor fold-train → HVG riêng (`seurat_v3`) → counts HVG + 134 ADT → train d = 16 → encode fold-train + fold-val → `results/reduction/totalvi_folds/embeddings/fold_<k>.npz` (+ `hvg` để kiểm tra) | code + embeddings | A1 |
| A3 | Check trong bước | counts nguyên ≥ 0; đúng 2.000 HVG + 134 ADT; tế bào phần validation không nằm trong tập fit; không có donor 28045; loss hữu hạn; state hash không đổi sau inference; encode lại cho cùng z; ELBO phần validation hữu hạn | `report.md`, `checkpoint.json` | A2 |
| A4 | Cấu hình | `configs/totalvi.yaml`: khối `totalvi_folds` (`n_jobs: 2`, `max_cores: 8`: tối đa 2 mô hình song song, tổng ≤ 8 lõi CPU; fold lấy từ `assignments.csv`, không khai báo lại), tham số train dùng chung khối `train` | config | A1 |
| A5 | Nối vào phân loại | `src/classification/representations.py`: `RepresentationBuilder` chọn embedding theo fold donor CV thay vì một ma trận chung; outer donor split (fit 7 donor, val 13272) giữ mô hình d16 hiện có. `representations_by_protocol.random` giữ nguyên `[raw, pca]` | code | A2 |
| A6 | Smoke test | Chạy A2 với `max_epochs` nhỏ trên subset 10% (dùng `train_fraction`) để kiểm tra luồng + check trước khi chạy đầy đủ (§8.2 yêu cầu chạy thử nhỏ) | log | A2–A5 |
| A7 | Chạy đầy đủ | `python -m src.main --stage reduction --stage classification` (chạy qua đêm; `caffeinate -i` trên macOS) | `results/reduction/totalvi_folds/`, `results/classification/` | A6 |
| A8 | Tài liệu | `docs/totalvi_folds.md` (lý thuyết, § trích dẫn); sửa `docs/classification.md`, `docs/totalvi.md`; gỡ hạn chế B1 khỏi `CLAUDE.md` / README | docs | A7 |
| A9 | Phát hành mô hình | Upload mô hình/embedding mới lên Drive, thêm Drive id vào `run.bat` (§7.4), kiểm tra tải bằng gdown | Drive + `run.bat` | A7 |

**Trạng thái 21/12/2026:**
- Xong: A2, A3, A5 (trong notebook, mục 9.1 và `RepresentationBuilder`); A6 (smoke test 2 epoch, 12/12 check); phần train totalVI của A7 (`scripts/run_totalvi_folds.py`, 12/12 check, `results/reduction/totalvi_folds/`).
- Kết quả train: cả 3 fold chạy hết 400 epoch, early stopping chưa kích hoạt (best epoch 399 / 381 / 373). ELBO fold-val: fold_0 −1.096,1; fold_1 −1.207,5; fold_2 −1.095,6 (không so giữa fold: khác donor và số tế bào).
- Lưu ý khi báo cáo: lần chạy bị dừng một lần rồi train tiếp từ checkpoint (fold_0 từ epoch 367, fold_1 từ 292), nên cột `seconds` của hai fold này chỉ tính phần sau khi train tiếp và `loss_history` chỉ có các epoch sau đó; `seconds` của fold_2 tính cả lúc máy ngủ. Tốc độ thực ~7 s/epoch.
- A9 (21/12): connector Google Drive chỉ nhận tệp ≤ ~7 MB, 6 tệp fold (9,7–11 MB) không tải lên được; thư mục Drive nhóm thuộc tài khoản khác (không thêm tệp được). Đã thêm `ID_FOLD_EMB_0..2`, `ID_FOLD_MODEL_0..2` = `TODO` vào `run.bat` và dòng tương ứng trong README → **cần tải tay** 6 tệp lên thư mục `TotalVI Folds` của nhóm (chia sẻ "bất kỳ ai có liên kết"), điền ID, kiểm tra bằng gdown.
- B2 xong (21/12): `scripts/run_classification_totalvi_folds.py` → `results/classification/classification_totalvi_folds/` (7/7 check). Cùng `ClassificationStep`, chỉ thay encoder trong fold CV. So với encoder chung (`results/classification/`):

  | | Encoder chung (cũ) | Encoder theo fold (mới) |
  |---|---|---|
  | Gaussian NB: cấu hình chọn | `var_smoothing` 1e-8 | 1e-7 (3 mức bằng điểm nhau, chọn theo quy tắc hòa) |
  | Gaussian NB: CV Macro-F1 | 0,573 ± 0,039 | 0,561 ± 0,031 (Δ −0,012; giảm ở cả 3 fold: −0,013 / −0,002 / −0,021) |
  | Gaussian NB: donor validation 13272 | 0,712 | 0,712 |
  | Softmax–Logistic: cấu hình chọn | `C` 0,01 (mở rộng biên), balanced | `C` 1, balanced |
  | Softmax–Logistic: CV Macro-F1 | 0,571 ± 0,030 | 0,570 ± 0,037 (Δ theo từng cấu hình lưới −0,011 … +0,007; theo fold −0,023 … +0,022) |
  | Softmax–Logistic: donor validation 13272 | 0,690 | 0,678 (do đổi `C`; cờ overfitting vẫn bật, gap 0,096) |

  Kết luận: rò rỉ do encoder đã thấy fold-val làm CV Macro-F1 cao hơn tối đa ~0,01 (trung bình); với Softmax–Logistic nó đổi cấu hình được chọn. Encoder theo fold là kết quả chính cho totalVI trong donor CV.
- Còn: chuyển sang `src/` (A2, A4, A5) để `python -m src.main` dùng encoder theo fold; A8; tải tay A9.

## B. Tổng hợp ELBO, reconstruction, giới hạn batch/donor (GĐ5)

| # | Việc | Chi tiết | Đầu ra |
|---|---|---|---|
| B1 | Bảng theo fold | ELBO trên phần validation, NLL tái tạo gene/protein, số epoch, có early stop không, thời gian, peak RAM của từng mô hình A2 | `tables/training.csv`, `tables/validation_elbo.csv` |
| B2 | So sánh encoder chung và encoder theo fold | Macro-F1 totalVI trên donor CV trước/sau inductive; nêu mức rò rỉ đã gỡ | đoạn trong report ch5 |
| B3 | Hội tụ | Nêu rõ: 400 epoch theo §5.1, early stopping chưa kích hoạt, validation loss chưa tăng lại → chưa xác nhận hội tụ (không đổi `max_epochs` sau khi đã khóa) | report ch4 |
| B4 | Giới hạn batch/donor | `batch_key=None` (§5.1): latent có thể mang hiệu ứng donor/site; dẫn kết quả scIB (batch metrics) đã có | report ch4, ch6 |

## C. Hồi quy teacher score (GĐ6, phần hỗ trợ Đạt)

| # | Việc | Chi tiết | Phụ thuộc |
|---|---|---|---|
| C1 | Báo Đạt | totalVI inductive chỉ có ở donor split (A1); hồi quy trên random split không có totalVI (hoặc dùng encoder outer kèm ghi rõ rò rỉ) | Đạt thiết kế hồi quy |
| C2 | Giao latent | Hàm đọc embedding theo fold dùng chung với phân loại (A5); không train thêm mô hình riêng cho hồi quy | A7 |
| C3 | Log tài nguyên | ELBO, reconstruction, thời gian, RAM, trạng thái hội tụ của các mô hình được dùng (lấy từ B1) | B1 |

## D. Donor test 28045 (chỉ sau khi nhóm khóa toàn bộ cấu hình, §6)

| # | Việc | Chi tiết |
|---|---|---|
| D1 | Frozen encode | Encode donor 28045 bằng encoder d16 của outer donor train (HVG của train); kiểm tra state hash trước/sau không đổi; lưu `z_test` |
| D2 | Bàn giao | Đưa `z_test` cho bước đánh giá test của Đạt; không dùng kết quả test để chỉnh bất kỳ tham số nào |

## E. Kiểm tra tự động (§7.5, phần liên quan totalVI)

| # | Việc | Chi tiết |
|---|---|---|
| E1 | Test (f) | `tests/test_frozen_totalvi.py`: nạp mô hình, hash `state_dict` → `get_latent_representation` trên hold-out → hash không đổi; z giống nhau khi encode lại |
| E2 | Test (b), phần totalVI | Thứ tự HVG/ADT của AnnData hold-out khớp danh sách lúc train (`var_names`, cột protein) |

## F. Dữ liệu, DonorID/Site (§6, §8.1)

| # | Việc | Chi tiết | Trạng thái |
|---|---|---|---|
| F1 | Bảng 2a donor–site–class 9 donor | Còn chờ một thành viên khác kiểm tra chéo (ma trận §8.1: Đạt) | chờ Đạt |
| F2 | Dịch chuyển phân bố donor validation so với train (§6) | (i) TVD tỷ lệ lớp: **đã có** trong Bảng 2a (13272 so với train: 0,385). (ii) PSI từng đặc trưng (2.134, sau chuẩn hóa): **chưa làm** — 10 bin theo phân vị train áp nguyên cho hold-out, gộp bin trùng ranh giới, epsilon 1e-6, độ nhạy 5/10/20 bin; báo median, P95, số feature không tính được, phân bố theo modality RNA/ADT. Chỉ mô tả, không dùng ngưỡng để kết luận nguyên nhân. Kế hoạch không ghi người làm; gần nhất với "phân tích DonorID/Site" của Yến → **nhóm xác nhận** | chưa giao |

## G. Báo cáo và slide (GĐ7)

| # | Việc | Vị trí |
|---|---|---|
| G1 | Dữ liệu, audit, donor/site | `report/chapters/ch3_du_lieu.tex` §3.1 |
| G2 | totalVI: lý thuyết, giao thức inductive theo fold | `ch2_ly_thuyet.tex` §totalVI; `ch4_giam_chieu.tex` §4.2 |
| G3 | Kết quả totalVI theo fold (B1–B4), totalVI trong phân loại | `ch4_giam_chieu.tex`, `ch5_phan_loai.tex` (phối hợp Đạt) |
| G4 | Hạn chế sinh học/donor/site; gỡ hạn chế "encoder thấy fold-val" nếu A xong | `ch6_ket_luan.tex` §Hạn chế |
| G5 | Slide totalVI | `presentation/presentation.tex` |
| G6 | Đọc toàn bộ báo cáo, góp ý | cả nhóm |

## H. Kiểm tra chéo và phát hành (§8.1, GĐ7)

| # | Việc |
|---|---|
| H1 | Rà soát phần của Đạt: split/CV, classifier, teacher–student, hồi quy (ma trận §8.1: "Yến hoặc Trang") |
| H2 | Rà soát phần của Trang: tiền xử lý, PCA, hình/bảng (ma trận §8.1: Yến) |
| H3 | Chạy lại toàn bộ `python -m src.main`, 0 check fail; chạy `run.bat` trên Windows sạch / Colab |
| H4 | Gói nộp không chứa `data/`, `checkpoints/`, cache; tag/commit phát hành |

## Lịch đề xuất

| Ngày | Việc |
|---|---|
| 21–22/12 | C1 (báo Đạt), A2–A6, E1–E2 |
| 22–23/12 | A7 chạy qua đêm; F2 nếu được giao |
| 24/12 | B1–B4, C2–C3, A8–A9 |
| 25–26/12 | G1–G5, H1–H2 |
| 27/12 | D1–D2 (khi nhóm mở test), H3–H4 |
| 28/12 | Nộp |

## Cần nhóm quyết định

1. ~~Phạm vi train lại totalVI~~ → đã chốt: 3 fold donor CV (A1).
2. Báo Đạt: hồi quy trên random split không có totalVI inductive (C1).
3. Ai làm PSI (F2-ii).
