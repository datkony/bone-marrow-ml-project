# Ghi chú audit dữ liệu

Đầu ra GĐ0 "xác nhận nguồn dữ liệu, cấu trúc AnnData …; đầu ra `data_audit_notes.md`" và GĐ1 "data dictionary", "bảng
donor–site–class cho cả 9 donor" (`Proposal_do_an_hoc_may_ban_cuoi_cung.md` §8.4); điền Bảng 2a của §6. Mọi số liệu dưới
đây sinh tự động bởi `python -m src.main` (giai đoạn `eda`); nếu lệch, bảng CSV là nguồn đúng.

| Nội dung | Nguồn sinh tự động |
|---|---|
| Bảng 2a donor–site–class | [`results/eda/audit/tables/bang_2a_donor_site_class.csv`](results/eda/audit/tables/bang_2a_donor_site_class.csv), [báo cáo](results/eda/audit/report.md) |
| Data dictionary (`X`, `layers`, `obsm`, `uns`, `obs`, `var`) | [`results/eda/audit/tables/data_dictionary.csv`](results/eda/audit/tables/data_dictionary.csv) |
| Schema, giá trị thiếu, counts hợp lệ, 36 tên trùng, nguồn gốc `X` | [`results/eda/integrity/report.md`](results/eda/integrity/report.md) |
| Bảng chéo donor × site, lớp × donor, lớp × site (kèm heatmap) | [`results/eda/labels/report.md`](results/eda/labels/report.md) |

## 1. Nguồn dữ liệu

NeurIPS 2021 Open Problems — Bone Marrow CITE-seq (`uns['dataset_id']` = `openproblems_bmmc_cite`, GRCh38, người), GEO
GSE194122, tệp `GSE194122_openproblems_neurips2021_cite_BMMC_processed.h5ad` (§4). Đường dẫn: `configs/data.yml`;
checksum sha256 của tệp ghi trong `results/runs/<thời điểm>/run.yaml`.

## 2. Cấu trúc AnnData

- 90.261 tế bào × 14.087 feature: 13.953 GEX + 134 ADT, tách bằng `var['feature_types']`; 45 `cell_type`, 9 `DonorID`,
  4 `Site`, 0 giá trị thiếu ở ba trường này (khớp §4 Bảng 1).
- `layers['counts']`: UMI counts thô, số nguyên ≥ 0, hữu hạn ở cả hai modality → nguồn duy nhất cho tiền xử lý và totalVI (§5.1).
- `X` do nhà cung cấp xử lý, **không** phải log-normalize: GEX `X` = counts / `obs['GEX_size_factors']` (chưa log);
  ADT `X` = log1p(counts / trung bình nhân trên 134 ADT + 6 isotype). Đã kiểm chứng ở bước `integrity` (19/19 đạt) → không dùng `X`.
- 36 tên trùng là va chạm GEX↔ADT (hai phép đo khác nhau), không có trùng trong cùng modality → giữ khóa `modality:tên` (§4).
- `obsm` (PCA/UMAP của nhà cung cấp, isotype controls) tính trên mọi tế bào, gồm donor validation/test → không dùng.
- `obs['is_train']` là phân chia của cuộc thi NeurIPS 2021, khác chia của nhóm: 13272 thuộc `test`/`iid_holdout` của cuộc
  thi, 28045 thuộc `train`/`iid_holdout` → không dùng.
- Predictor chính chỉ là counts RNA/ADT sau tiền xử lý; `cell_type` là đích; `DonorID`, `Site`, `batch`, `Samplename` và
  các trường cấp donor (tuổi, giới, BMI, …; đã kiểm hằng trong mỗi donor) không làm predictor (§4).

## 3. Bảng 2a — audit donor (từ `adata.obs`, cả 45 lớp)

| Donor | Vai trò | Site | Số tế bào | Số lớp quan sát | Các lớp chính (%) | TVD so với train* |
|---|---|---|---:|---:|---|---:|
| 10886 | Train | site1 | 4.978 | 41 | CD4+ T activated 17,0; CD14+ Mono 14,6; NK 9,2; CD4+ T naive 6,1; Reticulocyte 5,6 | 0,283 |
| 11466 | Train | site3 | 11.473 | 34 | CD14+ Mono 52,8; NK 10,8; CD4+ T activated 3,3; pDC 3,2; CD16+ Mono 3,1 | 0,424 |
| 12710 | Train | site2 | 5.584 | 30 | CD14+ Mono 23,2; Naive CD20+ B IGKC+ 11,3; Reticulocyte 10,4; Erythroblast 8,4; CD4+ T activated 6,5 | 0,308 |
| 15078 | Train | site1 (5.227); site2 (10.465); site3 (9.521); site4 (5.456) | 30.669 | 40 | CD14+ Mono 23,6; CD4+ T naive 8,9; CD4+ T activated 8,0; Erythroblast 7,2; Naive CD20+ B IGKC+ 5,4 | 0,180 |
| 16710 | Train | site2 | 9.122 | 34 | CD14+ Mono 28,1; NK 12,4; CD4+ T activated 11,1; NK CD158e1+ 8,1; CD16+ Mono 7,6 | 0,353 |
| 18303 | Train | site1 | 6.106 | 36 | Reticulocyte 15,2; CD8+ T naive 14,4; CD4+ T naive 13,6; CD4+ T activated 9,0; CD14+ Mono 5,1 | 0,420 |
| 19593 | Train | site4 | 3.929 | 33 | CD8+ T CD57+ CD45RO+ 18,9; CD14+ Mono 11,9; NK 6,8; CD8+ T CD57+ CD45RA+ 6,6; Naive CD20+ B IGKC+ 6,2 | 0,453 |
| 13272 | Validation | site4 | 7.365 | 36 | Naive CD20+ B IGKC+ 9,7; CD4+ T activated 9,2; NK 8,2; CD4+ T naive 6,4; CD8+ T naive 5,5 | 0,385 |
| 28045 | Test | site3 | 11.035 | 36 | CD14+ Mono 26,5; CD4+ T activated 4,9; Erythroblast 4,7; CD8+ T CD57+ CD45RA+ 4,1; G/M prog 4,1 | 0,236 |

\* Total variation distance (§6) giữa tỷ lệ lớp của donor và tỷ lệ lớp gộp 7 donor train (donor train: so với 6 donor train còn lại).

- Không donor nào giao nhau giữa ba vai trò; tổng 90.261 tế bào. 8/9 donor ở đúng một site; 15078 có mặt ở cả 4 site
  (batch s1d1, s2d1, s3d1, s4d1) nên site3/site4 của donor test/validation đều có trong train.
- Số liệu cũ "68.539 / 6.767 / 10.481" từng ghi ở §6 Bảng 2 thực ra là số tế bào thuộc 33 lớp của quy tắc cũ ≥7/9 donor
  (cột `so_te_bao_pham_vi_cu`); Bảng 2 đã được hiệu đính thành tổng tế bào toàn donor 71.861 / 7.365 / 11.035
  (và cột riêng sau lọc $C_{train}$: 69.088 / 6.827 / 10.481).
- Benchmark chính thức $C_{train}$ (train-only) và số tế bào/lớp sau lọc: bước `splits` (`results/splits/`).

## 4. Căn cứ giữ 13272 làm validation, 28045 làm test

Kho mã và kế hoạch không ghi một quy tắc chọn donor định trước; vì vậy, theo §6, đây là **hai hold-out donor cố định theo
thiết kế của nhóm**, không tuyên bố đại diện thống kê cho donor mới. Thống kê trước huấn luyện (không dùng Macro-F1 hay
kết quả mô hình):

- Site: khác nhau — 13272 ở site4, 28045 ở site3; mỗi donor đúng một site, và cả hai site đều có trong train (qua 15078,
  11466, 19593).
- Số tế bào: 7.365 và 11.035, trong khoảng của donor train (3.929–30.669).
- Số lớp quan sát: 36 / 36 (donor train: 30–41).
- Phân bố lớp: TVD so với train 0,385 / 0,236, nằm trong khoảng TVD giữa các donor train (0,180–0,453); 13272 ít mono
  hơn hẳn (lớp lớn nhất Naive CD20+ B 9,7%), 28045 gần train hơn (CD14+ Mono 26,5%).
- Lớp có ở train nhưng vắng: 9 lớp ở mỗi donor. Chung: CD4+ T CD314+ CD45RA+, CD8+ T naive CD127+ CD26- CD101-, ILC,
  T prog cycling, cDC1, dnT, gdT TCRVD2+; riêng 13272: Plasmablast IGKC+, Plasmablast IGKC-; riêng 28045: T reg, gdT CD158b+.

## 5. Chưa xác minh

- §6 yêu cầu thành viên khác kiểm tra chéo Bảng 2a với metadata gốc — chưa có.
- Ý nghĩa một số trường `obs` (QC, pseudotime, `QCMeds`, `VendorLot`) suy từ tên cột và giá trị quan sát, chưa đối chiếu
  tài liệu gốc của nhà cung cấp.
- Lý do lịch sử khi nhóm chọn 13272/28045 (ai, khi nào, theo tiêu chí gì) không có trong kho; mục 4 chỉ là thống kê mô tả hậu kiểm.
