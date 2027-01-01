# Audit donor–site–class (Bảng 2a) và data dictionary

Bước `audit` · 90,261 tế bào × 14,087 đặc trưng · seed 30
· tham số: `{'n_top': 5, 'old_rule_min_donors': 7}`

## Lý thuyết và phương pháp

### Mục đích

Điền Bảng 2a "Audit donor làm căn cứ mô tả train/validation/test" (`Proposal_do_an_hoc_may_ban_cuoi_cung.md` §6 dòng 157–173)
cho cả 9 donor từ metadata gốc (`adata.obs`) và lập data dictionary của AnnData (§4; §8.4 GĐ0 "xác nhận cấu trúc AnnData",
GĐ1 "lập data dictionary", "bảng donor–site–class cho cả 9 donor"). Tóm tắt và căn cứ chọn donor: `data_audit_notes.md`.

Không làm lại phần đã có: schema/thiếu/counts/nguồn gốc `X` ở bước `integrity`; bảng chéo đầy đủ donor × site,
lớp × donor ở bước `labels`; benchmark $C_{train}$ train-only ở bước `splits`.

### Phương pháp

| Cột Bảng 2a | Cách tính |
|---|---|
| `vai_tro` | `configs/splits.yaml` (§6 Bảng 2: 7 train / 13272 validation / 28045 test) |
| `Site`, `so_te_bao_theo_site`, `batch`, `DonorNumber` | giá trị có mặt trong `obs` của donor (kèm số tế bào) |
| `so_te_bao`, `so_lop_quan_sat` | $n_d=\sum_c n_{d,c}$; $\lvert\{c: n_{d,c}\ge 1\}\rvert$ trên 45 lớp |
| `lop_chinh_pct` | `n_top` lớp lớn nhất, $100\,n_{d,c}/n_d$ |
| `so_te_bao_pham_vi_cu` | số tế bào thuộc 33 lớp của quy tắc cũ ≥7/9 donor (§4 Bảng 1) — đối chiếu lịch sử với số liệu cũ 68.539 / 6.767 / 10.481 của §6 Bảng 2 (đã hiệu đính về tổng tế bào 71.861 / 7.365 / 11.035) |
| `tvd_so_voi_train` | total variation distance (§6 dòng 195) $\tfrac12\sum_c\lvert p_{d,c}-q_c\rvert$; $q$ = tỷ lệ lớp gộp 7 donor train (với donor train: 6 donor train còn lại) |
| `lop_train_vang`, `lop_khong_co_o_train` | lớp có ở tập tham chiếu $q$ nhưng vắng ở donor, và ngược lại |
| `is_train_nha_cung_cap` | phân chia của cuộc thi NeurIPS 2021 trong `obs['is_train']` (chỉ mô tả, không dùng) |

Data dictionary: mọi trường của `X`, `layers`, `obsm`, `uns`, `obs`, `var` — kiểu, khoảng/ví dụ (tính tự động),
ý nghĩa và có dùng làm predictor không (ghi trong `MEANING` của `src/eda/audit.py`; trường mới chưa mô tả → "Chờ audit").
Predictor chính chỉ là counts RNA/ADT sau tiền xử lý (§4 "Đặc điểm biến đầu vào", §5.1).

### Kiểm chứng

Donor không giao nhau giữa ba vai trò; 9 donor và tổng tế bào khớp `obs`; mọi donor có Site (ghi rõ donor nhiều site);
donor validation/test mỗi donor một Site; Bảng 2a không còn ô trống/"Chờ audit"; data dictionary không còn trường "Chờ audit";
trường cấp donor (`DonorNumber`, tuổi, giới, …) hằng trong mỗi donor.

### Hạn chế

TVD và số lớp chỉ mô tả trước huấn luyện, không chứng minh validation/test đại diện cho donor mới (§6). Ý nghĩa trường
`obs` lấy theo tên cột và giá trị quan sát được; các trường QC/pseudotime/`QCMeds` chưa đối chiếu với tài liệu gốc của
nhà cung cấp. §6 yêu cầu thành viên khác kiểm tra chéo Bảng 2a — bước này không thay thế việc đó.

### Bảng

- `bang_2a_donor_site_class`: Bảng 2a, 9 dòng theo thứ tự train | validation | test.
- `data_dictionary`: nhóm, trường, kiểu, khoảng/ví dụ, ý nghĩa, predictor.

## Kiểm chứng tự động (7/7 đạt)

| Kiểm tra | Kết quả | Chi tiết |
|---|---|---|
| Donor không giao nhau giữa train/validation/test | ĐẠT | 7/1/1 theo configs/splits.yaml; giao nhau: không |
| 9 donor của Bảng 2a = 9 DonorID trong obs, tổng tế bào = n_obs | ĐẠT | 9 donor, 90,261/90,261 tế bào |
| Mọi donor có Site xác định (ghi rõ donor nhiều site) | ĐẠT | 8 donor một site; nhiều site: 15078 (site2 (10,465); site3 (9,521); site4 (5,456); site1 (5,227)) |
| Donor validation/test mỗi donor đúng một Site | ĐẠT | 13272: site4; 28045: site3 |
| Bảng 2a: không trường bắt buộc nào trống/'Chờ audit' | ĐẠT | 0 ô thiếu trên ['Site', 'so_te_bao', 'so_lop_quan_sat', 'lop_chinh_pct'] |
| Data dictionary: mọi trường AnnData có ý nghĩa và vai trò predictor | ĐẠT | 38 trường; chờ audit: không |
| Trường cấp donor hằng trong mỗi donor | ĐẠT | ['DonorNumber', 'VendorLot', 'DonorAge', 'DonorBMI', 'DonorBloodType', 'DonorRace', 'Ethnicity', 'DonorGender', 'QCMeds', 'DonorSmoker']; không hằng: không |

## Phát hiện

- 10886 (train, site1 (4,978)): 4,978 tế bào, 41 lớp, TVD so với train 0.283; lớp chính CD4+ T activated 17.0%; CD14+ Mono 14.6%; NK 9.2%; CD4+ T naive 6.1%; Reticulocyte 5.6%.
- 11466 (train, site3 (11,473)): 11,473 tế bào, 34 lớp, TVD so với train 0.424; lớp chính CD14+ Mono 52.8%; NK 10.8%; CD4+ T activated 3.3%; pDC 3.2%; CD16+ Mono 3.1%.
- 12710 (train, site2 (5,584)): 5,584 tế bào, 30 lớp, TVD so với train 0.308; lớp chính CD14+ Mono 23.2%; Naive CD20+ B IGKC+ 11.3%; Reticulocyte 10.4%; Erythroblast 8.4%; CD4+ T activated 6.5%.
- 15078 (train, site2 (10,465); site3 (9,521); site4 (5,456); site1 (5,227)): 30,669 tế bào, 40 lớp, TVD so với train 0.180; lớp chính CD14+ Mono 23.6%; CD4+ T naive 8.9%; CD4+ T activated 8.0%; Erythroblast 7.2%; Naive CD20+ B IGKC+ 5.4%.
- 16710 (train, site2 (9,122)): 9,122 tế bào, 34 lớp, TVD so với train 0.353; lớp chính CD14+ Mono 28.1%; NK 12.4%; CD4+ T activated 11.1%; NK CD158e1+ 8.1%; CD16+ Mono 7.6%.
- 18303 (train, site1 (6,106)): 6,106 tế bào, 36 lớp, TVD so với train 0.420; lớp chính Reticulocyte 15.2%; CD8+ T naive 14.4%; CD4+ T naive 13.6%; CD4+ T activated 9.0%; CD14+ Mono 5.1%.
- 19593 (train, site4 (3,929)): 3,929 tế bào, 33 lớp, TVD so với train 0.453; lớp chính CD8+ T CD57+ CD45RO+ 18.9%; CD14+ Mono 11.9%; NK 6.8%; CD8+ T CD57+ CD45RA+ 6.6%; Naive CD20+ B IGKC+ 6.2%.
- 13272 (validation, site4 (7,365)): 7,365 tế bào, 36 lớp, TVD so với train 0.385; lớp chính Naive CD20+ B IGKC+ 9.7%; CD4+ T activated 9.2%; NK 8.2%; CD4+ T naive 6.4%; CD8+ T naive 5.5%.
- 28045 (test, site3 (11,035)): 11,035 tế bào, 36 lớp, TVD so với train 0.236; lớp chính CD14+ Mono 26.5%; CD4+ T activated 4.9%; Erythroblast 4.7%; CD8+ T CD57+ CD45RA+ 4.1%; G/M prog 4.1%.

## Diễn giải kết quả

- Validation 13272 (site4) và test 28045 (site3) khác Site; số lớp 36 / 36, TVD so với train 0.385 / 0.236; lớp train vắng: CD4+ T CD314+ CD45RA+; CD8+ T naive CD127+ CD26- CD101-; ILC; Plasmablast IGKC+; Plasmablast IGKC-; T prog cycling; cDC1; dnT; gdT TCRVD2+ / CD4+ T CD314+ CD45RA+; CD8+ T naive CD127+ CD26- CD101-; ILC; T prog cycling; T reg; cDC1; dnT; gdT CD158b+; gdT TCRVD2+ (§6).
- TVD donor train so với 6 donor train còn lại: 0.180–0.453 (trung vị 0.353) ⇒ thang đối chiếu mức dịch chuyển phân bố lớp của validation/test; chỉ là mô tả trước huấn luyện, không chứng minh hai donor đại diện cho donor mới (§6).
- Số tế bào trong phạm vi 33 lớp quy tắc cũ: validation 6,767, test 10,481 (tổng donor: 7,365 / 11,035) — giải thích số liệu cũ của §6 Bảng 2, nay đã hiệu đính về tổng tế bào 71.861 / 7.365 / 11.035.

## Hình

## Bảng

- [`bang_2a_donor_site_class.csv`](tables/bang_2a_donor_site_class.csv)
- [`data_dictionary.csv`](tables/data_dictionary.csv)
