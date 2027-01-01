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
