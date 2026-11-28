### Mục đích

Bước này xác nhận tệp AnnData đúng như mô tả trước khi tính bất kỳ thống kê nào. Có năm việc:

1. Cấu trúc (schema) đầy đủ và kích thước khớp nhau.
2. Giá trị thiếu trong `obs` được đếm và xử lý theo quy tắc (iii) của proposal.
3. `layers['counts']` là số đếm hợp lệ theo quy tắc (i)–(ii).
4. Mỗi feature có định danh duy nhất theo khóa (modality, tên), theo quy tắc (iv)–(v).
5. Truy nguyên ma trận `X` mà nhà cung cấp đã tính sẵn, để chứng minh vì sao toàn bộ pipeline phải bắt đầu từ `layers['counts']` (quy tắc vii).

### Lý thuyết và công thức

**Ký hiệu.**
- $C \in \mathbb{R}^{n \times p}$: ma trận counts (`layers['counts']`).
- $X$: ma trận `adata.X`.
- $i$: chỉ số tế bào; $j$: chỉ số feature.
- $n$: số tế bào; $p$: số feature.
- $\mathcal{G}$: tập gene (GEX); $\mathcal{A}$: tập 134 protein (ADT).

**Counts hợp lệ (quy tắc i).** Mọi phần tử phải thỏa $C_{ij} \in \mathbb{Z}_{\ge 0}$, tức là đồng thời:
- hữu hạn;
- $C_{ij} \ge 0$;
- $C_{ij} = \operatorname{round}(C_{ij})$.

Ma trận thưa chỉ lưu các phần tử khác 0 (gọi là nnz). Phần tử không được lưu có giá trị đúng bằng 0. Đó là **quan sát hợp lệ "không phát hiện phân tử"**, không phải giá trị thiếu (quy tắc ii).

"Số 0 tường minh" là phần tử được lưu nhưng có giá trị 0. Về toán học chúng không sai, nhưng làm sai các thống kê dựa trên nnz, ví dụ số gene phát hiện được.

**Giá trị thiếu (quy tắc iii).** Với mỗi cột $c$ của `obs`, số giá trị thiếu là $m_c = \#\{i : \text{obs}_{ic} = \text{NaN}\}$, tỷ lệ thiếu là $m_c / n$.

Ngoài NaN thật, bước này còn đếm "giả-thiếu": các chuỗi như `""`, `"nan"`, `"NA"`, `"unknown"`.

Quy tắc (iii) xử lý ba cột khóa như sau:
- Thiếu `cell_type`: tế bào không vào huấn luyện/đánh giá có giám sát, nhưng vẫn dùng được cho bước không giám sát nếu counts hợp lệ.
- Thiếu `DonorID`: tế bào không được dùng trong donor-held-out split.
- Thiếu `Site`: không tự động loại tế bào; chỉ loại khỏi phân tích cần Site.

**Định danh feature (quy tắc iv–v).** Mỗi tên bị trùng được xếp vào một trong hai loại:
- *Trùng trong cùng modality*: cùng `feature_types` xuất hiện từ 2 lần trở lên. Đây là lỗi thật.
- *Trùng khác modality*: tên xuất hiện một lần ở GEX và một lần ở ADT. Đây là hai phép đo khác nhau của cùng một ký hiệu, ví dụ mRNA *CD14* và protein CD14.

Khóa định danh là cặp $(\text{feature\_types}, \text{tên})$, và khóa này phải duy nhất.

**Nguồn gốc X — GEX.**

Giả thuyết cần kiểm: $X_{ij} = C_{ij}/s_i$, trong đó $s_i$ là `GEX_size_factors`.

Sai số tương đối trên mỗi nnz là
$$\varepsilon_{ij} = \frac{|X_{ij} - C_{ij}/s_i|}{C_{ij}/s_i}.$$

$X$ được lưu ở dạng float32, độ chính xác máy khoảng $1{,}19\times10^{-7}$. Vì vậy giả thuyết được chấp nhận khi $\max \varepsilon_{ij} \le$ `rtol`.

Giả thuyết đối chứng là X "đã log": $X_{ij} = \log(1 + C_{ij}/s_i)$. Nếu đúng như vậy thì với mọi độ sâu giải trình tự thực tế, $\max X \le \log(1+4{,}8\times10^{8}) \approx 20$. Do đó, quan sát $\max X > 20$ đủ để bác bỏ việc X đã được log.

Đối chiếu $s_i$ với kích thước thư viện RNA $N_i = \sum_{j\in\mathcal{G}} C_{ij}$ bằng hệ số Pearson trên thang log:
$$r = \operatorname{corr}(\log s_i, \log N_i).$$
Nếu X được chuẩn hóa theo tổng thư viện thông thường thì kỳ vọng $r$ gần 1.

**Nguồn gốc X — ADT.**

So $X_{ij}$ (với $j\in\mathcal{A}$) với các biến đổi ứng viên $T_{ij}$ dưới đây. $P$ là số kháng thể dùng để tính trung bình.
- CLR theo tế bào, đúng công thức của proposal (hàm `clr` trong `src/eda/base.py`): $\log(1+C_{ij}) - \frac{1}{P}\sum_{k}\log(1+C_{ik})$.
- CLR theo protein, tức chuẩn hóa qua các tế bào: $\log(1+C_{ij}) - \frac{1}{n}\sum_{i'}\log(1+C_{i'j})$.
- $\log(1+C_{ij})$.
- $\operatorname{arcsinh}(C_{ij}/5)$.
- CLR dạng trung bình nhân (kiểu muon/Seurat): $\log\!\big(1 + C_{ij}/g_i\big)$ với $g_i = \exp\!\big(\frac1P\sum_k \log(1+C_{ik})\big)$. Xét hai trường hợp: $P = 134$ (chỉ ADT) và $P = 140$ (134 ADT + 6 isotype control).

Mức khớp đo bằng hai đại lượng: hệ số Pearson $r$, và sai số tuyệt đối lớn nhất $\max_{ij}|X_{ij} - T_{ij}|$.

Có một cách kiểm dạng hàm mà không cần biết trước $g_i$. Nếu $X_{ij} = \log(1 + C_{ij}/g_i)$ thì với mọi $C_{ij}>0$, đại lượng
$$\hat g_{ij} = \frac{C_{ij}}{e^{X_{ij}} - 1}$$
phải **không đổi theo $j$** trong mỗi tế bào. Mức không đổi được đo bằng hệ số biến thiên $\mathrm{CV}_i = \mathrm{sd}_j(\hat g_{ij}) / \mathrm{mean}_j(\hat g_{ij})$.

Đặt $\hat g_i$ là trung vị của $\hat g_{ij}$ theo $j$. Từ $\hat g_i$ có thể khôi phục count của từng isotype $l$ từ giá trị $I_{il}$ trong `obsm['ADT_isotype_controls']`:
$$\hat c_{il} = \hat g_i (e^{I_{il}} - 1).$$
Nếu giả thuyết đúng thì $\hat c_{il}$ phải là số nguyên, và $\sum_l \hat c_{il}$ phải bằng `ADT_iso_count` — một cột độc lập trong `obs`.

### Cách thực hiện

Các hàm thư viện được dùng:
- `numpy`: `np.isfinite`, `np.round`, `np.isclose`, `np.array_equal`, `np.corrcoef`, `np.log1p`, `np.arcsinh`, `np.nanmedian`, `np.nanstd`.
- `scipy.stats`: `pearsonr`, `spearmanr`.
- `pandas`: `isna`, `nunique`, `duplicated`, `value_counts`.
- `clr` dùng chung trong `src/eda/base.py`.

Các bước:

1. **Schema.** Ghi kích thước của `X`, `layers`, `obsm`; ghi dtype, số giá trị phân biệt và số giá trị thiếu của từng cột `obs`/`var`.
2. **Giá trị thiếu.** Đếm NaN (`isna`) và giả-thiếu theo từng cột `obs`; đối chiếu tập `DonorID` với 9 donor của protocol.
3. **Tính hợp lệ của counts.** Trên mảng `data` (các nnz) của counts và của `X`, tách theo modality bằng chỉ số cột. Đếm số phần tử không hữu hạn, âm, không nguyên và số 0 tường minh. Làm trên toàn bộ tế bào và không làm dày ma trận. Dùng `np.array_equal` trên `indptr`/`indices` để kiểm tra X và counts có cùng mẫu thưa.
4. **Định danh feature.** Phân loại các tên trùng (`duplicated`). Kiểm tra khóa $(\text{feature\_types}, \text{tên})$ là duy nhất và `gene_id` trong GEX là duy nhất. Xuất bảng ánh xạ từ tên gốc sang khóa chuẩn `modality:tên`.
5. **Nguồn gốc X**, trên phạm vi `scope` (mặc định `train`):
   - Duyệt GEX theo khối hàng và kiểm `np.isclose(X, C/s, rtol)` trên mọi nnz.
   - Làm dày riêng khối ADT (chỉ 134 cột) rồi so với các ứng viên.
   - Kiểm tra các cột QC của `obs` có khớp với giá trị tính lại từ counts hay không.

Về rò rỉ dữ liệu: mục 1–4 là kiểm định mô tả trên cả 9 donor. Chúng bắt buộc phải chạy trên mọi tế bào (counts của mọi tế bào đều phải hợp lệ) và không khóa quyết định tiền xử lý nào. Mục 5 chỉ dùng `scope`, để kết luận "không dùng X" không phụ thuộc vào donor validation/test (protocol §3.2, §8.3).

### Cách kiểm chứng

Mỗi tính chất mà dữ liệu bắt buộc phải có được ghi thành một dòng ĐẠT/KHÔNG ĐẠT, kèm số liệu chi tiết:
- shape của các ma trận khớp nhau;
- counts hữu hạn, không âm, nguyên;
- X và counts có cùng mẫu thưa;
- $X_{GEX} = C/s$;
- $X_{GEX}$ không phải dữ liệu đã log;
- khóa feature duy nhất;
- ba cột khóa không thiếu;
- dạng hàm $\log(1+C/g_i)$ của $X_{ADT}$;
- tổng count isotype khôi phục được bằng `ADT_iso_count`;
- `ADT_total_counts` bằng tổng 134 ADT cộng `ADT_iso_count`.

Các con số trong phần "Phát hiện" được sinh tự động từ kết quả tính, không viết cứng.

### Cách đọc hình

- **Bảng tổng hợp (a)**: mỗi dòng là một kiểm tra; ô xanh dương là ĐẠT, ô cam đỏ là KHÔNG ĐẠT.
- **X so với C/s cho GEX (b)**: trục log–log. Nếu giả thuyết đúng, mọi điểm nằm trên đường $y=x$.
- **ADT so với các ứng viên (c)**: mỗi ô là một biến đổi. Ứng viên đúng cho đám điểm nằm sát $y=x$, với $r\approx1$ và sai số lớn nhất xấp xỉ 0.
- **Size factor so với tổng counts RNA (d)**: trục log–log, tô màu theo Site. Nếu là chuẩn hóa theo thư viện, đám điểm tạo thành một dải hẹp quanh một đường thẳng.
- **Giá trị thiếu (e)**: thanh ngang thể hiện % NaN của từng cột `obs`. Các cột khóa (`cell_type`, `DonorID`, `Site`) phải bằng 0.

### Hạn chế

- Khớp số học chỉ chứng minh $X$ *tương thích* với một công thức, không chứng minh đó là quy trình nhà cung cấp thực sự đã dùng. Cách nhà cung cấp tính $s_i$ không được ghi trong tệp, nên không thể tái tạo $s_i$ một cách độc lập.
- Kiểm tra số nguyên dựa trên float32: count lớn hơn $2^{24}$ không còn biểu diễn chính xác được. Điều này không xảy ra với UMI của tế bào đơn.
- Phần giả-thiếu chỉ bắt được các chuỗi quen thuộc. Mã thiếu riêng của nguồn dữ liệu (ví dụ `-1`) cần đối chiếu thủ công.
- Các cột QC của nhà cung cấp có thể đã được tính trên tập feature trước khi lọc. Khi đó chúng lệch với giá trị tính lại; đây là thông tin về nguồn gốc dữ liệu, không phải lỗi của counts.
