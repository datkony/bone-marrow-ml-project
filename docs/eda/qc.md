### Mục đích

Đánh giá chất lượng từng tế bào riêng cho RNA (GEX) và protein (ADT) bằng các chỉ số QC chuẩn; đối chiếu chỉ số tự tính
với cột do nhà cung cấp ghi sẵn trong `obs` (kiểm tra **dữ liệu**, không phải kiểm tra code); tìm dấu vết lọc cứng đã áp
dụng (bộ dữ liệu là bản "processed"); gắn cờ tế bào cực trị bằng quy tắc median ± k·MAD; đo dịch chuyển phân bố QC giữa
donor/site (batch); và chỉ ra rằng một ngưỡng toàn cục "ngây thơ" có thể loại phần lớn một số loại tế bào. Bước này **chỉ
báo cáo**, không loại tế bào nào (proposal §5.1 (vi): outlier hợp lệ không tự động bị xóa).

### Lý thuyết và công thức

Gọi $c_{ij}$ là UMI count của tế bào $i$ ở feature $j$ (lấy từ `layers['counts']`), $\mathcal{G}$ là tập 13.953 gene,
$\mathcal{M}\subset\mathcal{G}$ là tập gene ty thể (tên bắt đầu bằng `MT-`), $\mathcal{A}$ là tập 134 protein ADT,
$\mathbb{1}[\cdot]$ là hàm chỉ thị (bằng 1 nếu điều kiện đúng, 0 nếu sai).

- Tổng UMI RNA: $T_i=\sum_{j\in\mathcal{G}} c_{ij}$; số gene phát hiện: $G_i=\sum_{j\in\mathcal{G}}\mathbb{1}[c_{ij}>0]$.
- Tỷ lệ ty thể: $\mathrm{MT}_i = 100\cdot\sum_{j\in\mathcal{M}} c_{ij}/T_i$ (%). MT cao thường là tế bào vỡ màng/đang chết:
  RNA bào tương thoát ra ngoài, RNA ty thể (được màng ty thể bảo vệ) ở lại.
- Tổng ADT: $A_i=\sum_{j\in\mathcal{A}} c_{ij}$; số protein phát hiện: $P_i=\sum_{j\in\mathcal{A}}\mathbb{1}[c_{ij}>0]$.
- Isotype control $I_i$ (cột `obs['ADT_iso_count']`): tổng count của 6 kháng thể đối chứng không có đích đặc hiệu; $I_i$ cao
  báo hiệu gắn kháng thể không đặc hiệu (nền cao).

**Gắn cờ robust.** Với mỗi chỉ số $x$, đặt $y_i=\log(1+x_i)$ để giảm lệch phải. Trên tập ước lượng $S$ (mặc định mọi tế bào
của 7 donor train):
$\tilde y=\mathrm{median}_{i\in S}(y_i)$ và $\mathrm{MAD}=1{,}4826\cdot\mathrm{median}_{i\in S}|y_i-\tilde y|$.
Hệ số $1{,}4826=1/\Phi^{-1}(0{,}75)$ ($\Phi$ là hàm phân phối tích lũy chuẩn tắc) làm MAD ước lượng nhất quán độ lệch chuẩn
$\sigma$ khi dữ liệu có phân phối chuẩn. Ngưỡng dưới $L=\tilde y-k\cdot\mathrm{MAD}$, ngưỡng trên $U=\tilde y+k\cdot\mathrm{MAD}$,
với $k$ = `mad_k` (mặc định 5). Tế bào $i$ thuộc **mọi** split bị gắn cờ ở chỉ số đó nếu $y_i<L$ hoặc $y_i>U$; với MT% và
isotype chỉ xét đuôi trên ($y_i>U$). Median và MAD có điểm gãy 50% (tới một nửa dữ liệu bị nhiễu vẫn không làm chúng tiến
ra vô cực), nên không bị chính các outlier kéo lệch như trung bình/độ lệch chuẩn. Nếu $\mathrm{MAD}=0$ thì không gắn cờ chỉ số
đó (tránh gắn cờ mọi giá trị khác median). Độ nhạy: lặp lại với các $k$ nhỏ hơn trong `naive_ks` (mặc định 3 và 2).

**Dịch chuyển batch.** Kiểm định Kruskal–Wallis trên $n$ tế bào thuộc $k$ nhóm (donor hoặc site); $R_g$ là tổng hạng (xếp
hạng chung toàn bộ $n$ giá trị) của nhóm $g$ gồm $n_g$ tế bào:
$H=\dfrac{12}{n(n+1)}\sum_{g=1}^{k}\dfrac{R_g^2}{n_g}-3(n+1)$, rồi chia cho hệ số hiệu chỉnh ties
$1-\sum_t (t^3-t)/(n^3-n)$, với $t$ là số giá trị trong mỗi nhóm giá trị bằng nhau. Với $n$ hàng chục nghìn, $p$ gần như luôn
$\approx 0$ nên dùng cỡ hiệu ứng $\varepsilon^2=\dfrac{H-k+1}{n-k}$ (xấp xỉ tỷ lệ biến thiên của hạng được giải thích bởi
nhóm; quy ước thô: 0,01 nhỏ, 0,08 trung bình, 0,26 lớn). Vì dựa trên hạng nên kết quả bất biến với mọi phép biến đổi đơn
điệu (lấy log hay không cho cùng $H$).

### Cách thực hiện

1. Chỉ số $T, G, \mathrm{MT}, A, P$: `scanpy.pp.calculate_qc_metrics` (`percent_top=None`, `log1p=False`,
   `qc_vars=["mt"]` khi có gene `MT-`) chạy riêng trên AnnData counts GEX và counts ADT (ma trận thưa CSR, không làm dày).
   $I$ lấy từ `obs['ADT_iso_count']` vì `obsm['ADT_isotype_controls']` đã bị chuẩn hóa (không phải số nguyên).
2. Đối chiếu với cột nhà cung cấp `GEX_n_genes_by_counts`, `GEX_pct_counts_mt`, `ADT_total_counts`,
   `ADT_n_antibodies_by_counts`; khi lệch, kiểm tra giả thuyết giải thích (đếm trước khi lọc gene; có cộng isotype).
3. Median/MAD bằng `numpy.median` và `scipy.stats.median_abs_deviation(scale="normal")`, ước lượng **chỉ trên `scope`**
   (mặc định train, chống rò rỉ theo protocol §8.3) rồi áp ngưỡng cho tất cả tế bào; đếm cờ theo chỉ số, donor, split, `cell_type`.
4. `scipy.stats.kruskal` theo donor và theo site (chỉ trên tế bào thuộc `scope`), rồi $\varepsilon^2$ theo công thức trên.
5. Thống kê QC và tỷ lệ cờ theo `cell_type` với nhiều giá trị $k$; tương quan Spearman tổng ADT – tổng RNA bằng `scipy.stats.spearmanr`.

### Cách kiểm chứng

- Cột nhà cung cấp khớp chính xác với chỉ số tự tính, hoặc lệch đúng chiều giả thuyết dự đoán: số gene của nhà cung cấp
  $\ge G_i$ và MT% của nhà cung cấp $\le \mathrm{MT}_i$ (họ tính trên bộ gene đầy đủ trước khi lọc, nên mẫu số lớn hơn);
  `ADT_total_counts` $= A_i + I_i$ và `ADT_n_antibodies_by_counts` $= P_i +$ số isotype phát hiện.
- Ràng buộc logic: $G_i\le T_i$ (mỗi gene phát hiện có ít nhất 1 UMI), $G_i\le|\mathcal{G}|$, $P_i\le 134$, $0\le\mathrm{MT}_i\le 100$; mọi chỉ số hữu hạn, không âm.
- Tập ước lượng ngưỡng chỉ chứa donor train; bảng cờ có đủ mọi tế bào (không tế bào nào bị loại); tỷ lệ cờ tăng đơn điệu khi
  $k$ giảm (các ngưỡng lồng nhau); $\varepsilon^2$ nằm trong khoảng hợp lệ.

### Cách đọc hình

- **Violin theo donor** (`qc_violin_by_donor`): mỗi violin là phân bố một chỉ số của một donor, màu theo split; nhãn trục
  ngang là DonorID (site). Violin lệch nhau theo chiều dọc là dấu hiệu batch/độ sâu giải trình tự khác nhau. Tiêu đề từng
  ô ghi giá trị ngưỡng $L, U$ (kèm "ngoài khung" nếu ngưỡng nằm xa ngoài vùng dữ liệu).
- **Histogram có ngưỡng MAD** (`qc_hist_mad`): đường đứt nét là ngưỡng $L, U$; phân bố bị cắt dựng đứng ở một giá trị
  tròn (thay vì đuôi giảm dần) gợi ý nhà cung cấp đã lọc cứng ở đó.
- **Scatter tổng UMI – số gene** (`qc_scatter_umi_genes`): quan hệ gần tuyến tính trên thang log; điểm MT% cao (màu
  vàng) tụ ở vùng số gene thấp là tế bào chất lượng kém.
- **Boxplot số gene theo `cell_type`** (`qc_box_genes_by_celltype`): lớp có hộp nằm thấp (ví dụ hồng cầu lưới, đã mất
  nhân) có ít gene *do sinh học*, không phải lỗi kỹ thuật.
- **Hexbin ADT – RNA** (`qc_adt_vs_rna`): tương quan dương vừa phải là bình thường; nhiều cụm theo chiều dọc phản ánh
  khác biệt độ sâu ADT giữa batch.
- **Thanh % bị gắn cờ theo `cell_type`** (`qc_flag_pct_by_celltype`): mỗi màu là một $k$; lớp có thanh dài vượt trội sẽ bị
  ngưỡng toàn cục loại phần lớn.

### Hạn chế

- Dữ liệu đã được nhà cung cấp lọc QC nên phân bố bị cắt cụt: ngưỡng ±5·MAD gần như không gắn cờ tế bào nào, và MAD ước
  lượng trên dữ liệu cắt cụt hẹp hơn thực tế.
- Ngưỡng toàn cục bỏ qua khác biệt sinh học giữa loại tế bào và khác biệt độ sâu giữa batch; ngưỡng theo nhóm (donor/batch)
  hợp lý hơn, còn ngưỡng theo `cell_type` là rò rỉ nhãn nếu đưa vào pipeline.
- Không phát hiện doublet (cần phương pháp riêng như Scrublet); $k=5$ là quy ước, không phải giá trị tối ưu.
- Kruskal–Wallis coi các tế bào độc lập, trong khi tế bào cùng donor tương quan với nhau; $\varepsilon^2$ chỉ mang tính mô tả.
