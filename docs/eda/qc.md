### Mục đích

Đánh giá chất lượng từng tế bào riêng cho RNA (GEX) và protein (ADT): đối chiếu chỉ số tự tính với cột của nhà cung cấp,
tìm dấu vết lọc cứng, gắn cờ cực trị bằng median ± k·MAD, đo dịch chuyển QC giữa donor/site, và cho thấy ngưỡng toàn cục
chặt sẽ loại phần lớn một số lớp. **Chỉ báo cáo**, không loại tế bào (proposal §5.1 (vi)).

### Lý thuyết và công thức

$c_{ij}$ = UMI count (`layers['counts']`); $\mathcal G$ = 13.953 gene, $\mathcal M\subset\mathcal G$ = gene tiền tố `MT-`,
$\mathcal A$ = 134 ADT.

| Chỉ số | Công thức | Gắn cờ |
|---|---|---|
| Tổng UMI RNA | $T_i=\sum_{j\in\mathcal G}c_{ij}$ | hai đuôi |
| Số gene phát hiện | $G_i=\sum_{j\in\mathcal G}\mathbb 1[c_{ij}>0]$ | hai đuôi |
| MT% | $100\sum_{j\in\mathcal M}c_{ij}/T_i$ (cao ⇒ tế bào vỡ màng) | đuôi trên |
| Tổng ADT | $A_i=\sum_{j\in\mathcal A}c_{ij}$ | hai đuôi |
| Số protein phát hiện | $P_i=\sum_{j\in\mathcal A}\mathbb 1[c_{ij}>0]$ | hai đuôi |
| Isotype | $I_i$ = `obs['ADT_iso_count']` (cao ⇒ gắn không đặc hiệu) | đuôi trên |

**Gắn cờ robust.** $y_i=\log(1+x_i)$. Trên tập $S$ = `scope` (mặc định 7 donor train):
$\tilde y=\operatorname{median}_S y$, $\mathrm{MAD}=1{,}4826\cdot\operatorname{median}_S|y-\tilde y|$
($1{,}4826=1/\Phi^{-1}(0{,}75)$ ⇒ MAD ước lượng $\sigma$ khi chuẩn). $L=\tilde y-k\,\mathrm{MAD}$, $U=\tilde y+k\,\mathrm{MAD}$,
$k$ = `mad_k` (5); cờ nếu $y<L$ hoặc $y>U$ (chỉ $U$ với MT%, isotype); $\mathrm{MAD}=0$ ⇒ không gắn cờ. Ngưỡng ước lượng
trên $S$, áp cho mọi tế bào. Độ nhạy: lặp với `naive_ks` (3, 2). Median/MAD có điểm gãy 50%.

**Dịch chuyển batch.** Kruskal–Wallis trên $n$ tế bào, $k$ nhóm, $R_g$ = tổng hạng nhóm $g$:
$H=\frac{12}{n(n+1)}\sum_g\frac{R_g^2}{n_g}-3(n+1)$, chia hệ số ties $1-\sum_t(t^3-t)/(n^3-n)$. Với $n$ lớn $p\approx0$, nên
dùng cỡ hiệu ứng

$$\eta^2_H=\frac{H-k+1}{n-k}$$

(tỷ lệ biến thiên hạng giải thích bởi nhóm). Mốc η²: 0,01 nhỏ, 0,06 trung bình, 0,14 lớn (Tomczak & Tomczak, 2014,
*Trends in Sport Sciences* 21(1):19–25). Dựa trên hạng ⇒ bất biến với biến đổi đơn điệu.

### Cách thực hiện

1. $T,G,\mathrm{MT},A,P$: `scanpy.pp.calculate_qc_metrics` (`percent_top=None`, `log1p=False`, `qc_vars=["mt"]`) chạy
   riêng trên counts GEX và ADT (CSR), dùng chung qua `ctx.qc_metrics`. $I$ lấy từ `obs` vì
   `obsm['ADT_isotype_controls']` đã chuẩn hóa. Bảng tóm tắt theo split (`ctx.split`).
2. Đối chiếu `ADT_total_counts`, `ADT_n_antibodies_by_counts` (bảng `qc_consistency_adt`) và `GEX_n_genes_by_counts`,
   `GEX_pct_counts_mt` (bảng `qc_consistency_gex`); khoảng giá trị của cột nhà cung cấp (`qc_provider_range`).
3. `numpy.median`, `scipy.stats.median_abs_deviation(scale="normal")` trên `scope`; một hàm ngưỡng dùng chung cho cờ, bảng
   và hình; tỷ lệ cờ theo chỉ số × split, theo donor, và theo `cell_type` (chỉ tế bào `scope`).
4. `scipy.stats.kruskal` theo `DonorID` và `Site` trên `scope`; $\eta^2_H$ và mức hiệu ứng (`pandas.cut` theo mốc trên).
5. Độ nhạy theo $k$: % tế bào mỗi `cell_type` bị gắn cờ, chỉ trên `scope`.

### Cách kiểm chứng

- Chỉ số QC hữu hạn, không âm (NaN xảy ra nếu tế bào có $T_i=0$).
- `ADT_total_counts` $=A_i+I_i$; `ADT_n_antibodies_by_counts` $=P_i$ + số isotype > 0.
- `GEX_n_genes_by_counts` $\ge G_i$ (Spearman > 0,99) và `GEX_pct_counts_mt` $\le\mathrm{MT}_i$: nhà cung cấp tính trên bộ
  gene trước khi lọc (mẫu số lớn hơn).

### Cách đọc hình

| Hình | Đọc |
|---|---|
| `qc_violin_by_donor` | màu = split; violin lệch dọc = batch/độ sâu khác nhau; đáy phẳng chung = lọc cứng |
| `qc_hist_mad` | xám = mọi tế bào, xanh = scope; nét đứt = $L,U$; mép dựng đứng = lọc cứng |
| `qc_scatter_umi_genes` | dải gần tuyến tính log–log; MT% cao ở số gene thấp = tế bào kém |
| `qc_box_genes_by_celltype` | lớp nằm thấp (ví dụ hồng cầu lưới) ít gene do sinh học |
| `qc_adt_vs_rna` | một khối chính; điểm lệch một modality = lỗi thu RNA/gắn kháng thể |
| `qc_flag_pct_by_celltype` | mỗi màu một $k$; thanh dài vượt trội = ngưỡng toàn cục nhắm vào sinh học của lớp |

### Hạn chế

- Dữ liệu đã lọc QC ⇒ phân bố bị cắt cụt, ±5·MAD gần như không gắn cờ, MAD hẹp hơn thực tế.
- Ngưỡng toàn cục bỏ qua khác biệt lớp và batch; ngưỡng theo `cell_type` là rò rỉ nhãn nếu đưa vào pipeline.
- Không phát hiện doublet; $k=5$ là quy ước.
- Kruskal–Wallis coi tế bào độc lập (tế bào cùng donor tương quan) ⇒ $\eta^2_H$ chỉ mang tính mô tả.
