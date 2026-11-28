# Phân bố nhãn, donor, site và quan hệ chéo

Bước `labels` · 90,261 tế bào × 14,087 đặc trưng · seed 30
· tham số: `{'support_threshold': 2, 'top_k': 3, 'top_n_composition': 10, 'protocol_split_counts': {'train': 68539, 'val': 6767, 'test': 10481}, 'full_n_cells': 90261}`

## Lý thuyết và phương pháp

### Mục đích

Mô tả biến đích `cell_type` và hai biến nhóm `DonorID`, `Site` trước khi chia dữ liệu: mức mất cân bằng lớp, lớp có mặt ở
donor nào, mức phụ thuộc nhãn–donor–site, bảng audit donor–site–class cho 9 donor (protocol §3.2), và số donor train hỗ trợ
mỗi lớp $N_{d,c}$ (protocol §6) — **chỉ từ 7 donor train**. Thiếu nhãn và tập donor được kiểm ở bước `integrity`.

### Lý thuyết và công thức

**Phân bố lớp.** $K$ lớp, $n_c$ tế bào lớp $c$, $p_c=n_c/n$.

| Đại lượng | Công thức | Ý nghĩa |
|---|---|---|
| Tỷ số mất cân bằng | $IR=\max_c n_c/\min_c n_c$ | |
| Entropy (nat) | $H=-\sum_c p_c\ln p_c\in[0,\ln K]$ | |
| Số lớp hiệu dụng | $K_{\text{eff}}=e^H\in[1,K]$ | $K_{\text{eff}}\ll K$: vài lớp chiếm đa số |
| Độ đều Pielou | $J=H/\ln K\in[0,1]$ | |

**Chi-square độc lập.** Bảng chéo $O$ ($r\times k$), $E_{ij}=R_iC_j/n$, $\chi^2=\sum(O_{ij}-E_{ij})^2/E_{ij}$, $\nu=(r-1)(k-1)$.
Xấp xỉ cần đa số $E_{ij}\ge5$ (cột `pct_E_lt5`).

**Cramér's V.** $V=\sqrt{\chi^2/(n\min(r-1,k-1))}\in[0,1]$; 0 = độc lập, 1 = một biến xác định biến kia. Dùng $V$ chuẩn
của scipy, không hiệu chỉnh chệch Bergsma (lượng chệch $\approx(r-1)(k-1)/(n-1)\approx4\times10^{-3}$ với bảng $45\times9$).

**Vì sao p ≈ 0.** $\chi^2=n\varphi^2$ tăng theo $n$; với $n\approx9\times10^4$ mọi khác biệt nhỏ đều "có ý nghĩa", p tràn
xuống 0 (`log10_p` = $-\infty$). Tế bào cùng donor không độc lập ⇒ p không có nghĩa xác suất chặt; chỉ đọc $V$.

**Donor–site gộp lẫn.** Khi gần như mỗi donor chỉ ở một site, $V(\text{DonorID},\text{Site})$ cao: hiệu năng trên donor mới
đo đồng thời khác biệt sinh học và batch/site của donor đó, không tách được.

**Hỗ trợ lớp.** $N_{d,c}=|\{d\in D_{\text{train}}:n_{d,c}\ge1\}|$. Protocol dùng $m_f=2$ trong fold rồi khóa
$C_{\text{train}}=\{c:N_{d,c}\ge m\}$, $m=q_{\max}+2$ từ fold manifest; bước này **không** tính $m$, **không** khóa lớp.

### Cách thực hiện

1. `value_counts` cho `cell_type`, `DonorID` (thứ tự train | validation | test), `Site`; $H$ bằng `scipy.stats.entropy`.
2. Bảng chéo donor×site, lớp×donor, lớp×site bằng `pandas.crosstab` (đếm và tỷ lệ theo hàng).
3. `scipy.stats.chi2_contingency(correction=False)`, `scipy.stats.chi2.logsf/ln 10` cho $\log_{10}p$,
   `scipy.stats.contingency.association(method="cramer")`; bỏ hàng/cột rỗng.
4. Audit 9 donor: vai trò, site, số tế bào, số lớp, `top_k` lớp lớn nhất, metadata donor.
5. $N_{d,c}$ chỉ trên cột donor train; số tế bào mỗi split theo lớp (`groupby` vai trò donor).
6. Số tế bào mỗi split trước lọc so với §3.1; thử hai họ quy tắc: $N_{d,c}\ge m$ (train) và "có mặt ở $\ge j$/9 donor".
7. Coverage (mô tả): lớp có mặt ở validation/test nhưng $N_{d,c}<m_f$.

Rò rỉ: mục 4, quy tắc "9 donor" ở mục 6 và mục 7 dùng nhãn donor `13272`/`28045` **chỉ để audit** (§3.2), không để chọn lớp.

### Cách kiểm chứng

- Chỉ một kiểm chứng, chạy khi dữ liệu đầy đủ (`full_n_cells`): số §3.1 của protocol được tái lập bởi một quy tắc lọc đã
  biết (bảng `split_counts_vs_protocol` cho biết quy tắc nào và dùng nhãn donor nào).
- Các tổng bảng chéo/tỷ lệ là hệ quả của `crosstab`/`value_counts` (không kiểm lại); thiếu nhãn và tập donor do `integrity` kiểm.

### Cách đọc hình

| Hình | Đọc |
|---|---|
| Phân bố lớp | trục log; màu = $N_{d,c}$; thanh ngắn màu tối = lớp hiếm, ít donor |
| Lớp × donor | màu log, xám = 0; vạch tách train/validation/test; hàng nhiều ô xám = lớp đặc thù donor |
| Donor × site | hàng chỉ một ô khác 0 = donor nằm trọn một site |
| Thành phần theo donor | cùng màu, chiều cao khác giữa donor = dịch chuyển phân bố nhãn |
| Cramér's V | 0–1; DonorID×Site cao = gộp lẫn |
| Histogram $N_{d,c}$ | lớp bên trái vạch $m_f$ không đủ hỗ trợ trong fold-train |

### Hạn chế

- Nhãn do nhà cung cấp chú thích; phân bố lớp phản ánh cả quy trình chú thích.
- $V$ không có hướng, hơi chệch lên với bảng lớn; xấp xỉ $\chi^2$ kém khi nhiều ô $E<5$.
- $N_{d,c}$ đếm cả donor chỉ có một tế bào của lớp.
- 9 donor là cỡ mẫu rất nhỏ ở mức donor; kết luận giữa donor chỉ mang tính mô tả.

## Kiểm chứng tự động (1/1 đạt)

| Kiểm tra | Kết quả | Chi tiết |
|---|---|---|
| Số §3.1 của protocol được giải thích bởi một quy tắc lọc đã biết | ĐẠT | quy tắc khớp: ['có mặt ở ≥ 7/9 donor']; trước lọc: {'train': 71861, 'val': 7365, 'test': 11035} |

## Phát hiện

- 45 lớp: lớn nhất 'CD14+ Mono' 24.0%, nhỏ nhất 'cDC1' 18 tế bào; IR = 1,205, K_eff = 21.5/45, J = 0.806; 6 lớp lớn nhất chiếm ≥ 50%.
- Donor đo ở > 1 site: 15078 (4 site); 8 donor nằm trọn trong một site ⇒ donor và site gộp lẫn (confounded).
- Donor validation 13272: site site4; số donor train cùng site {'site4': 2}.
- Donor test 28045: site site3; số donor train cùng site {'site3': 2}.
- Cramér's V: cell_type × DonorID = 0.272; cell_type × Site = 0.298; DonorID × Site = 0.814. p-value ≈ 0 ở mọi cặp do n lớn, nên chỉ so V.
- Số lớp mỗi donor 30–41 (validation 36, test 36); metadata nhiều giá trị trong cùng donor: ['Samplename', 'batch'].
- N_d,c (chỉ 7 donor train): 42/45 lớp có N_d,c ≥ m_f = 2, 21 lớp có mặt ở cả 7 donor. Đầu vào cho C_train (§6.2); bước này không khóa lớp.
- (Mô tả) Donor validation: 0 lớp có mặt nhưng N_d,c < 2 (0 tế bào): không có.
- (Mô tả) Donor test: 0 lớp có mặt nhưng N_d,c < 2 (0 tế bào): không có.
- Trước lọc: train 71,861 / validation 7,365 / test 11,035; §3.1 ghi 68,539 / 6,767 / 10,481. Quy tắc tái lập §3.1: có mặt ở ≥ 7/9 donor [cả 9 donor (rò rỉ)].

## Hình

### fig_class_distribution

![fig_class_distribution](figures/fig_class_distribution.png)

Số tế bào mỗi lớp, màu = N_d,c (7 donor train), n = 90,261 tế bào.

### fig_heatmap_celltype_donor

![fig_heatmap_celltype_donor](figures/fig_heatmap_celltype_donor.png)

Số tế bào theo lớp × donor, n = 90,261 tế bào.

### fig_heatmap_donor_site

![fig_heatmap_donor_site](figures/fig_heatmap_donor_site.png)

Số tế bào theo donor × site, n = 90,261 tế bào.

### fig_composition_by_donor

![fig_composition_by_donor](figures/fig_composition_by_donor.png)

Tỷ lệ 10 lớp lớn nhất trong mỗi donor, n = 90,261 tế bào.

### fig_cramers_v

![fig_cramers_v](figures/fig_cramers_v.png)

Cramér's V giữa cell_type, DonorID, Site, n = 90,261 tế bào.

### fig_hist_N_dc_train

![fig_hist_N_dc_train](figures/fig_hist_N_dc_train.png)

Số lớp theo N_d,c (45 lớp, chỉ 7 donor train).

## Bảng

- [`summary_class_distribution.csv`](tables/summary_class_distribution.csv)
- [`counts_donorid.csv`](tables/counts_donorid.csv)
- [`counts_site.csv`](tables/counts_site.csv)
- [`crosstab_donor_site_counts.csv`](tables/crosstab_donor_site_counts.csv)
- [`crosstab_donor_site_rowprop.csv`](tables/crosstab_donor_site_rowprop.csv)
- [`crosstab_celltype_donor_counts.csv`](tables/crosstab_celltype_donor_counts.csv)
- [`crosstab_celltype_donor_rowprop.csv`](tables/crosstab_celltype_donor_rowprop.csv)
- [`crosstab_celltype_site_counts.csv`](tables/crosstab_celltype_site_counts.csv)
- [`crosstab_celltype_site_rowprop.csv`](tables/crosstab_celltype_site_rowprop.csv)
- [`association_chi2_cramers_v.csv`](tables/association_chi2_cramers_v.csv)
- [`donor_audit.csv`](tables/donor_audit.csv)
- [`class_support_train_only.csv`](tables/class_support_train_only.csv)
- [`hist_N_dc_train.csv`](tables/hist_N_dc_train.csv)
- [`coverage_val_test_descriptive.csv`](tables/coverage_val_test_descriptive.csv)
- [`split_counts_vs_protocol.csv`](tables/split_counts_vs_protocol.csv)
