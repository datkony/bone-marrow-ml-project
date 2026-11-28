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
