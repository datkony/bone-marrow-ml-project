### Mục đích

Mô tả biến đích `cell_type` và hai biến nhóm `DonorID`, `Site` trước khi chia dữ liệu: lớp mất cân bằng đến
mức nào, mỗi lớp có mặt ở những donor nào, nhãn–donor–site phụ thuộc nhau ra sao, và lập bảng audit
donor–site–class cho cả 9 donor theo protocol §3.2. Bước này cũng tính số donor train hỗ trợ mỗi lớp
($N_{d,c}$, protocol §6), đại lượng dùng để khóa benchmark lớp, **chỉ từ 7 donor train**.

### Lý thuyết và công thức

**Phân bố lớp.** Có $K$ lớp; $n_c$ là số tế bào lớp $c$, $n=\sum_c n_c$ là tổng số tế bào, $p_c=n_c/n$ là tỷ lệ.

- Tỷ số mất cân bằng: $IR = \max_c n_c / \min_c n_c$ (chỉ xét lớp có $n_c>0$).
- Entropy Shannon (log tự nhiên, đơn vị nat): $H = -\sum_{c=1}^{K} p_c \ln p_c$, với $0 \le H \le \ln K$.
- Số lớp hiệu dụng: $K_{\text{eff}} = e^{H}$, với $1 \le K_{\text{eff}} \le K$; đạt $K$ khi mọi lớp bằng cỡ nhau.
  Nếu $K_{\text{eff}} \ll K$ thì vài lớp lớn chiếm phần lớn dữ liệu.
- Độ đều Pielou: $J = H/\ln K \in [0,1]$.

**Kiểm định chi-square độc lập.** $O$ là bảng chéo $r\times k$ giữa hai biến phân loại ($r$ hàng, $k$ cột);
$O_{ij}$ là số tế bào ở ô $(i,j)$; $R_i$, $C_j$ là tổng hàng $i$ và tổng cột $j$. Nếu hai biến độc lập, tần số
kỳ vọng là $E_{ij}=R_iC_j/n$. Thống kê $\chi^2=\sum_{i,j}(O_{ij}-E_{ij})^2/E_{ij}$ xấp xỉ phân phối $\chi^2$ với
$\nu=(r-1)(k-1)$ bậc tự do, và p-value $=P(\chi^2_\nu \ge \chi^2_{\text{quan sát}})$. Xấp xỉ này cần phần lớn
ô có $E_{ij}\ge 5$, nên bảng kết quả có cột `pct_E_lt5`.

**Cramér's V.** $\varphi^2=\chi^2/n$ và $V=\sqrt{\varphi^2/\min(r-1,k-1)}\in[0,1]$: $V=0$ khi hai biến độc lập,
$V=1$ khi một biến xác định hoàn toàn biến kia. Bước này dùng $V$ chuẩn của scipy, **không** dùng hiệu chỉnh
chệch Bergsma (2013) vì scipy không có. Lượng hiệu chỉnh chỉ cỡ $(r-1)(k-1)/(n-1)$ trên $\varphi^2$: với
bảng lớn nhất ($45\times 9$, $\nu=352$) và $n\approx 9\times10^4$ thì lượng này khoảng $4\times10^{-3}$, nhỏ
không đáng kể so với các giá trị $\varphi^2$ quan sát được.

**Vì sao p-value gần như luôn bằng 0.** $\chi^2 = n\,\varphi^2$: với cùng một mức phụ thuộc $\varphi^2$, thống
kê tăng tỷ lệ thuận với $n$. Với $n\approx 9\times10^4$, chỉ một khác biệt rất nhỏ về thành phần lớp giữa
các donor cũng đẩy p-value xuống dưới mọi ngưỡng. Nó còn nhỏ hơn số dương nhỏ nhất mà dấu phẩy động biểu
diễn được (khoảng $10^{-308}$), nên `p_value` = 0 và `log10_p` = $-\infty$. Ngoài ra, các tế bào cùng donor
không độc lập với nhau, tức giả định i.i.d. của kiểm định bị vi phạm, nên p-value không mang ý nghĩa xác
suất chặt chẽ. Đại lượng cần đọc là **cỡ hiệu ứng $V$**.

**Donor–site confounding (gộp lẫn donor và site).** Khi mỗi donor (trừ một) chỉ được đo ở đúng một site,
$V(\text{DonorID},\text{Site})$ sẽ cao: không thể tách hiệu ứng donor (sinh học) khỏi hiệu ứng site
(kỹ thuật/batch). Hệ quả cho đánh giá donor-held-out: hiệu năng trên donor mới đo **đồng thời** khả năng
chuyển sang một donor mới và sang batch/site của donor đó. Nếu mô hình sai trên donor validation/test, dữ
liệu này không cho biết lỗi đến từ khác biệt sinh học hay từ batch. Mức độ ảnh hưởng còn tùy số donor train
đo cùng site với donor đó (xem phần Phát hiện).

**Hỗ trợ lớp (protocol §6).** $N_{d,c}=\big|\{d\in D_{\text{train}} : n_{d,c}\ge 1\}\big|$, trong đó
$D_{\text{train}}$ là tập 7 donor train và $n_{d,c}$ là số tế bào lớp $c$ của donor $d$. Protocol dùng
$m_f=2$ trong từng fold, rồi khóa $C_{\text{train}}=\{c: N_{d,c}\ge m\}$ với $m=q_{\max}+2$ ($q_{\max}$ là số
donor validation lớn nhất trong một fold, lấy từ fold manifest thật). Bước này **không** tính $m$ và
**không** khóa danh sách lớp.

### Cách thực hiện

1. Đếm `cell_type`, `DonorID`, `Site` bằng `pandas.Series.value_counts`. Tính $H$ bằng
   `scipy.stats.entropy(p)`, rồi suy ra $K_{\text{eff}}=e^H$, $J$ và $IR$.
2. Lập bảng chéo donor×site, lớp×donor, lớp×site bằng `pandas.crosstab` (số đếm) và
   `pandas.crosstab(..., normalize="index")` (tỷ lệ theo hàng).
3. Với ba cặp biến: `scipy.stats.chi2_contingency(O, correction=False)` cho $\chi^2$, p-value, bậc tự do và
   $E$; `scipy.stats.chi2.logsf(chi2, dof)/ln 10` cho $\log_{10}p$;
   `scipy.stats.contingency.association(O, method="cramer")` cho $V$. Bỏ hàng/cột rỗng trước khi tính.
4. Bảng audit 9 donor: vai trò (train/validation/test), site, số tế bào, số lớp quan sát được, 3 lớp chiếm
   tỷ lệ lớn nhất, và metadata donor (`DonorAge`, `DonorGender`, `DonorBMI`, `DonorBloodType`, `DonorRace`,
   `Ethnicity`, `DonorSmoker`, `QCMeds`, `VendorLot`, `Samplename`, `batch`).
5. Tính $N_{d,c}$ chỉ trên các cột donor train của bảng lớp×donor; vẽ histogram; lập bảng theo lớp với số
   tế bào ở mỗi split.
6. Đếm số tế bào mỗi split khi chưa lọc lớp và đối chiếu với bảng §3.1 của protocol. Thử hai họ quy tắc lọc
   để tìm quy tắc tái lập được số §3.1: $N_{d,c}\ge m$ trên train, và "lớp có mặt ở $\ge j$ trên 9 donor".
7. Coverage (chỉ mô tả): liệt kê các lớp có mặt ở donor validation/test nhưng có $N_{d,c}<m_f$.

Về rò rỉ: mục 4, quy tắc "9 donor" ở mục 6 và mục 7 dùng nhãn của donor `13272`/`28045` **chỉ để mô
tả/audit**, đúng như §3.2 yêu cầu. Không được dùng các bảng này để chọn lớp; danh sách lớp chỉ được khóa
từ $N_{d,c}$ tính trên train.

### Cách kiểm chứng

Các kiểm tra tự động là điều kiện mà **dữ liệu** phải thỏa nếu hợp lệ:

- Không thiếu `cell_type`/`DonorID`/`Site`.
- Tập donor có trong dữ liệu trùng đúng 7+1+1 donor của protocol, và ba tập rời nhau; mọi tế bào được gán
  đúng một vai trò.
- Tổng số đếm `cell_type` và tổng của mỗi bảng chéo bằng số tế bào; tổng train + val + test bằng số tế bào.
- Tổng số tế bào dùng để tính $N_{d,c}$ đúng bằng số tế bào của donor train, và $N_{d,c}\in[0,7]$.
- Khi chạy trên dữ liệu đầy đủ: số §3.1 của protocol phải được giải thích bởi một quy tắc lọc đã biết.
  Bảng `split_counts_vs_protocol` cho thấy quy tắc đó là quy tắc nào và nó dùng nhãn của donor nào.

Phép tính thống kê (chi-square, Cramér's V, entropy) do scipy/pandas thực hiện; không viết lại để đối chiếu.

### Cách đọc hình

- **Phân bố lớp**: trục số tế bào dùng thang log; màu thanh là $N_{d,c}$. Lớp vừa hiếm vừa ít donor (màu
  tối) dễ bị loại khỏi benchmark hoặc có F1 không ổn định.
- **Heatmap lớp×donor**: màu theo log số tế bào, ô xám là 0 tế bào; cột được nhóm thành train | validation
  | test. Hàng có nhiều ô xám là lớp đặc thù cho một vài donor.
- **Donor×site**: hàng chỉ có một ô khác 0 nghĩa là donor nằm trọn trong một site.
- **Thành phần theo donor**: mỗi cột là 100% tế bào của một donor, xếp chồng theo các lớp lớn. Cùng một màu
  mà chiều cao khác nhau giữa các donor là dấu hiệu dịch chuyển phân bố nhãn (label shift).
- **Ma trận Cramér's V**: số trong ô là $V$; đường chéo đặt bằng 1.
- **Histogram $N_{d,c}$**: số lớp theo số donor train mà lớp có mặt; vạch đứt là $m_f$.

### Hạn chế

- Nhãn `cell_type` do nhà cung cấp dữ liệu chú thích, nên phân bố lớp phản ánh cả quy trình chú thích.
- $V$ không có hướng và không chỉ ra lớp nào gây ra sự phụ thuộc; cần xem heatmap. Khi nhiều ô có
  $E_{ij}<5$, xấp xỉ $\chi^2$ kém chính xác (dùng $V$ như một thước đo mô tả thì ảnh hưởng ít hơn). $V$ không
  hiệu chỉnh chệch, nên với bảng lớn nó hơi cao hơn giá trị thật.
- $N_{d,c}$ tính cả donor chỉ có **một** tế bào của lớp; một tế bào lẻ (có thể do chú thích sai) cũng được đếm.
- 9 donor là cỡ mẫu rất nhỏ ở mức donor, nên mọi kết luận về biến thiên giữa các donor chỉ mang tính mô tả.
