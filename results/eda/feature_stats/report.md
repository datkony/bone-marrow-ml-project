# Thống kê mô tả theo đặc trưng và toàn ma trận (counts và X)

Bước `feature_stats` · 90,261 tế bào × 14,087 đặc trưng · seed 30
· tham số: `{'scope': 'train', 'chunk': 500}`

## Lý thuyết và phương pháp

### Mục đích

Thống kê mô tả theo **từng đặc trưng** (gene/protein) và trên **toàn ma trận**, báo cáo riêng RNA (GEX) và ADT, riêng hai nguồn
`layers["counts"]` và `X` (proposal §5.1; Bảng 3 TN1; GĐ1 “thống kê từng đặc trưng và tổng thể theo RNA/ADT”).
Cấu hình chính `scope="train"` (`configs/eda.yaml`): §5.1 chỉ cho gắn cờ Tukey "trên từng feature của train", nên mọi thống kê đặc trưng tính trên 7 donor train, không dùng donor validation 13272 / test 28045; `scope` nhận `all | train | val | test` (mặc định code `all`).

### Thống kê (§5.1)

$x_{ij}$ = giá trị đặc trưng $j$ ở tế bào $i$, $n$ tế bào. Theo đặc trưng: trên cột $j$. Toàn ma trận: trên mọi $N=n\cdot F$
phần tử của một khối (nguồn × modality).

| Thống kê | Công thức |
|---|---|
| Trung bình | $\mu=\frac1N\sum x$ |
| Phương sai, SD | $s^2=\frac1{N-1}\sum(x-\mu)^2$, $s$ |
| CV | $s/\mu$ |
| Min, max, Q1, trung vị, Q3 | phân vị loại 7: $h=(N-1)p$, $Q(p)=x_{(\lfloor h\rfloor)}+(h-\lfloor h\rfloor)(x_{(\lfloor h\rfloor+1)}-x_{(\lfloor h\rfloor)})$ |
| IQR | $Q_3-Q_1$ |
| Skewness | $g_1=m_3/m_2^{3/2}$, $m_k=\frac1N\sum(x-\mu)^k$ |
| Excess kurtosis | $g_2=m_4/m_2^2-3$ |
| Tỷ lệ 0 | $\#\{x=0\}/N$ |

**Ngoại lệ (§5.1 “kiểm tra … ngoại lệ”).** Hàng rào Tukey $[Q_1-1{,}5\,IQR,\;Q_3+1{,}5\,IQR]$; đếm số và % giá trị nằm ngoài
(`n_tukey_out`, `pct_tukey_out`) khi $IQR>0$.
**$IQR=0$** (tỷ lệ 0 ≥ 75% ⇒ $Q_1=Q_3=0$): hàng rào suy biến, mọi giá trị khác 0 đều “ngoại lệ”, nên không đếm; thay bằng
Q1/trung vị/Q3 của các giá trị khác 0 (`nz_q1`, `nz_median`, `nz_q3`).

### Cách thực hiện

- Theo đặc trưng: duyệt khối `chunk` cột (500), làm dày float64; `scipy.stats.describe` (variance ddof=1, skewness/kurtosis
  bias=True, Fisher), `np.percentile`, `np.nanpercentile` cho giá trị khác 0.
- Toàn ma trận (`matrix_stats`): không làm dày; phần tử không lưu = 0. Mô men $\sum_{\text{nnz}}(x-\mu)^k+n_0(-\mu)^k$;
  phân vị lấy thống kê thứ tự từ nnz đã sắp và khối $n_0$ số 0. Tự kiểm `features.selfcheck()` so với numpy/scipy trên ma trận dày.
- Không cộng cột trùng tên (§5.1): mỗi đặc trưng giữ một dòng, nhận diện bằng (`modality`, `feature`).

### Bảng

- `per_feature_stats`: một dòng / (nguồn, modality, đặc trưng); thêm `n_nonzero`.
- `matrix_stats`: một dòng / (nguồn, modality): thống kê toàn ma trận + số đặc trưng toàn 0, số đặc trưng $IQR>0$ / $=0$,
  trung vị `pct_tukey_out` theo đặc trưng.

### Hình (mỗi nguồn `counts`, `X` một bộ; loại theo §5.1)

| Hình | Loại | Đọc |
|---|---|---|
| `<nguồn>_feature_stat_histograms` | histogram | mean, SD, CV (log, bỏ 0), tỷ lệ 0, skewness theo đặc trưng; hàng trên GEX, dưới ADT |
| `<nguồn>_matrix_value_density` | mật độ | histogram chuẩn hóa của $\log_{10}$ giá trị > 0 trên toàn ma trận; tỷ lệ 0 ở tiêu đề |
| `<nguồn>_adt_boxplot` | boxplot | 134 protein, râu = 1,5·IQR (cùng hàng rào Tukey ở bảng); trục symlog khi giá trị > 50 |

Boxplot chỉ vẽ ADT: 13.953 hộp GEX không đọc được; tứ phân vị và ngoại lệ GEX có trong `per_feature_stats`.

### Cách đọc kết quả

Mức tham chiếu ngoại lệ: với phân phối chuẩn, $Q_3+1{,}5\,IQR = 4z_{0,75}\sigma \approx 2{,}698\sigma$ nên ≈0,70% giá trị nằm
ngoài hàng rào Tukey (Hoaglin, Iglewicz & Tukey, 1986, *JASA* 81(396)); tỷ lệ vượt xa mức này cho biết đuôi dài.

### Hạn chế

- `counts` chưa chuẩn hóa độ sâu; `X` là ma trận nhà cung cấp, dạng biến đổi xác minh ở `integrity` (GĐ1).
- Với đặc trưng thưa, skewness/kurtosis do vài giá trị khác 0 chi phối.

## Kiểm chứng tự động (0/0 đạt)

| Kiểm tra | Kết quả | Chi tiết |
|---|---|---|

## Phát hiện

- counts/GEX (71,861 × 13,953): tỷ lệ 0 = 89.75%; mean = 0.4004, median = 0, SD = 21.73, max = 35451; 0 đặc trưng toàn 0; IQR > 0 ở 1,356 đặc trưng (trung vị 5.49% ngoài hàng rào Tukey), IQR = 0 ở 12,597.
- counts/ADT (71,861 × 134): tỷ lệ 0 = 16.21%; mean = 23.52, median = 4, SD = 181.3, max = 25412; 0 đặc trưng toàn 0; IQR > 0 ở 134 đặc trưng (trung vị 9.24% ngoài hàng rào Tukey), IQR = 0 ở 0.
- X/GEX (71,861 × 13,953): tỷ lệ 0 = 89.75%; mean = 1.674, median = 0, SD = 884, max = 2.10789e+07; 0 đặc trưng toàn 0; IQR > 0 ở 1,356 đặc trưng (trung vị 6.49% ngoài hàng rào Tukey), IQR = 0 ở 12,597.
- X/ADT (71,861 × 134): tỷ lệ 0 = 16.21%; mean = 0.7494, median = 0.5451, SD = 0.7565, max = 7.76402; 0 đặc trưng toàn 0; IQR > 0 ở 134 đặc trưng (trung vị 2.82% ngoài hàng rào Tukey), IQR = 0 ở 0.

## Diễn giải kết quả

- RNA có 90% số 0, ADT 16%; trung bình counts mỗi phần tử ADT gấp 59 lần RNA (hơn một bậc độ lớn) ⇒ hai khối phải chuẩn hóa riêng (log1p cho RNA, CLR cho ADT) rồi mới ghép (§5.1).
- 12,597/13,953 gene (90%) có IQR = 0 ⇒ hàng rào Tukey vô nghĩa với các gene này, nên chỉ mô tả bằng phân vị giá trị khác 0 (`nz_*`).
- Mỗi protein ADT có trung vị 9.2% counts ngoài hàng rào Tukey, vượt xa 0.7% của phân phối chuẩn ⇒ đuôi phải dài tự nhiên của counts, không phải lỗi; trên X_ADT (dạng log) còn 2.8% ⇒ biến đổi log/CLR (§5.1) nén đuôi này.
- Max X_GEX = 2.11e+07, gấp 595 lần max counts ⇒ chia cho size factor nhỏ khuếch đại giá trị cực trị; không dùng X làm đầu vào (§5.1).

## Hình

### counts_matrix_value_density

![counts_matrix_value_density](figures/counts_matrix_value_density.png)

Mật độ giá trị > 0 trên toàn ma trận, RNA và ADT riêng; nguồn layers["counts"], scope = train, n = 71,861.

### counts_adt_boxplot

![counts_adt_boxplot](figures/counts_adt_boxplot.png)

Boxplot từng protein ADT (Tukey 1,5·IQR); nguồn layers["counts"], scope = train, n = 71,861.

### X_matrix_value_density

![X_matrix_value_density](figures/X_matrix_value_density.png)

Mật độ giá trị > 0 trên toàn ma trận, RNA và ADT riêng; nguồn X, scope = train, n = 71,861.

### X_adt_boxplot

![X_adt_boxplot](figures/X_adt_boxplot.png)

Boxplot từng protein ADT (Tukey 1,5·IQR); nguồn X, scope = train, n = 71,861.

### counts_feature_stat_histograms

![counts_feature_stat_histograms](figures/counts_feature_stat_histograms.png)

Histogram mean, SD, CV, tỷ lệ 0, skewness theo đặc trưng; nguồn layers["counts"], scope = train, n = 71,861.

### X_feature_stat_histograms

![X_feature_stat_histograms](figures/X_feature_stat_histograms.png)

Histogram mean, SD, CV, tỷ lệ 0, skewness theo đặc trưng; nguồn X, scope = train, n = 71,861.

## Bảng

- [`per_feature_stats.csv`](tables/per_feature_stats.csv)
- [`matrix_stats.csv`](tables/matrix_stats.csv)
