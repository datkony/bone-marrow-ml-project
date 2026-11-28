### Mục đích

Mô tả phân phối của **từng** gene (GEX) và **từng** protein (ADT), tách riêng hai modality:
(i) thống kê theo proposal §5.1 (trung bình, trung vị, phương sai, SD, min, max, tứ phân vị, IQR, skewness, kurtosis,
tỷ lệ 0) và ngoại lai theo hàng rào Tukey (§5.1 (vi)); (ii) feature không bao giờ phát hiện hoặc gần hằng;
(iii) quan hệ trung bình–phương sai của counts, cơ sở cho HVG `seurat_v3` trên counts. Mặc định `scope="train"`
(protocol §8.3).

### Lý thuyết và công thức

$x_{ij}$ = giá trị feature $j$ ở tế bào $i$; $n$ = số tế bào trong `scope`; $k_j$ = số tế bào $x_{ij}\neq0$ (`n_detected`).

| Thống kê | Công thức |
|---|---|
| Trung bình | $\mu_j=\frac1n\sum_i x_{ij}$ |
| Phương sai, SD, CV | $s_j^2=\frac1{n-1}\sum_i(x_{ij}-\mu_j)^2$, $s_j$, $s_j/\mu_j$ |
| Skewness | $g_1=m_3/m_2^{3/2}$, $m_r=\frac1n\sum_i(x_{ij}-\mu_j)^r$ |
| Excess kurtosis | $g_2=m_4/m_2^2-3$ (chuẩn: $g_1=g_2=0$) |
| Tỷ lệ 0 | $\pi_{0,j}=1-k_j/n$ |
| Quantile (Hyndman–Fan 7) | $h=(n-1)p$, $\ell=\lfloor h\rfloor$: $Q(p)=x_{(\ell+1)}+(h-\ell)(x_{(\ell+2)}-x_{(\ell+1)})$; $IQR=Q_3-Q_1$ |

**Hàng rào Tukey.** Với feature có $IQR>0$: số và % giá trị ngoài $[Q_1-1{,}5\,IQR,\;Q_3+1{,}5\,IQR]$ (`n_tukey_out`,
`pct_tukey_out`).

**Vì sao IQR = 0 cần xử lý riêng.** Khi $\pi_0\ge0{,}75$ thì $Q_1=Q_3=0$, hàng rào trên bằng 0 ⇒ **mọi** giá trị dương
(mọi lần feature được đo thấy) bị coi là ngoại lai — quy tắc chỉ lặp lại "có/không phát hiện". Với các feature này báo cáo
phân vị 25/50/75 của **các giá trị khác 0** (`nz_q1`, `nz_median`, `nz_q3`) cùng tỷ lệ 0.

**Quan hệ trung bình–phương sai.** Poisson: $\mathrm{Var}=\mu$, $P(0)=e^{-\mu}$. Nhị thức âm (NB):
$\mathrm{Var}=\mu+\mu^2/\theta$, $P(0)=(1+\mu/\theta)^{-\theta}$. θ chung của modality:
$\hat\theta=\arg\min_\theta\sum_{j:\mu_j>0}[\log_{10}s_j^2-\log_{10}(\mu_j+\mu_j^2/\theta)]^2$, $\log_{10}\theta\in[-4,6]$.
θ riêng theo moment: $\theta_j=\mu_j^2/(s_j^2-\mu_j)$ nếu $s_j^2>\mu_j$ (ngược lại Poisson); zero dư
$=\pi_{0,j}-(1+\mu_j/\theta_j)^{-\theta_j}$.

**Vì sao HVG `seurat_v3` trên counts.** Phương sai counts tăng theo trung bình; `seurat_v3` khớp xu hướng
$\log\mathrm{Var}\sim\log\mu$ trên counts và chọn gene biến thiên **vượt** mức kỳ vọng. Sau `log1p` quan hệ này bị bóp méo,
nên không trộn workflow dispersion trên log với `seurat_v3`.

**Nguồn `lognorm`.** GEX $\log(1+10^4x_{ij}/\sum_{g}x_{ig})$; ADT CLR $\log(1+x_{ij})-\frac1P\sum_k\log(1+x_{ik})$.

### Cách thực hiện

1. Counts của `scope`, tách GEX/ADT; `source="lognorm"` dùng `base.lognorm` / `base.clr`.
2. Duyệt khối `chunk` cột (500), làm dày float64 ($\approx n\times500\times8$ byte); mỗi khối:
   `scipy.stats.describe(axis=0)` (mean, variance ddof=1, min/max, skewness/kurtosis bias=True, Fisher),
   `np.percentile([25,50,75])` (loại 7), đếm ngoài hàng rào Tukey, `np.nanpercentile` của giá trị khác 0 cho cột IQR = 0.
3. Tóm tắt mức ma trận mỗi modality: tỷ lệ ô 0, số feature IQR > 0 / = 0, trung vị % ngoài Tukey, không phát hiện, gần hằng
   (SD ≤ $10^{-8}$), tỷ lệ Var > μ, $\hat\theta$.
4. $\hat\theta$ bằng `scipy.optimize.minimize_scalar` (bounded); $P(0)$ bằng `scipy.stats.poisson.pmf` và
   `scipy.stats.nbinom.pmf` (chỉ `source="counts"`).

### Cách kiểm chứng

- Không có kiểm chứng tự động: thống kê do numpy/scipy tính; tính hợp lệ của counts đã kiểm ở `integrity`.
- Kiểm bằng mắt: đường NB với $\hat\theta$ đi qua giữa đám điểm; feature rất thưa bám đường Poisson.

### Cách đọc hình

| Hình | Đọc |
|---|---|
| `mean_variance` | đứt cam đỏ = Poisson, xanh lá = NB; điểm trên Poisson = quá phân tán |
| `zero_rate_vs_mean` | điểm trên đường = nhiều số 0 hơn mô hình; so sánh định lượng dùng θ_j (`excess_zero_nb_gene`) |
| `feature_stat_histograms` | trung bình, SD (log, bỏ 0), tỷ lệ 0; GEX dồn về tỷ lệ 0 gần 1, ADT thấp |
| `skewness_distribution` | symlog; feature càng thưa càng lệch phải (tối đa $\approx\sqrt n$) |
| `top_features` | top trung bình và top Var/μ (Poisson: Var/μ = 1) |

### Hạn chế

- θ chung là tóm tắt thô; quá phân tán một phần do dị biệt giữa loại tế bào/donor/độ sâu.
- Nguồn `counts` chưa chuẩn hóa độ sâu.
- ADT có nền kháng thể ⇒ ít số 0; Poisson/NB chỉ là tham chiếu.
- Skewness/kurtosis và % ngoài Tukey của feature thưa bị chi phối bởi vài giá trị khác 0.
- Thống kê trên train không nói gì về validation/test.
