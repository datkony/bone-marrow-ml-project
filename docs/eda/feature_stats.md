### Mục đích

Mô tả phân phối của **từng** gene (GEX) và **từng** protein (ADT), tách riêng hai modality, để
(i) đáp ứng yêu cầu thống kê ở proposal §5.1 (trung bình, trung vị, phương sai, SD, min, max, tứ phân vị,
IQR, skewness, kurtosis, tỷ lệ 0); (ii) phát hiện feature không bao giờ được đo thấy hoặc gần hằng
(phải xử lý trước z-score); (iii) kiểm tra quan hệ trung bình–phương sai của counts để biện minh cho việc
chọn HVG bằng `seurat_v3` trên counts và chuẩn hóa `normalize_total` + `log1p` (RNA), CLR (ADT).
Mặc định `scope="train"`: các thống kê này định hướng quyết định tiền xử lý nên chỉ dùng 7 donor train
(protocol §8.3); donor validation 13272 và test 28045 không tham gia.

### Lý thuyết và công thức

Ký hiệu: $x_{ij}$ là giá trị của feature $j$ ở tế bào $i$; $n$ là số tế bào trong phạm vi (`scope`);
$z_j$ là số tế bào có $x_{ij}=0$; $k_j=n-z_j$ là số tế bào phát hiện feature $j$ (`n_detected`).

- Trung bình $\mu_j=\frac1n\sum_i x_{ij}$; mô-men trung tâm bậc $r$: $m_{r,j}=\frac1n\sum_i (x_{ij}-\mu_j)^r$.
- Phương sai mẫu $s_j^2=\frac{1}{n-1}\sum_i (x_{ij}-\mu_j)^2$ (ddof = 1), SD $s_j=\sqrt{s_j^2}$, hệ số biến thiên $CV_j=s_j/\mu_j$.
- Skewness $g_{1,j}=m_{3,j}/m_{2,j}^{3/2}$; excess kurtosis $g_{2,j}=m_{4,j}/m_{2,j}^2-3$ (mô-men quần thể; phân phối
  chuẩn có $g_1=g_2=0$). Không xác định khi $m_{2,j}=0$.
- Tỷ lệ 0: $\pi_{0,j}=z_j/n$.
- Quantile mức $p$ (Hyndman–Fan loại 7): với $x_{(1)}\le\dots\le x_{(n)}$ là thống kê thứ tự, $h=(n-1)p$,
  $\ell=\lfloor h\rfloor$: $Q(p)=x_{(\ell+1)}+(h-\ell)\,(x_{(\ell+2)}-x_{(\ell+1)})$. $Q_1=Q(0{,}25)$,
  trung vị $=Q(0{,}5)$, $Q_3=Q(0{,}75)$, $IQR=Q_3-Q_1$.

**IQR = 0 và hàng rào Tukey.** Hàng rào Tukey gắn cờ $x<Q_1-1{,}5\,IQR$ hoặc $x>Q_3+1{,}5\,IQR$. Với feature
có $\pi_0\ge 0{,}75$ thì $Q_1=Q_3=0$ nên $IQR=0$ và hàng rào trên bằng 0: **mọi** giá trị dương — tức mọi lần
feature thực sự được đo thấy — đều bị coi là ngoại lai. Quy tắc khi đó chỉ lặp lại "có/không phát hiện",
không mang thông tin về cực trị, nên theo proposal §5.1 **không** dùng hàng rào Tukey cho feature có IQR = 0;
thay vào đó báo cáo tỷ lệ 0 và phân phối các giá trị khác 0.

**Quan hệ trung bình–phương sai.** Nếu counts của một feature theo phân phối Poisson với trung bình $\mu$ thì
$\mathrm{Var}=\mu$ và $P(X=0)=e^{-\mu}$. Phân phối nhị thức âm (NB) với tham số phân tán $\theta>0$ cho
$\mathrm{Var}=\mu+\mu^2/\theta$ và $P(X=0)=(1+\mu/\theta)^{-\theta}$; $\theta\to\infty$ trở về Poisson.
$\mathrm{Var}>\mu$ gọi là **quá phân tán** (overdispersion); nguồn gốc gồm khác biệt sinh học giữa loại tế bào,
khác biệt độ sâu giải trình tự và nhiễu kỹ thuật. Ở đây $\theta$ **chung** cho cả modality được ước lượng bằng
bình phương tối thiểu trên thang log:
$\hat\theta=\arg\min_\theta\sum_{j:\mu_j>0}\big[\log_{10}s_j^2-\log_{10}(\mu_j+\mu_j^2/\theta)\big]^2$
(tìm trên $\log_{10}\theta\in[-4,6]$). Để kiểm tra zero dư, mỗi feature còn có $\theta_j$ riêng theo moment:
$\theta_j=\mu_j^2/(s_j^2-\mu_j)$ nếu $s_j^2>\mu_j$ (ngược lại dùng Poisson); zero dư
$=\pi_{0,j}-(1+\mu_j/\theta_j)^{-\theta_j}$.

**Vì sao HVG `seurat_v3` trên counts.** Vì phương sai counts tăng theo trung bình, xếp hạng gene theo phương sai
thô sẽ chỉ chọn gene biểu hiện cao. `seurat_v3` khớp đường xu hướng $\log\mathrm{Var}$ theo $\log\mu$ trên
counts, chuẩn hóa từng gene theo phương sai kỳ vọng tại mức trung bình của nó rồi xếp hạng phương sai chuẩn hóa —
tức chọn gene biến thiên **vượt** mức kỳ vọng của mô hình đếm. Sau `log1p`, quan hệ trung bình–phương sai bị bóp
méo theo cách phụ thuộc pseudocount và độ sâu, nên mô hình đó không còn đúng; vì vậy proposal không trộn
workflow dispersion trên log với `seurat_v3`.

**Số 0 là quan sát hợp lệ.** Trong counts UMI, $x_{ij}=0$ nghĩa là không bắt được phân tử nào — một kết quả đo,
không phải ô thiếu dữ liệu. Nếu tỷ lệ 0 quan sát gần với NB kỳ vọng thì không cần mô hình "zero-inflated";
zero dư lớn và có hệ thống mới gợi ý cơ chế khác (hoặc hỗn hợp nhiều loại tế bào).

**Nguồn `lognorm`.** GEX: $y_{ij}=\log(1+10^4\,x_{ij}/\sum_{g\in GEX}x_{ig})$ (thư viện tính trên **mọi** gene GEX).
ADT: $CLR_{ij}=\log(1+x_{ij})-\frac{1}{P}\sum_{k=1}^{P}\log(1+x_{ik})$ với $P$ là số protein. Các phép này
theo từng tế bào nên không học tham số từ tập khác.

### Cách thực hiện

1. Lấy `layers["counts"]` của tế bào thuộc `scope`, tách GEX/ADT. Với `source="lognorm"`: GEX qua
   `src.eda.base.lognorm` (`scanpy.pp.normalize_total(target_sum=1e4)` + `scanpy.pp.log1p`), ADT qua
   `src.eda.base.clr` (CLR theo proposal).
2. Duyệt ma trận theo khối `chunk` cột (mặc định 500), làm dày từng khối dạng float64 (bộ nhớ ≈ $n\times500\times8$
   byte) và tính bằng thư viện: `np.mean`, `np.var(ddof=1)`, `np.percentile([25,50,75], method="linear")` (loại 7),
   `np.min/np.max`, `scipy.stats.skew(bias=True)`, `scipy.stats.kurtosis(fisher=True, bias=True)`, `(x==0).mean()`.
3. Tóm tắt mức ma trận cho từng modality (không gộp GEX với ADT): nnz, tỷ lệ ô bằng 0, trung bình/min/max mọi ô,
   trung vị của các thống kê theo feature, số feature IQR = 0, không phát hiện, gần hằng (SD $\le 10^{-8}$),
   tỷ lệ Var > μ, $\hat\theta$.
4. Khớp $\hat\theta$ bằng `scipy.optimize.minimize_scalar` (bounded); xác suất 0 kỳ vọng bằng `scipy.stats.poisson.pmf(0, μ)`
   và `scipy.stats.nbinom.pmf(0, θ, θ/(θ+μ))` (chỉ khi `source="counts"`).

### Cách kiểm chứng

- Thống kê đến trực tiếp từ numpy/scipy (không tự cài đặt), nên không cần bản tham chiếu thứ hai.
- Kiểm tra tự động: counts hữu hạn, không âm; với mọi feature $\min\le Q_1\le$ trung vị $\le Q_3\le\max$ và
  $0\le\pi_0\le1$.
- Kiểm tra bằng mắt: trên hình trung bình–phương sai, đường NB với $\hat\theta$ phải đi qua giữa đám điểm; với
  feature rất thưa, $s^2\approx\mu$ (điểm bám đường Poisson) vì gần như chỉ có giá trị 0 và 1.

### Cách đọc hình

- **Trung bình–phương sai (log–log):** mỗi điểm là một feature; đường đứt đỏ cam Var = μ (Poisson), đường xanh lá NB
  với $\hat\theta$. Điểm nằm trên đường Poisson là quá phân tán; ở μ lớn đám điểm cong lên theo $\mu^2/\theta$.
- **Tỷ lệ 0 theo trung bình:** điểm nằm trên đường kỳ vọng nghĩa là nhiều số 0 hơn mô hình dự đoán. Poisson đánh giá
  thấp số 0 ở μ trung bình; một $\theta$ chung chỉ là tham chiếu thô, so sánh định lượng dùng $\theta_j$
  (cột `excess_zero_nb_gene`).
- **Histogram** của trung bình, SD (trục log) và tỷ lệ 0; **skewness** (trục symlog): feature càng thưa càng lệch phải
  mạnh (một feature chỉ xuất hiện ở 1 tế bào có $g_1\approx\sqrt n$).
- **Top 30:** feature có trung bình lớn nhất và có độ phân tán Var/μ lớn nhất (với Poisson Var/μ = 1).

### Hạn chế

- $\theta$ chung là một tóm tắt thô: mỗi gene có độ phân tán riêng, và dữ liệu là hỗn hợp nhiều loại tế bào, nhiều
  donor, độ sâu khác nhau — quá phân tán quan sát được một phần là do dị biệt giữa tế bào, không chỉ do nhiễu đếm.
- Ở nguồn `counts` thống kê chưa chuẩn hóa theo độ sâu; trung bình/phương sai phản ánh cả khác biệt library size.
- ADT có nền (background) từ kháng thể không đặc hiệu nên tỷ lệ 0 thấp; mô hình Poisson/NB chỉ là tham chiếu.
- Skewness/kurtosis của feature rất thưa bị chi phối bởi vài giá trị khác 0, chỉ nên đọc như chỉ báo độ thưa.
- Thống kê trên `scope="train"` không nói gì về phân phối ở donor validation/test (dịch chuyển phân bố xét ở bước khác).
