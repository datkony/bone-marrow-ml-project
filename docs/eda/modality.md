### Mục đích

Trước khi mô hình hóa, bước này trả lời bốn câu hỏi:

1. RNA (GEX) và protein bề mặt (ADT) khác nhau thế nào về độ thưa, độ sâu và số feature phát hiện. Câu trả lời
   cho thấy vì sao mỗi modality cần một cách tiền xử lý riêng: RNA dùng `normalize_total` + `log1p`, ADT dùng CLR.
2. Với các cặp gene–protein trùng tên, mRNA và protein tương quan ra sao.
3. Nhãn `cell_type` có **ý nghĩa sinh học** không, tức là marker kinh điển có cao nhất ở đúng dòng tế bào không.
4. Embedding do nhà cung cấp tính sẵn (`obsm`) có dùng được để đánh giá cấu trúc nhãn hay hiệu ứng donor/site không.

Mặc định `scope="train"`, tức chỉ dùng 7 donor train (protocol §8.3).

### Lý thuyết và công thức

**Ký hiệu.**

- $x_{ig}$: UMI count của gene $g$ trong tế bào $i$ (`layers["counts"]`, khối GEX, $G$ gene).
- $a_{ij}$: count của protein $j$ (khối ADT, $J=134$ protein).
- $n$: số tế bào trong `scope`; $F$: số feature của một khối.

**Độ thưa, tổng counts và số feature phát hiện.**

- Độ thưa: $\text{sparsity}=1-\dfrac{\#\{(i,f):c_{if}\neq0\}}{nF}$.
- Tổng counts của tế bào: $N_i=\sum_f c_{if}$.
- Số feature phát hiện: $d_i=\#\{f:c_{if}>0\}$.

Vì $G\gg J$, $d_i$ được so sánh dưới dạng tỷ lệ $d_i/F$.

**RNA log-CP10k** (`base.lognorm`, dùng `scanpy.pp.normalize_total(target_sum=1e4)` rồi `scanpy.pp.log1p`):

$$y_{ig}=\log\!\left(1+10^4\,\frac{x_{ig}}{\sum_{g'=1}^{G}x_{ig'}}\right)$$

Mẫu số là tổng counts trên **toàn bộ** gene RNA (library size). Vì vậy phải chuẩn hóa trên mọi gene trước, rồi
mới lấy các cột gene cần dùng.

**ADT CLR** (`base.clr`, proposal §5.1):

$$\mathrm{CLR}_{ij}=\log(a_{ij}+1)-\frac1J\sum_{k=1}^{J}\log(a_{ik}+1)$$

Pseudocount 1 cho phép xử lý $a_{ij}=0$. Phép trừ trung bình log biểu diễn protein $j$ **tương đối** so với mức
protein chung của tế bào $i$.

**Tương quan hạng Spearman** (`scipy.stats.spearmanr`). Với cặp $p=(g,j)$:

$$\rho_p=\mathrm{corr}_{\text{Pearson}}\big(R(y_{\cdot g}),R(\mathrm{CLR}_{\cdot j})\big)$$

Ở đây $R(\cdot)$ là hạng của các giá trị trên $n$ tế bào; các giá trị bằng nhau nhận hạng trung bình. Spearman đo
quan hệ **đơn điệu**, không giả định tuyến tính hay phân phối chuẩn.

Kỳ vọng $\rho_p$ **dương nhưng vừa phải**, vì bốn lý do:

- Dịch mã được điều hòa riêng, nên lượng protein không tỷ lệ cố định với mRNA.
- Protein bề mặt có thời gian bán hủy dài hơn mRNA nhiều. Protein phản ánh lịch sử biểu hiện, còn mRNA chỉ là
  ảnh chụp tức thời.
- RNA đơn bào bị *dropout*: hiệu suất bắt mRNA thấp tạo ra nhiều số 0 kỹ thuật.
- ADT có nền không đặc hiệu (kháng thể bám nền), nên protein vắng mặt vẫn có count > 0.

**Kiểm tra marker.** Ký hiệu:

- $v_{if}$: giá trị của marker $f$ ở tế bào $i$ ($y$ cho RNA, CLR cho ADT).
- $n_c$: số tế bào của lớp $c$.

Trung bình lớp là $\bar m_{fc}=\frac1{n_c}\sum_{i\in c}v_{if}$. Chuẩn hóa z **giữa các lớp**:

$$z_{fc}=\frac{\bar m_{fc}-\mu_f}{\sigma_f}$$

với $\mu_f,\sigma_f$ là trung bình và độ lệch chuẩn của $\{\bar m_{fc}\}_c$. Marker "đạt" nếu
$\arg\max_c\bar m_{fc}$ thuộc tập lớp kỳ vọng (ví dụ ADT CD14 → Mono CD14+).

**Silhouette** (`sklearn.metrics.silhouette_score`, khoảng cách Euclid). Với tế bào $i$:

- $a_i$: khoảng cách trung bình từ $i$ tới các tế bào cùng nhãn.
- $b_i$: giá trị nhỏ nhất, xét trên các nhãn khác, của khoảng cách trung bình từ $i$ tới các tế bào mang nhãn đó.
- $s_i=\dfrac{b_i-a_i}{\max(a_i,b_i)}$; $s_i=0$ nếu nhãn của $i$ chỉ có 1 tế bào.

Điểm $S=\frac1n\sum_is_i\in[-1,1]$: gần 1 là các nhóm tách biệt, gần 0 là chồng lấn, âm là trộn lẫn.

**Kiểm tra embedding tính riêng từng batch.** Hồi quy tuyến tính (`sklearn.linear_model.LinearRegression`)
$\mathrm{PC1}_i\approx\beta_0+\sum_j\beta_j\,\mathrm{CLR}_{ij}$, với PC1 là cột đầu của `ADT_X_pca`. Xét hệ số xác
định $R^2$:

- Nếu PCA được tính **chung** trên CLR thì PC1 là một tổ hợp tuyến tính cố định của CLR, nên $R^2\approx1$ cả khi
  gộp mọi batch.
- Nếu PCA được tính **riêng từng batch** (mỗi batch một cơ sở PC) thì $R^2\approx1$ trong từng batch nhưng thấp
  hơn rõ khi gộp. Ngoài ra, trung bình PC1 của mỗi batch đều ≈ 0, vì mỗi batch được định tâm riêng.

### Cách thực hiện

1. **Hai modality.** Lấy tế bào trong `scope`. Tính độ thưa, $N_i$, $d_i$ cho GEX và ADT trực tiếp từ ma trận thưa
   (`indptr`, `sum`). Spearman giữa $N_i^{GEX}$ và $N_i^{ADT}$ dùng `scipy.stats.spearmanr`.
2. **Cặp gene–protein trùng tên.** Tìm tên xuất hiện ở cả GEX và ADT; khóa định danh vẫn gồm modality.
   - RNA: tính `base.lognorm` trên mọi gene của từng khối 10.000 tế bào, rồi lấy các cột gene trùng tên.
   - ADT: tính `base.clr` trên cả 134 protein, rồi lấy các cột trùng tên.
   - Tính $\rho_p$ bằng `scipy.stats.spearmanr`.
3. **Kiểm tra marker.** Chọn marker kinh điển có trong dữ liệu:
   - ADT: CD14, CD16, CD19, CD20, IgD, CD38, CD3, CD4, CD8, TCRVa7.2, TCRVd2, CD56, CD123, CD1c, CD141, CD71.
   - RNA: CD34, MPO, HBB, LYZ, CD14, FCGR3A, MS4A1, CD79A, IGKC, CD3E, CD8A, NKG7.
   - Panel ADT **không có CD34**, nên CD34 được kiểm ở mức RNA.
   - Chỉ xét lớp có ≥ `min_class_cells` tế bào trong scope. Nếu toàn bộ lớp kỳ vọng của một marker bị loại, marker
     đó được ghi "không kiểm được", không tính là sai.
4. **Embedding nhà cung cấp.** `obsm` gồm GEX_X_pca và ADT_X_pca (50 chiều), GEX_X_umap và ADT_X_umap. Nhà cung cấp
   tính các embedding này trên **mọi** tế bào, kể cả donor validation/test, nên chúng **chỉ dùng để trực quan hóa và
   kiểm tra hợp lý, không bao giờ dùng làm feature mô hình** (protocol §8.3). Các bước:
   - Chạy kiểm tra "tính riêng từng batch" ở trên.
   - Vẽ UMAP theo `cell_type` trong một batch tham chiếu, UMAP RNA cho từng batch, và UMAP gộp theo `DonorID`/`Site`.
     Mọi hình dùng **cùng** `n_plot` tế bào, lấy mẫu một lần với seed cố định.
   - Silhouette gộp: trên `n_silhouette` tế bào lấy ngẫu nhiên độc lập với nhãn, theo `cell_type`, `DonorID`, `Site`.
   - Silhouette trong batch: theo `cell_type`, với ≤ `n_silhouette_batch` tế bào ngẫu nhiên mỗi batch. Trong một
     batch, donor và site là hằng, nên không tính được silhouette theo hai nhãn này.

### Cách kiểm chứng

Các phép tính chuẩn dùng thư viện (scanpy, scipy, sklearn) và không viết lại bằng tay. Các kiểm tra tự động dưới
đây kiểm **dữ liệu**:

- Ma trận counts không lưu số 0 tường minh. Nếu có, $d_i$ đếm từ `indptr` sẽ sai.
- ADT ít thưa hơn GEX.
- Trung vị $\rho_p>0$, tức RNA và protein cùng tên tương quan dương.
- Với mỗi marker, lớp có trung bình cao nhất thuộc dòng tế bào kỳ vọng.
- `obsm` là hệ tọa độ chung cho mọi batch. Kiểm tra này **không đạt** khi $R^2$ trong batch > 0,99 còn $R^2$ gộp
  < 0,9.
- Silhouette theo `cell_type` trong từng batch > 0.

### Cách đọc hình

- **modality_overview**
  - Cột độ thưa và histogram $\log_{10}(N_i+1)$, $d_i/F$.
  - ADT kỳ vọng ít số 0 hơn và mỗi tế bào phát hiện phần lớn panel; RNA chỉ phát hiện một phần nhỏ gene.
- **matched_pairs_rho**
  - Mỗi thanh là $\rho_p$ của một cặp; đường đứt là trung vị.
  - Phần lớn thanh nên dương.
- **matched_pairs_scatter**
  - Hàng trên là 3 cặp tương quan mạnh nhất, hàng dưới là 3 cặp yếu nhất.
  - Dải dọc tại RNA = 0 là dropout: mRNA bằng 0 nhưng protein vẫn đo được.
- **marker_heatmap**
  - Hàng là marker, cột là lớp, sắp theo dòng tế bào.
  - Ô đỏ là lớp có trung bình cao hơn các lớp khác.
  - Khung đen đánh dấu lớp kỳ vọng. Ký hiệu ● (đúng) hoặc ✕ (sai) nằm tại lớp có trung bình cao nhất.
- **umap_cell_type**
  - Chỉ vẽ một batch. Mỗi số là một lớp, đặt tại trung vị cụm của lớp đó.
  - Các lớp nên chiếm vùng riêng, và lớp cùng dòng nên nằm cạnh nhau.
- **umap_by_batch**
  - Mỗi ô là một batch với hệ tọa độ riêng.
  - Trong mỗi ô, các nhóm dòng nên tách cụm.
  - Hình dạng khác nhau giữa các ô chứng tỏ embedding được tính riêng từng batch.
- **umap_donor_site**
  - Hình vẽ gộp các batch. Màu trộn đều ở đây **không** chứng minh hiệu ứng lô yếu, vì các batch không chung tọa độ.
  - Hình này chỉ để cảnh báo, không dùng để kết luận.
- **silhouette**
  - Cột "trong batch" nên dương rõ.
  - Các cột "gộp" không diễn giải được.

### Hạn chế

- **Embedding nhà cung cấp.** Chúng được tính riêng cho từng batch, trên mọi tế bào, bằng quy trình nhóm không kiểm
  soát. Hệ quả:
  - Không trả lời được câu hỏi "cấu trúc theo nhãn mạnh hơn theo donor/site" từ `obsm`. Câu hỏi này phải làm lại
    trên biểu diễn nhóm tự fit trên train (PCA-90, totalVI; proposal §5.1).
  - Silhouette trong batch chỉ là chẩn đoán.
- **Silhouette.** Khoảng cách Euclid ưu tiên cụm lồi, nên lớp có hình kéo dài (quỹ đạo biệt hóa) cho silhouette
  thấp dù vẫn tách được. 45 lớp gồm nhiều lớp con rất giống nhau (ví dụ các nhóm CD8+ T), nên $S$ tuyệt đối thấp.
- **Cặp trùng tên.** Tên trùng giữa GEX và ADT không bảo đảm cùng phân tử (protein có thể là phức hợp hoặc isoform).
  $\rho_p$ còn chịu ảnh hưởng của nền kháng thể và độ sâu giải trình tự.
- **Kiểm tra marker.** Đây là điều kiện cần, không đủ:
  - Nhãn có thể đã được suy ra một phần từ chính các marker này (proposal §5.1, "Nguồn gốc và giới hạn ground
    truth"), nên đạt kiểm tra không phải là xác nhận sinh học độc lập.
  - Tập lớp kỳ vọng dựa trên kiến thức nền và có thể bỏ sót biểu hiện ngoài dòng. Ví dụ: CD56 có ở một số tế bào
    γδT; CD4 có ở monocyte; CD38 cao ở tế bào B chuyển tiếp, tế bào plasma và tiền thân.
  - Lớp nhỏ cho trung bình nhiễu.
  - Minh bạch: lớp `Transitional B` được thêm vào tập lớp kỳ vọng của ADT CD38 **sau khi đã xem dữ liệu**
    (kiểu hình CD24hi CD38hi kinh điển). Kiểm tra này vì vậy không hoàn toàn được định trước.
- **Embedding `obsm` của nhà cung cấp** được tính riêng từng batch (R² CLR → `ADT_X_pca[:,0]` ≈ 1 trong batch,
  thấp khi gộp), nên không dùng để so sánh cấu trúc giữa batch/donor; câu hỏi nhãn so với donor chuyển sang bước
  PCA/totalVI fit trên train của nhóm.
