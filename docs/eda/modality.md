### Mục đích

1. RNA (GEX) và protein (ADT) khác nhau về độ thưa, độ sâu, số feature phát hiện ⇒ mỗi modality cần tiền xử lý riêng
   (RNA `normalize_total` + `log1p`, ADT CLR).
2. Tương quan mRNA–protein của các cặp trùng tên.
3. Nhãn `cell_type` có ý nghĩa sinh học không (marker kinh điển cao nhất ở đúng dòng).
4. Embedding `obsm` của nhà cung cấp có dùng được để đánh giá cấu trúc nhãn / hiệu ứng donor–site không.

Mặc định `scope="train"` (protocol §8.3).

### Lý thuyết và công thức

$x_{ig}$ = UMI gene $g$ ($G$ gene), $a_{ij}$ = count protein $j$ ($J=134$), $n$ = số tế bào trong `scope`, $F$ = số feature.

| Đại lượng | Công thức |
|---|---|
| Độ thưa | $1-\#\{c_{if}\neq0\}/(nF)$ |
| Tổng counts, số feature phát hiện | $N_i=\sum_f c_{if}$, $d_i=\#\{f:c_{if}>0\}$ (so sánh $d_i/F$) |
| RNA log-CP10k (`base.lognorm`) | $y_{ig}=\log(1+10^4x_{ig}/\sum_{g'}x_{ig'})$ — chuẩn hóa trên **mọi** gene rồi mới lấy cột |
| ADT CLR (`base.clr`) | $\log(a_{ij}+1)-\frac1J\sum_k\log(a_{ik}+1)$ |
| Spearman | $\rho_p=\operatorname{corr}(R(y_{\cdot g}),R(\mathrm{CLR}_{\cdot j}))$, $R$ = hạng (ties lấy hạng trung bình) |
| Trung bình marker theo lớp | $\bar m_{fc}=\frac1{n_c}\sum_{i\in c}v_{if}$ |
| z giữa các lớp | $z_{fc}=(\bar m_{fc}-\mu_f)/\sigma_f$ ($\sigma_f$ ddof 0; marker hằng ⇒ $z=0$) |
| Silhouette | $s_i=(b_i-a_i)/\max(a_i,b_i)$, $S=\frac1n\sum s_i\in[-1,1]$ (Euclid) |

$\rho_p$ kỳ vọng dương nhưng vừa phải: điều hòa dịch mã, protein bán hủy lâu hơn mRNA, dropout RNA, nền kháng thể ADT.

Marker "đạt" nếu $\arg\max_c\bar m_{fc}$ thuộc tập lớp kỳ vọng.

**Embedding tính riêng từng batch?** Hồi quy `LinearRegression` $\mathrm{PC1}_i\approx\beta_0+\sum_j\beta_j\mathrm{CLR}_{ij}$
(PC1 = cột đầu `ADT_X_pca`). PCA chung ⇒ $R^2\approx1$ cả khi gộp; PCA riêng từng batch ⇒ $R^2\approx1$ trong batch nhưng
thấp khi gộp, và trung bình PC1 mỗi batch ≈ 0.

### Cách thực hiện

1. **Hai modality.** Độ thưa, $N_i$, $d_i$ từ `ctx.qc_metrics` (`scanpy.pp.calculate_qc_metrics`); Spearman $N^{GEX}$–$N^{ADT}$
   bằng `scipy.stats.spearmanr` trên `scope`.
2. **Cặp trùng tên.** RNA `base.lognorm` theo khối 10.000 tế bào rồi lấy cột; ADT `base.clr` trên 134 protein; `spearmanr`.
3. **Marker.** Trung bình lớp `pandas.DataFrame.groupby(cell_type).mean()`, z bằng `scipy.stats.zscore(axis=0)` +
   `np.nan_to_num`. Chỉ lớp có ≥ `min_class_cells` tế bào trong scope; marker mà mọi lớp kỳ vọng bị loại ⇒ "không kiểm được".
   - ADT: CD14, CD16, CD19, CD20, IgD, CD38, CD3, CD4, CD8, TCRVa7.2, TCRVd2, CD56, CD123, CD1c, CD71.
   - RNA: CD34 (panel ADT không có CD34), MPO, HBB, LYZ, CD14, FCGR3A, MS4A1, CD79A, IGKC, CD3E, CD8A, NKG7.
   - Không dùng ADT CD141: lớp kỳ vọng duy nhất (cDC1) có < 20 tế bào train ⇒ không bao giờ kiểm được.
4. **Embedding nhà cung cấp** (tính trên mọi tế bào kể cả validation/test ⇒ chỉ trực quan hóa, không bao giờ làm feature):
   - $R^2$ trong từng batch và gộp (bảng `embedding_batch_structure`).
   - UMAP theo `cell_type` trong batch nhiều tế bào nhất, UMAP RNA từng batch, UMAP gộp theo `DonorID`/`Site`; mọi hình dùng
     cùng `n_plot` tế bào lấy mẫu (seed cố định).
   - Silhouette gộp trên `n_silhouette` tế bào ngẫu nhiên (cell_type, DonorID, Site); trong batch theo cell_type với
     ≤ `n_silhouette_batch` tế bào/batch (trong batch donor/site là hằng).

### Cách kiểm chứng

- ADT ít thưa hơn GEX.
- Trung vị $\rho_p>0$.
- Mỗi marker kiểm được: lớp trung bình cao nhất thuộc dòng kỳ vọng.
- Silhouette cell_type trong từng batch > 0 (GEX_X_pca, ADT_X_pca).

Cấu trúc `obsm` theo batch là **phát hiện** ($R^2$ trong batch so với gộp), không phải kiểm chứng. Số 0 tường minh trong
counts được kiểm ở `integrity`.

### Cách đọc hình

| Hình | Đọc |
|---|---|
| `modality_overview` | ADT ít số 0, mỗi tế bào phát hiện phần lớn panel; RNA chỉ một phần nhỏ gene |
| `matched_pairs_rho` | phần lớn thanh dương; nét đứt = trung vị |
| `matched_pairs_scatter` | trên: 3 cặp mạnh nhất, dưới: 3 yếu nhất; dải dọc tại RNA = 0 là dropout |
| `marker_heatmap` | khung = lớp kỳ vọng; ● đúng / ✕ sai tại lớp cao nhất; ô đỏ đậm nhất nên nằm trong khung |
| `umap_cell_type` | số = lớp (tại trung vị cụm); lớp chiếm vùng riêng, cùng dòng nằm cạnh nhau |
| `umap_by_batch` | mỗi ô một hệ tọa độ riêng; trong ô các dòng tách cụm |
| `umap_donor_site` | gộp batch không chung tọa độ ⇒ màu trộn đều **không** chứng minh hiệu ứng lô yếu |
| `silhouette` | cột "trong batch" nên dương; cột "gộp" không diễn giải được |

### Hạn chế

- Embedding `obsm` tính riêng từng batch, trên mọi tế bào ⇒ câu hỏi "nhãn mạnh hơn donor/site" phải làm trên biểu diễn nhóm tự
  fit trên train (PCA-90, totalVI).
- Silhouette Euclid ưu tiên cụm lồi; 45 lớp gồm nhiều lớp con rất giống nhau ⇒ $S$ tuyệt đối thấp.
- Tên trùng GEX/ADT không bảo đảm cùng phân tử; $\rho_p$ chịu ảnh hưởng nền kháng thể và độ sâu.
- Kiểm tra marker là điều kiện cần: nhãn có thể đã suy ra một phần từ chính các marker; tập lớp kỳ vọng có thể bỏ sót biểu
  hiện ngoài dòng (CD56 ở γδT, CD4 ở monocyte); lớp nhỏ cho trung bình nhiễu. `Transitional B` được thêm vào lớp kỳ vọng của
  ADT CD38 **sau khi xem dữ liệu**.
