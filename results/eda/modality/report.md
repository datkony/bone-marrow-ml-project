# So sánh RNA–protein và kiểm chứng ý nghĩa sinh học của nhãn

Bước `modality` · 90,261 tế bào × 14,087 đặc trưng · seed 30
· tham số: `{'scope': 'train', 'n_plot': 20000, 'n_silhouette': 3000, 'min_class_cells': 20, 'n_silhouette_batch': 1000}`

## Lý thuyết và phương pháp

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

## Kiểm chứng tự động (31/31 đạt)

| Kiểm tra | Kết quả | Chi tiết |
|---|---|---|
| ADT ít thưa hơn GEX | ĐẠT | sparsity GEX=0.898, ADT=0.162 |
| Trung vị ρ RNA–protein > 0 | ĐẠT | trung vị ρ=0.302 trên 36 cặp |
| Marker ADT CD14 cao nhất ở Mono CD14+ | ĐẠT | lớp cao nhất: CD14+ Mono (z=4.46); tiếp theo: CD16+ Mono, T prog cycling |
| Marker ADT CD16 cao nhất ở Mono CD16+ / NK | ĐẠT | lớp cao nhất: NK CD158e1+ (z=3.88); tiếp theo: NK, ILC |
| Marker ADT CD19 cao nhất ở B | ĐẠT | lớp cao nhất: Transitional B (z=2.52); tiếp theo: B1 B IGKC-, Naive CD20+ B IGKC- |
| Marker ADT CD20 cao nhất ở B | ĐẠT | lớp cao nhất: B1 B IGKC- (z=2.92); tiếp theo: Naive CD20+ B IGKC-, B1 B IGKC+ |
| Marker ADT IgD cao nhất ở B naive/B1 | ĐẠT | lớp cao nhất: Naive CD20+ B IGKC- (z=4.45); tiếp theo: Naive CD20+ B IGKC+, B1 B IGKC- |
| Marker ADT CD38 cao nhất ở Plasma / B chuyển tiếp | ĐẠT | lớp cao nhất: Transitional B (z=2.44); tiếp theo: Plasma cell IGKC+, Plasma cell IGKC- |
| Marker ADT CD3 cao nhất ở T | ĐẠT | lớp cao nhất: CD4+ T CD314+ CD45RA+ (z=1.78); tiếp theo: gdT TCRVD2+, CD8+ T CD57+ CD45RA+ |
| Marker ADT CD4 cao nhất ở T CD4 | ĐẠT | lớp cao nhất: CD4+ T CD314+ CD45RA+ (z=3.02); tiếp theo: CD4+ T activated integrinB7+, CD4+ T naive |
| Marker ADT CD8 cao nhất ở T CD8 | ĐẠT | lớp cao nhất: CD8+ T CD57+ CD45RA+ (z=2.28); tiếp theo: CD8+ T CD57+ CD45RO+, CD8+ T naive |
| Marker ADT TCRVa7.2 cao nhất ở MAIT | ĐẠT | lớp cao nhất: MAIT (z=4.31); tiếp theo: CD8+ T CD57+ CD45RO+, T prog cycling |
| Marker ADT TCRVd2 cao nhất ở gdT | ĐẠT | lớp cao nhất: gdT TCRVD2+ (z=5.87); tiếp theo: T prog cycling, MK/E prog |
| Marker ADT CD56 cao nhất ở NK/ILC | ĐẠT | lớp cao nhất: NK CD158e1+ (z=2.75); tiếp theo: NK, gdT CD158b+ |
| Marker ADT CD123 cao nhất ở pDC | ĐẠT | lớp cao nhất: pDC (z=5.06); tiếp theo: G/M prog, HSC |
| Marker ADT CD1c cao nhất ở cDC2 | ĐẠT | lớp cao nhất: cDC2 (z=3.00); tiếp theo: Naive CD20+ B IGKC-, Naive CD20+ B IGKC+ |
| Marker ADT CD71 cao nhất ở Hồng cầu sớm | ĐẠT | lớp cao nhất: Erythroblast (z=2.77); tiếp theo: Normoblast, Reticulocyte |
| Marker GEX CD34 cao nhất ở Tiền thân | ĐẠT | lớp cao nhất: HSC (z=5.31); tiếp theo: MK/E prog, Lymph prog |
| Marker GEX MPO cao nhất ở G/M prog | ĐẠT | lớp cao nhất: G/M prog (z=6.50); tiếp theo: HSC, MK/E prog |
| Marker GEX HBB cao nhất ở Hồng cầu | ĐẠT | lớp cao nhất: Reticulocyte (z=3.53); tiếp theo: Normoblast, Erythroblast |
| Marker GEX LYZ cao nhất ở Mono/cDC2/G-M | ĐẠT | lớp cao nhất: CD14+ Mono (z=3.90); tiếp theo: cDC2, G/M prog |
| Marker GEX CD14 cao nhất ở Mono CD14+ | ĐẠT | lớp cao nhất: CD14+ Mono (z=6.36); tiếp theo: cDC2, CD16+ Mono |
| Marker GEX FCGR3A cao nhất ở Mono CD16+ / NK | ĐẠT | lớp cao nhất: CD16+ Mono (z=4.75); tiếp theo: NK CD158e1+, NK |
| Marker GEX MS4A1 cao nhất ở B | ĐẠT | lớp cao nhất: B1 B IGKC- (z=3.30); tiếp theo: Naive CD20+ B IGKC+, B1 B IGKC+ |
| Marker GEX CD79A cao nhất ở B/Plasma | ĐẠT | lớp cao nhất: Naive CD20+ B IGKC- (z=2.60); tiếp theo: Naive CD20+ B IGKC+, B1 B IGKC+ |
| Marker GEX IGKC cao nhất ở B/Plasma IGKC+ | ĐẠT | lớp cao nhất: Plasmablast IGKC+ (z=3.67); tiếp theo: Plasma cell IGKC+, B1 B IGKC+ |
| Marker GEX CD3E cao nhất ở T | ĐẠT | lớp cao nhất: CD4+ T CD314+ CD45RA+ (z=1.55); tiếp theo: CD8+ T naive CD127+ CD26- CD101-, CD8+ T CD69+ CD45RA+ |
| Marker GEX CD8A cao nhất ở T CD8 | ĐẠT | lớp cao nhất: CD8+ T CD57+ CD45RA+ (z=2.83); tiếp theo: CD8+ T CD57+ CD45RO+, CD8+ T CD69+ CD45RO+ |
| Marker GEX NKG7 cao nhất ở NK/T độc tế bào | ĐẠT | lớp cao nhất: NK CD158e1+ (z=2.05); tiếp theo: NK, gdT CD158b+ |
| GEX_X_pca: silhouette cell_type trong từng batch > 0 | ĐẠT | min=0.106, trung bình=0.148, max=0.236 trên 10 batch |
| ADT_X_pca: silhouette cell_type trong từng batch > 0 | ĐẠT | min=0.110, trung bình=0.151, max=0.192 trên 10 batch |

## Phát hiện

- Độ thưa RNA 89.8% vs ADT 16.2%; trung vị mỗi tế bào phát hiện 9.4% gene và 85.8% protein (n = 71,861 tế bào · scope = train).
- Spearman tổng counts RNA – ADT theo tế bào ρ = 0.48 (n = 71,861 tế bào · scope = train).
- 36 cặp gene–protein trùng tên: trung vị ρ = 0.30, 18 cặp ρ > 0,3, 3 cặp ρ < 0.
- Spearman giữa tỷ lệ 0 của RNA và ρ theo cặp = -0.30.
- Marker: 27/27 có lớp trung bình cao nhất thuộc dòng kỳ vọng (44 lớp có ≥ 20 tế bào, n = 71,861 tế bào · scope = train).
- R² CLR → ADT_X_pca[:,0]: trong batch 0.9969–0.9990, gộp 0.38 ⇒ embedding obsm tính riêng từng batch, chỉ đọc trong batch.
- Silhouette GEX_X_pca theo cell_type: trong batch trung bình 0.148; gộp -0.066 (gộp không diễn giải được vì tọa độ khác nhau giữa batch).
- Silhouette ADT_X_pca theo cell_type: trong batch trung bình 0.151; gộp -0.100 (gộp không diễn giải được vì tọa độ khác nhau giữa batch).

## Hình

### modality_overview

![modality_overview](figures/modality_overview.png)

Độ thưa, tổng counts và tỷ lệ feature phát hiện theo modality, n = 71,861 tế bào · scope = train.

### matched_pairs_rho

![matched_pairs_rho](figures/matched_pairs_rho.png)

Spearman ρ của 36 cặp gene–protein trùng tên, n = 71,861 tế bào · scope = train.

### matched_pairs_scatter

![matched_pairs_scatter](figures/matched_pairs_scatter.png)

RNA vs protein cho 6 cặp ρ cao/thấp nhất, 20,000 tế bào lấy mẫu, scope = train.

### marker_heatmap

![marker_heatmap](figures/marker_heatmap.png)

z-score trung bình 27 marker theo 44 lớp, n = 71,861 tế bào · scope = train.

### umap_cell_type

![umap_cell_type](figures/umap_cell_type.png)

UMAP RNA và protein của batch s3d7 (3,135 tế bào), màu theo dòng tế bào.

### umap_by_batch

![umap_by_batch](figures/umap_by_batch.png)

GEX_X_umap của 10 batch, màu theo dòng tế bào, 20,000 tế bào lấy mẫu, scope = train.

### umap_donor_site

![umap_donor_site](figures/umap_donor_site.png)

UMAP RNA/protein gộp mọi batch, màu theo DonorID và Site, 20,000 tế bào lấy mẫu, scope = train.

### silhouette

![silhouette](figures/silhouette.png)

Silhouette trong batch (TB 10 batch, min–max) và gộp (3,000 tế bào).

## Bảng

- [`modality_summary.csv`](tables/modality_summary.csv)
- [`matched_pairs.csv`](tables/matched_pairs.csv)
- [`marker_checks.csv`](tables/marker_checks.csv)
- [`marker_class_means.csv`](tables/marker_class_means.csv)
- [`embedding_batch_structure.csv`](tables/embedding_batch_structure.csv)
- [`silhouette.csv`](tables/silhouette.csv)
