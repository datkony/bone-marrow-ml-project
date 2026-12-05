# bone-marrow-ml-project
Comparative Classical Machine Learning Methods for Bone Marrow Cell-Type Classification Using Single-Cell RNA and Protein Data.

Phương pháp và phạm vi theo **`Proposal_hoan_thien_ke_hoach_va_phan_cong3.md`** (tài liệu gốc duy nhất).

## Bài toán

Đầu vào là các phép đo RNA và protein của một tế bào; đầu ra là **một nhãn `cell_type`**, chẳng hạn `CD14+ Mono`, `HSC` hoặc `Reticulocyte`. Mục tiêu là so sánh các bộ phân loại thuộc ba nhóm (phương án cơ sở: Gaussian Naïve Bayes, Logistic Regression đa lớp, RBF SVM; chọn lại được từ danh sách §5.3) trên ba biểu diễn: 2.134 đặc trưng đã tiền xử lý (2.000 HVG + 134 ADT), PCA và totalVI; đánh giá bằng Macro-F1 trên chia ngẫu nhiên và chia theo người hiến. K-Means và hồi quy từ score của bộ phân loại là các thí nghiệm bắt buộc của môn học.

```mermaid
flowchart TD
    A["RNA + protein và metadata"] --> B["EDA / audit"]
    B --> C["Chia train / validation / test<br/>33 lớp; donor 7/1/1; random 4:1, 7:3, 6:4"]
    C --> D["Chọn 2.000 HVG trên train; giữ 134 ADT"]
    D --> E["RNA: normalize + log1p<br/>ADT: CLR<br/>Z-score bằng thống kê train"]
    D --> F["Counts RNA / ADT<br/>Không log1p, CLR, z-score"]

    subgraph R["Ba biểu diễn"]
        R1["2.134 đặc trưng"]
        R2["PCA d ∈ {30, 50, 100}"]
        R3["totalVI n_latent ∈ {30, 50, 100}"]
    end
    E --> R1
    E --> R2
    F --> R3

    subgraph M["Bộ phân loại (mỗi nhóm ≥ 1)"]
        M1["Nhóm 1: Gaussian Naïve Bayes"]
        M2["Nhóm 2: Logistic Regression"]
        M3["Nhóm 3: RBF SVM"]
    end
    R1 --> M1 & M2 & M3
    R2 --> M1 & M2 & M3
    R3 --> M1 & M2 & M3
    M1 --> Q["Macro-F1 trên validation / test<br/>So sánh mô hình, biểu diễn, chiến lược chia"]
    M2 --> Q
    M3 --> Q
```

Mọi bước chọn gene, chuẩn hóa, PCA và totalVI chỉ fit trên train/fold-train rồi áp dụng cho validation/test. Donor test `28045` chỉ được đánh giá sau khi khóa cấu hình. `DonorID`/`Site` không dùng làm đặc trưng.

## Dữ liệu

Bộ **Bone Marrow CITE-seq** từ [NCBI GEO — GSE194122](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE194122): **90.261 tế bào**, **13.953 gene RNA**, **134 protein**, 45 loại tế bào, 9 người hiến, 4 địa điểm. Dữ liệu và embedding **không đưa lên Git**; tải từ thư mục Drive của nhóm:

**[Google Drive — data](https://drive.google.com/drive/folders/1VmWJDDnl1IYjimjw1-NyPYNggig0olac?usp=sharing)**

| File trên Drive | Kích thước | Đặt vào (tính từ gốc repo) | Bắt buộc? |
|---|---|---|---|
| [`GSE194122_openproblems_neurips2021_cite_BMMC_processed.h5ad`](https://drive.google.com/file/d/1nxVIIj7nBDX2US6sYkscOLHIqc2BDOwZ/view) | 596 MB | `data/raw/` | Có |
| [`TotalVI Embedding/d30.npz`](https://drive.google.com/file/d/1tqbszbilJuAiJbHeRRYg809qAz4dTvGk/view) | 15 MB | `results/reduction/totalvi/embeddings/` | Có, để phân loại trên totalVI mà không train lại (~2 giờ CPU) |
| [`TotalVI Embedding/d50.npz`](https://drive.google.com/file/d/1YkDwLBqHk2xWk2b4GLg36kVnvKk8J5rJ/view) | 21 MB | `results/reduction/totalvi/embeddings/` | như trên |
| [`TotalVI Embedding/d100.npz`](https://drive.google.com/file/d/137i0AbjaccSMFKXZ_hHllLpJCNghoWCF/view) | 35 MB | `results/reduction/totalvi/embeddings/` | như trên |
| [`TotalVI Models/totalvi_model_d30.pt`](https://drive.google.com/file/d/16iKREvMofkaIkKrnlI_-BYlPvcuXAp7l/view) | 10 MB | `results/reduction/totalvi/models/d30/model.pt` (đổi tên) | Khi cần mã hóa tế bào mới (donor test, random split) |
| [`TotalVI Models/totalvi_model_d50.pt`](https://drive.google.com/file/d/1b43ntBdvEcsnSrxpV8jxEQQgdBl7UuJ7/view) | 11 MB | `results/reduction/totalvi/models/d50/model.pt` (đổi tên) | như trên |
| [`TotalVI Models/totalvi_model_d100.pt`](https://drive.google.com/file/d/1rySxRLlVYy3fSxsnaHgVEL6zUCBeuW3Y/view) | 12 MB | `results/reduction/totalvi/models/d100/model.pt` (đổi tên) | như trên |

- Đường dẫn file dữ liệu khai báo trong `configs/data.yml`.
- Mỗi file embedding chứa `z_train`, `z_val` (trung bình hậu nghiệm của z) và `cell_id_train`, `cell_id_val` của donor split; đọc bằng `src.totalvi.encoder.load_embedding(d)`.
- Embedding chỉ phủ donor train + validation; random split và donor test cần encode thêm bằng mô hình đã train.
- Mô hình totalVI (scvi-tools 1.3.3) phải đặt đúng `models/d<n>/model.pt` mới nạp được: `src.totalvi.encoder.load_model(d, adata)` rồi `encode(model, adata)`; `adata` tạo bằng `src.totalvi.train.to_anndata` với cùng 2.000 HVG + 134 ADT.

## Cài đặt và chạy

```bash
# môi trường (uv); requirements.txt đồng bộ với environment.yml
uv venv --python 3.10 .venv && uv pip install -r requirements.txt
# hoặc conda: conda env create -f environment.yml && conda activate bone-marrow-ml

python -m src.main        # toàn bộ luồng: eda → splits → reduction (tiền xử lý, PCA, totalVI) → classification
python -m src.main -v     # như trên, in thêm đường dẫn các hình .png
```

- `python` là `.venv\Scripts\python` trên Windows (môi trường mặc định) hoặc `.venv/bin/python` trên macOS/Linux.
- Mọi thiết lập nằm trong `configs/`; không có tham số dòng lệnh nào khác `-v`.
- Mỗi bước có checkpoint: dữ liệu, tham số, mã nguồn và docs không đổi thì bỏ qua. totalVI train trên CPU, mô hình cuối giữ ở `checkpoints/totalvi/` (không commit).
- Notebook `notebooks/03_pca`, `04_decisiontree`, `05_naivebayes` chạy riêng, đọc khối `pca` trong `configs/pca.yaml`.

## Kết quả và tài liệu

- `results/<giai đoạn>/<bước>/`: `report.md` (lý thuyết, kiểm chứng, phát hiện, diễn giải), `tables/`, `figures/`; `results/runs/<thời điểm>/run.yaml` ghi cấu hình, phương pháp, phiên bản thư viện và git commit của mỗi lần chạy.
- `docs/`: lý thuyết và cách thực hiện từng bước, có trích mục đề cương.
- `docs/verify_checklist.md`: các phần còn thiếu hoặc cần kiểm tra lại so với đề cương.
