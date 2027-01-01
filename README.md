# bone-marrow-ml-project
Comparative Classical Machine Learning Methods for Bone Marrow Cell-Type Classification Using Single-Cell RNA and Protein Data.

Phương pháp và phạm vi theo **`Proposal_do_an_hoc_may_ban_cuoi_cung.md`** (bản cuối cùng, tài liệu gốc duy nhất).

## Bài toán

Đầu vào là các phép đo RNA và protein của một tế bào; đầu ra là **một nhãn `cell_type`**, chẳng hạn `CD14+ Mono`, `HSC` hoặc `Reticulocyte`. So sánh baseline `DummyClassifier` và các bộ phân loại Gaussian Naïve Bayes, Softmax–Logistic (đợt giữa kỳ; Decision Tree đã cài đặt nhưng tắt, LinearSVC để cuối kỳ) trên ba biểu diễn: P = 2.134 đặc trưng đã tiền xử lý (2.000 HVG + 134 ADT), PCA-90 và totalVI; đánh giá bằng Macro-F1 trên benchmark lớp $C_{train}$ với chia theo người hiến và chia ngẫu nhiên (§5.3, §6). Hồi quy từ xác suất Softmax–Logistic làm ở cuối kỳ; K-Means bị bỏ (quyết định của nhóm).

```mermaid
flowchart TD
    A["RNA + protein và metadata"] --> B["EDA / audit"]
    B --> C["Chia dữ liệu: donor 7/1/1; donor CV 3 fold<br/>C_train: lớp ở ≥ m = q_max + 2 donor train<br/>random 4:1, 7:3, 6:4 trong 7 donor train (seed 30)"]
    C --> D["2.000 HVG seurat_v3 trên counts train; giữ 134 ADT"]
    D --> E["RNA: normalize_total 10.000 + log1p<br/>ADT: CLR<br/>Z-score bằng thống kê train"]
    D --> F["Counts RNA / ADT<br/>Không log1p, CLR, z-score"]

    subgraph R["Ba biểu diễn"]
        R1["P = 2.134 đặc trưng"]
        R2["PCA-90 (trọng số khối B; số PC đạt 90% EVR)"]
        R3["totalVI, n_latent ∈ {16, 32, 64} chọn bằng ELBO validation<br/>(chỉ giao thức donor)"]
    end
    E --> R1
    E --> R2
    F --> R3

    subgraph M["Bộ phân loại"]
        M0["Dummy (most_frequent)"]
        M1["Gaussian NB<br/>(Decision Tree: cài sẵn, tắt)"]
        M2["Softmax–Logistic"]
    end
    R1 & R2 & R3 --> M0 & M1 & M2
    M0 & M1 & M2 --> Q["Macro-F1 trên C_train + coverage<br/>CV trong train chọn siêu tham số; donor validation báo cáo<br/>cờ overfitting §6, calibration Softmax"]
```

Mọi bước chọn gene, chuẩn hóa, PCA và totalVI chỉ fit trên train/fold-train rồi áp dụng cho validation/test. Donor test `28045` chỉ được đánh giá sau khi khóa cấu hình. `DonorID`/`Site` không dùng làm đặc trưng.

## Phân công nhiệm vụ

Theo yêu cầu học phần, mỗi thành viên thực hiện và giải thích ít nhất một phương pháp.

| Thành viên | Phụ trách | Phương pháp thực hiện và giải thích |
|---|---|---|
| Nguyễn Hoàng Đạt (trưởng nhóm) | Thiết kế chia dữ liệu và kiểm định chéo, quy trình đánh giá chung, khoảng cách tổng quát hóa; Linear SVM và hồi quy (cuối kỳ) | Softmax–Logistic, mô hình đối chứng Dummy |
| Nguyễn Hải Yến | Kiểm tra dữ liệu, số đếm và siêu dữ liệu, quy tắc chọn lớp, totalVI theo giao thức suy luận cố định, phân tích người hiến/địa điểm | totalVI |
| Phan Thị Mai Trang | Khảo sát dữ liệu, tiền xử lý (HVG, chuẩn hóa, CLR, z-score), PCA và trực quan hóa; cây quyết định và Gaussian NB | PCA, Gaussian NB |

## Dữ liệu

Bộ **Bone Marrow CITE-seq** từ [NCBI GEO — GSE194122](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE194122): **90.261 tế bào**, **13.953 gene RNA**, **134 protein**, 45 loại tế bào, 9 người hiến, 4 địa điểm. Dữ liệu và embedding **không đưa lên Git**; tải từ thư mục Drive của nhóm:

**[Google Drive — data](https://drive.google.com/drive/folders/1VmWJDDnl1IYjimjw1-NyPYNggig0olac?usp=sharing)**

| File trên Drive | Kích thước | Đặt vào (tính từ gốc repo) | Bắt buộc? |
|---|---|---|---|
| [`GSE194122_openproblems_neurips2021_cite_BMMC_processed.h5ad`](https://drive.google.com/file/d/1nxVIIj7nBDX2US6sYkscOLHIqc2BDOwZ/view) | 596 MB | `data/raw/` | Có |
| [`TotalVI Embedding/d16.npz`](https://drive.google.com/file/d/17I2dkBriTJkuNTN-NTwpYrw3j65FPpjC/view) | 12 MB | `results/reduction/totalvi/embeddings/` | Có, để phân loại trên totalVI mà không train lại (~1,7 giờ CPU, 3 cấu hình song song) |
| [`TotalVI Embedding/d32.npz`](https://drive.google.com/file/d/1i96rtdH7mI0olwk2zEZVHkEz4d_82ZDh/view) | 17 MB | `results/reduction/totalvi/embeddings/` | như trên |
| [`TotalVI Embedding/d64.npz`](https://drive.google.com/file/d/1YCPo5S5kf0fouU6Mw1wSI4bMS3NTuSfp/view) | 28 MB | `results/reduction/totalvi/embeddings/` | như trên |
| [`TotalVI Models/totalvi_model_d16.pt`](https://drive.google.com/file/d/1TJL2AalhW6biUHDrCH0zCAm7NkUaKob7/view) | 11 MB | `results/reduction/totalvi/models/d16/model.pt` (đổi tên) | Khi cần mã hóa tế bào mới (donor test) |
| [`TotalVI Models/totalvi_model_d32.pt`](https://drive.google.com/file/d/1mVeOEcZuZm6n_XdElDkZ4D_VOdWRwwbV/view) | 11 MB | `results/reduction/totalvi/models/d32/model.pt` (đổi tên) | như trên |
| [`TotalVI Models/totalvi_model_d64.pt`](https://drive.google.com/file/d/1VrugsRKyEk5irZZwn1jSAOTc9Se3Q988/view) | 12 MB | `results/reduction/totalvi/models/d64/model.pt` (đổi tên) | như trên |
| `TotalVI Folds/fold_0.npz`, `fold_1.npz`, `fold_2.npz` (chưa tải lên — TODO) | 11 MB mỗi file | `results/reduction/totalvi_folds/embeddings/` | Có, để phân loại totalVI trong donor CV với encoder theo fold mà không train lại (`scripts/run_totalvi_folds.py`, ~1,5 giờ CPU) |
| `TotalVI Folds/totalvi_fold_<k>_model.pt` (chưa tải lên — TODO) | 10 MB mỗi file | `results/reduction/totalvi_folds/models/fold_<k>/model.pt` (đổi tên) | Khi cần mã hóa lại |

- Đường dẫn file dữ liệu khai báo trong `configs/data.yml`.
- `n_latent` được chọn theo ELBO trên donor validation (§5.1): **16** (ELBO/tế bào: d16 −1.379,7; d32 −1.388,8; d64 −1.383,5); đọc bằng `src.totalvi.encoder.selected_n_latent()`.
- Mỗi file embedding chứa `z_train`, `z_val` (trung bình hậu nghiệm của z) và `cell_id_train`, `cell_id_val`; đọc bằng `src.totalvi.encoder.load_embedding(d)`. Embedding phủ **toàn bộ** tế bào donor train (71.861) và donor validation (7.365), không lọc theo lớp; bước phân loại chỉ dùng embedding cho giao thức donor (random split lấy tế bào từ chính 7 donor train mà encoder đã thấy, §5.1); donor test cần mã hóa thêm bằng mô hình đã train.
- Mô hình mới train trên HVG `seurat_v3`; embedding/mô hình d30/d50/d100 cũ trên Drive (HVG `seurat` cũ) không dùng được với code hiện tại.
- Mô hình totalVI (scvi-tools 1.3.3) phải đặt đúng `models/d<n>/model.pt` mới nạp được: `src.totalvi.encoder.load_model(d, adata)` rồi `encode(model, adata)`; `adata` tạo bằng `src.totalvi.train.to_anndata` với cùng 2.000 HVG (`results/reduction/preprocessing/tables/hvg.csv`) + 134 ADT.

## Cài đặt và chạy

Hướng dẫn đầy đủ (tải dữ liệu, môi trường, tham số, lỗi thường gặp): **[`HUONG_DAN.txt`](HUONG_DAN.txt)**.

**Windows, trọn gói**: `run.bat` tự cài `uv` nếu thiếu, tạo `.venv` (Python 3.10 do uv tải, không cần Python hệ thống), cài thư viện, tải dữ liệu bằng `gdown`, rồi chạy:

```bat
run.bat                                   :: menu: chạy tất cả / từng giai đoạn / chỉ tải dữ liệu
run.bat download                          :: chỉ môi trường + tải dữ liệu
run.bat pipeline                          :: mọi giai đoạn
run.bat pipeline splits classification    :: chỉ các giai đoạn chọn
```

**Thủ công** (mọi hệ điều hành):

```bash
uv venv --python 3.10 .venv && uv pip install --python .venv/bin/python -r requirements.txt
# hoặc conda: conda env create -f environment.yml && conda activate bone-marrow-ml

python -m src.main                         # eda → splits → reduction (tiền xử lý, PCA, totalVI) → classification
python -m src.main -v                      # như trên, in thêm đường dẫn các hình .png
python -m src.main --stage classification  # chỉ chạy giai đoạn chọn (lặp --stage để chọn nhiều)
```

- Chạy xong: in thư mục kết quả `results/<giai đoạn>/` và mở `results/index.html` (mọi hình của lần chạy) trong trình duyệt.
- `python` là `.venv\Scripts\...` trên Windows (môi trường mặc định) hoặc `.venv/bin/...` trên macOS/Linux.
- Mọi thiết lập nằm trong `configs/`; tham số dòng lệnh chỉ có `-v` và `--stage`.
- Mỗi bước có checkpoint: dữ liệu, tham số, mã nguồn và docs không đổi thì bỏ qua. totalVI train trên CPU, checkpoint ở `checkpoints/totalvi/` (không commit).
- **Notebook duy nhất theo Proposal §8.3 / GĐ7:** `bone_narrow_ml_complete.nb` gộp toàn bộ mã thực nghiệm, gọi các giai đoạn `src.main` theo thứ tự và kiểm chứng mọi bảng/hình của báo cáo & slide, gồm cả 12 notebook Kaggle (22 set / 63 cấu hình trong `results/classification/`). Để chạy trong Jupyter/VS Code, copy/đổi tên sang `bone_narrow_ml_complete.ipynb` rồi **Run All** từ gốc repository.
- Notebook và script Colab của Trang (`notebooks/`, `src/reduction/03_pca.py`, `src/models/04_decisiontree.py`, `src/models/05_naivebayes.py`) giữ để tham khảo, không dùng.

## Kết quả và tài liệu

- `results/<giai đoạn>/<bước>/`: `report.md` (lý thuyết, kiểm chứng, phát hiện, diễn giải), `tables/`, `figures/`; `results/runs/<thời điểm>/run.yaml` ghi cấu hình, phương pháp, phiên bản thư viện và git commit của mỗi lần chạy.
- `docs/`: lý thuyết và cách thực hiện từng bước, có trích mục đề cương.
- `docs/verify_checklist.md`: các phần còn thiếu hoặc cần kiểm tra lại so với đề cương.
