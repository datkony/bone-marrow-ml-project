# bone-marrow-ml-project
Comparative Classical Machine Learning Methods for Bone Marrow Cell-Type Classification Using Single-Cell RNA and Protein Data.

## Bài toán

Đầu vào là các phép đo RNA và protein của một tế bào; đầu ra là **một nhãn `cell_type`**, chẳng hạn `CD14+ Mono`, `HSC` hoặc `Reticulocyte`. Mục tiêu là so sánh Decision Tree, Gaussian Naïve Bayes, Logistic Regression và Linear SVM trên ba biểu diễn: dữ liệu đã tiền xử lý chưa giảm chiều, PCA và totalVI; đồng thời đánh giá khả năng dự đoán trên người hiến mới bằng Macro-F1.

```mermaid
flowchart TD
    A["RNA + protein và metadata"] --> B["EDA / audit: mô tả và kiểm tra dữ liệu"]
    B --> C["Chia train / validation / test"]
    C --> D["Chọn gene HVG trên train; giữ protein sau audit"]
    D --> E["RNA: normalize + log1p<br/>Protein: CLR<br/>Z-score bằng thống kê train"]
    D --> F["Counts RNA / protein<br/>Không log1p, CLR, z-score"]

    subgraph R["Ba biểu diễn đầu vào để so sánh"]
        R1["Chưa giảm chiều: feature đã chuẩn hóa"]
        R2["PCA-90: tọa độ thành phần chính"]
        R3["totalVI: vector latent"]
    end
    E --> R1
    E --> R2
    F --> R3

    subgraph M["Bốn bộ phân loại — huấn luyện riêng bằng nhãn train"]
        M1["Decision Tree"]
        M2["Gaussian Naïve Bayes"]
        M3["Softmax–Logistic Regression"]
        M4["Linear SVM (LinearSVC)"]
    end
    R1 --> M1 & M2 & M3 & M4
    R2 --> M1 & M2 & M3 & M4
    R3 --> M1 & M2 & M3 & M4
    M1 --> P["Áp dụng từng mô hình lên validation / test<br/>Dự đoán một nhãn cell_type cho mỗi tế bào"]
    M2 --> P
    M3 --> P
    M4 --> P
    P --> Q["Đối chiếu nhãn thật: Macro-F1<br/>So sánh mô hình và biểu diễn"]
```

EDA là bước khám phá dữ liệu; PCA và totalVI là bước học biểu diễn cho bộ phân loại. Mỗi trong bốn classifier được chạy riêng trên cả ba biểu diễn, không ghép chúng thành một mô hình. `DummyClassifier` dự đoán lớp phổ biến nhất là baseline đối chứng bổ sung.

Các bước chọn gene, chuẩn hóa và học biểu diễn chỉ được fit trên train/fold-train rồi áp dụng cho validation/test; siêu tham số được chọn bằng CV trong train và quy trình validation đã khóa trước khi đánh giá test. totalVI nhận counts, không dùng đầu vào đã chuẩn hóa của nhánh PCA. Đánh giá gồm chia ngẫu nhiên tế bào và chia riêng theo người hiến. Hồi quy là thí nghiệm bổ trợ theo yêu cầu môn học, dùng score của bộ phân loại làm target liên tục.

## Dữ liệu

Dự án sử dụng bộ **Bone Marrow CITE-seq** từ [NCBI GEO — GSE194122](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE194122), gồm **90.261 tế bào**, **13.953 gene RNA** và **134 protein**, với 45 loại tế bào từ 9 người hiến tại 4 địa điểm. Dữ liệu lưu dưới dạng `.h5ad` (AnnData): mỗi hàng là một tế bào, các đặc trưng RNA/protein là đầu vào và `cell_type` là nhãn cần dự đoán. File dữ liệu được đặt trong `data/raw/` và không đưa lên Git.
