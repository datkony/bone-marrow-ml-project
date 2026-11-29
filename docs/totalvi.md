### Mục đích

Học biểu diễn tiềm ẩn chung RNA–protein bằng totalVI trên train donor split, lấy embedding cho train và validation để đưa vào bước phân loại (§5, §5.2). Mỗi `n_latent` ∈ {30, 50, 100} là một mô hình riêng (§5.2).

### Lý thuyết

- totalVI là mô hình sinh xác suất (VAE) cho số đếm RNA và protein của cùng tế bào [9, 10]. Mỗi tế bào có biến tiềm ẩn chung $z \in \mathbb{R}^{d}$, prior $z \sim \mathcal{N}(0, I)$.
- Decoder: RNA theo phân phối nhị thức âm; protein theo hỗn hợp nhị thức âm nền + tín hiệu (mô hình hóa nền protein).
- Encoder $q_\phi(z \mid x)$ xấp xỉ hậu nghiệm. Train bằng cách cực đại ELBO:
  $\mathrm{ELBO} = \mathbb{E}_{q_\phi(z|x)}[\log p_\theta(x \mid z)] - \mathrm{KL}(q_\phi(z \mid x)\,\|\,p(z))$.
  Loss trên hình là ELBO âm (càng thấp càng tốt).
- Train không giám sát: không dùng `cell_type` (§5.1).
- Tọa độ latent của một tế bào = trung bình hậu nghiệm $\mathbb{E}_{q_\phi}[z]$ (§5.2). Sau khi train, encoder cố định; validation/test chỉ đi qua encoder.

### Cách thực hiện

| Nội dung (mục) | Thiết lập | Hàm |
|---|---|---|
| Đầu vào (§5.1) | Counts của đúng 2.000 HVG chọn trên train (dùng lại danh sách của bước `preprocessing`) + counts 134 ADT; không log1p/CLR/z-score | `anndata.AnnData`, `obsm["protein_expression"]` |
| Biến batch (§5.1) | Không dùng (`batch_key: null`), lựa chọn của nhóm; §5.1 chỉ cho phép Site | `TOTALVI.setup_anndata` |
| Train (§5.2) | Tế bào train donor split; mặc định scvi-tools: 90% train / 10% validation nội bộ, early stopping theo validation loss | `scvi.model.TOTALVI.train` |
| Embedding (§5.2) | Trung bình hậu nghiệm z cho train và validation | `get_latent_representation(give_mean=True)` |
| Thiết bị | CPU trên mọi hệ điều hành (`configs/totalvi.yaml`) | PyTorch Lightning `accelerator` |

- Seed 30. Donor test 28045 không được dùng.
- Mô hình lưu ở `models/d<n>/`, embedding ở `embeddings/d<n>.npz` (không commit; thiếu thì checkpoint chạy lại bước).
- Bước phân loại đọc embedding bằng `src.totalvi.encoder.load_embedding(d)`.

### Cách kiểm chứng

- Đầu vào: counts nguyên ≥ 0; 2.000 + 134 đặc trưng; train chỉ donor train, validation chỉ donor validation; không có `cell_type`.
- Hội tụ: loss hữu hạn; validation loss cuối ≤ 1,01 × giá trị nhỏ nhất (không tăng lại; ngưỡng 1% là lựa chọn của nhóm).
- Encoder cố định: mã hóa lại validation cho cùng z.
- Embedding hữu hạn, đúng kích thước (số tế bào × d).

### Đầu ra

`tables/training.csv` (số epoch, thời gian, thiết bị, ELBO cuối, RAM đỉnh), `tables/loss_history.csv`; hình đường loss train/validation theo epoch.

### Cách đọc kết quả

- Hai đường loss giảm rồi đi ngang: đã hội tụ.
- Đường validation tăng lại trong khi train vẫn giảm: quá khớp.

### Hạn chế

- Validation nội bộ là 10% tế bào của 7 donor train, không phải donor validation; đánh giá tái tạo trên donor validation (NLL, mô hình mốc, ΔNLL hoán vị) là bước tiếp theo (§5.2).
- Kết quả phụ thuộc seed khởi tạo.
- Theo §5/§6, khi chạy mô hình trên từng fold/random split, totalVI phải train lại trên fold-train; bảng ở đây chỉ cho donor split.
