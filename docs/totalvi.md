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
| Train (§5.2) | Tế bào train donor split; 90% train / 10% validation nội bộ (mặc định scvi-tools) | `scvi.model.TOTALVI.train` |
| Điều kiện dừng | `max_epochs = 400`; early stopping: dừng khi `elbo_validation` 45 epoch liền không giảm; kết thúc nạp trọng số epoch có `elbo_validation` thấp nhất | `TOTALVI.train(early_stopping_patience=45)`, `scvi.train.SaveCheckpoint(load_best_on_end=True)` |
| Checkpoint | Lưu mô hình tốt nhất trong `checkpoints/totalvi/<bước>_d<n>_<khóa>/`; bị ngắt thì lần chạy sau train tiếp từ checkpoint mới nhất; xong thì giữ mô hình cuối ở `final/` + `train_info.json` (số epoch, thời gian, có dừng sớm không), chạy lại bước chỉ nạp nếu đã dừng sớm hoặc đủ `max_epochs` | `SaveCheckpoint`, `TOTALVI.load` |
| Embedding (§5.2) | Trung bình hậu nghiệm z cho train và validation | `get_latent_representation(give_mean=True)` |
| Thiết bị | CPU trên mọi hệ điều hành; 3 cấu hình `n_latent` train song song, mỗi tiến trình `cpu_count // 3` luồng torch | PyTorch Lightning `accelerator`, `joblib.Parallel`, `torch.set_num_threads` |

- Vì sao `max_epochs = 400`: mặc định scvi là $\min(20000/n \times 400, 400)$, chỉ 117 epoch với 68.539 tế bào. KL warmup mặc định tăng trọng số KL từ 0 lên 1 trong $0{,}75\,n$ bước (≈ 213 epoch), nên ở epoch 117 trọng số KL mới 0,55 và validation loss vẫn giảm.
- Train tiếp: nạp trọng số từ checkpoint, tiếp tục đoạn còn lại của lịch KL warmup (`min_kl_weight` = trọng số đã đạt, số bước warmup còn lại); optimizer Adam và bộ đếm early stopping khởi tạo lại. Cùng seed nên cách chia train/validation nội bộ giữ nguyên. Lần chạy này train tiếp từ mô hình 117 epoch trước đó.
- Khóa checkpoint gồm bước, `n_latent`, seed, `batch_key` và danh sách tế bào train, để không train tiếp nhầm cấu hình khác.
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

- Hai đường loss giảm rồi đi ngang, early stopping dừng trước `max_epochs`: đã hội tụ.
- Đường validation tăng lại trong khi train vẫn giảm: quá khớp.

### Hạn chế

- Validation nội bộ là 10% tế bào của 7 donor train, không phải donor validation; đánh giá tái tạo trên donor validation (NLL, mô hình mốc, ΔNLL hoán vị) là bước tiếp theo (§5.2).
- Kết quả phụ thuộc seed khởi tạo.
- Theo §5/§6, khi chạy mô hình trên từng fold/random split, totalVI phải train lại trên fold-train; bảng ở đây chỉ cho donor split.
