# totalVI: train trên train donor split, embedding bằng encoder cố định

Bước `totalvi` · 90,261 tế bào × 14,087 đặc trưng · seed 30
· tham số: `{'n_latent': [30, 50, 100], 'max_train_cells': None, 'n_jobs': 3, 'train': {'seed': 30, 'accelerator': 'cpu', 'batch_key': None, 'max_epochs': 400, 'early_stopping_patience': 45, 'checkpoint_dir': 'checkpoints/totalvi'}}`

## Lý thuyết và phương pháp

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

## Kiểm chứng tự động (16/16 đạt)

| Kiểm tra | Kết quả | Chi tiết |
|---|---|---|
| Đầu vào là counts nguyên ≥ 0, chưa log/CLR/z-score (§5.1) | ĐẠT | RNA 2000 HVG, ADT 134 protein |
| Đúng 2.000 HVG chọn trên train + 134 ADT (§5.1) | ĐẠT | 2000 + 134 |
| Train chỉ gồm donor train, validation chỉ donor validation; không có donor test (§6) | ĐẠT | train ['10886', '11466', '12710', '15078', '16710', '18303', '19593']; val ['13272'] |
| Không đưa cell_type vào totalVI (§5.1) | ĐẠT | obs: [] |
| d=30: loss hữu hạn | ĐẠT | 247 epoch |
| d=30: validation loss không tăng lại (cuối ≤ 1.01 × min) | ĐẠT | cuối 922.3, min 921.8 (epoch 391) |
| d=30: encoder cố định (mã hóa lại validation cho cùng z) | ĐẠT | give_mean=True |
| d=30: embedding hữu hạn, đúng kích thước | ĐẠT | train (68539, 30), val (6767, 30) |
| d=50: loss hữu hạn | ĐẠT | 283 epoch |
| d=50: validation loss không tăng lại (cuối ≤ 1.01 × min) | ĐẠT | cuối 924.2, min 923.7 (epoch 373) |
| d=50: encoder cố định (mã hóa lại validation cho cùng z) | ĐẠT | give_mean=True |
| d=50: embedding hữu hạn, đúng kích thước | ĐẠT | train (68539, 50), val (6767, 50) |
| d=100: loss hữu hạn | ĐẠT | 283 epoch |
| d=100: validation loss không tăng lại (cuối ≤ 1.01 × min) | ĐẠT | cuối 925.2, min 924.9 (epoch 378) |
| d=100: encoder cố định (mã hóa lại validation cho cùng z) | ĐẠT | give_mean=True |
| d=100: embedding hữu hạn, đúng kích thước | ĐẠT | train (68539, 100), val (6767, 100) |

## Phát hiện

- d=30: 400 epoch (chạy hết 400 epoch, dùng trọng số epoch tốt nhất 391, train tiếp từ epoch 153), 129.6 phút (19.44 s/epoch); ELBO train 922.1, validation nội bộ 922.3.
- d=50: 400 epoch (chạy hết 400 epoch, dùng trọng số epoch tốt nhất 373, train tiếp từ epoch 117), 127.9 phút (19.18 s/epoch); ELBO train 923.8, validation nội bộ 924.2.
- d=100: 400 epoch (chạy hết 400 epoch, dùng trọng số epoch tốt nhất 378, train tiếp từ epoch 117), 127.8 phút (19.17 s/epoch); ELBO train 925.7, validation nội bộ 925.2.

## Diễn giải kết quả

- d=30: validation nội bộ lệch train +0.0%; chạy hết max_epochs, early stopping chưa kích hoạt: validation loss có thể còn giảm, chưa xác nhận hội tụ.
- d=50: validation nội bộ lệch train +0.1%; chạy hết max_epochs, early stopping chưa kích hoạt: validation loss có thể còn giảm, chưa xác nhận hội tụ.
- d=100: validation nội bộ lệch train -0.0%; chạy hết max_epochs, early stopping chưa kích hoạt: validation loss có thể còn giảm, chưa xác nhận hội tụ.
- Thời gian train 2.16 giờ cho 3 cấu hình trên 68,539 tế bào (3 tiến trình song song; tính cả lần train trước khi train tiếp, gồm cả lúc máy ngủ nếu có): dùng để ước lượng chi phí train lại trong từng fold/split và pilot 711 chiều (§6, giai đoạn 6).

## Hình

### loss_curves

![loss_curves](figures/loss_curves.png)

ELBO âm theo epoch, train và 10% validation nội bộ, n = 68,539.

## Bảng

- [`training.csv`](tables/training.csv)
- [`loss_history.csv`](tables/loss_history.csv)
