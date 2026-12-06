# totalVI: train trên donor train, chọn n_latent theo ELBO donor validation

Bước `totalvi` · 90,261 tế bào × 14,087 đặc trưng · seed 30
· tham số: `{'n_latent': [16, 32, 64], 'train_fraction': None, 'n_jobs': 3, 'train': {'seed': 30, 'accelerator': 'cpu', 'batch_key': None, 'max_epochs': 400, 'lr': 0.004, 'batch_size': 256, 'train_size': 0.9, 'early_stopping': True, 'early_stopping_monitor': 'elbo_validation', 'early_stopping_mode': 'min', 'early_stopping_patience': 45, 'early_stopping_min_delta': 0.0, 'check_val_every_n_epoch': 1, 'reduce_lr_on_plateau': True, 'checkpoint_dir': 'checkpoints/totalvi'}}`

## Lý thuyết và phương pháp

### Mục đích

Học biểu diễn tiềm ẩn chung RNA–protein bằng totalVI trên donor train, lấy embedding cho donor train và donor validation để đưa vào bước phân loại, chọn `n_latent` ∈ {16, 32, 64} theo ELBO trên donor validation (§5.1 "Nhánh totalVI", §5.2). Mỗi `n_latent` là một mô hình riêng.

### Lý thuyết

- totalVI là mô hình sinh xác suất (VAE) cho số đếm RNA và protein của cùng tế bào [10]. Mỗi tế bào có biến tiềm ẩn chung $z \in \mathbb{R}^{d}$, prior $z \sim \mathcal{N}(0, I)$. Decoder: RNA theo nhị thức âm; protein theo hỗn hợp nhị thức âm nền + tín hiệu.
- Encoder $q_\phi(z \mid x)$ xấp xỉ hậu nghiệm; train bằng cách cực đại $\mathrm{ELBO} = \mathbb{E}_{q_\phi(z|x)}[\log p_\theta(x \mid z)] - \mathrm{KL}(q_\phi(z \mid x)\,\|\,p(z))$, cận dưới của log-likelihood biên (không phải log-likelihood biên).
- Train không giám sát: không dùng `cell_type` (§5.1). Tọa độ latent = trung bình hậu nghiệm $\mathbb{E}_{q_\phi}[z]$ (§5.2).

### Cách thực hiện

| Nội dung (mục) | Thiết lập | Hàm |
|---|---|---|
| Đầu vào (§5.1) | `layers["counts"]` = counts của đúng 2.000 HVG chọn trên train (danh sách của bước `preprocessing`); `obsm["protein_counts"]` = counts 134 ADT; không log1p/CLR/z-score | `anndata.AnnData`, `TOTALVI.setup_anndata(layer="counts", protein_expression_obsm_key="protein_counts", batch_key=None)` |
| Tế bào train (§5.1) | Toàn bộ 71.861 tế bào của 7 donor train, không lọc theo `cell_type`/$C_{train}$ | `pipeline.donor_rows` |
| Tham số train (§5.1) | seed 30, `max_epochs=400`, `lr=0.004`, `batch_size=256`, `train_size=0.9`, `early_stopping=True`, monitor `elbo_validation`, mode `min`, patience 45, `min_delta=0.0`, kiểm tra validation mỗi epoch, `reduce_lr_on_plateau=True` (đều trùng mặc định scvi-tools 1.3.3, vẫn ghi tường minh trong `configs/totalvi.yaml`) | `scvi.model.TOTALVI.train` |
| Chọn `n_latent` (§5.1) | ELBO trung bình/tế bào trên toàn bộ donor validation 13272 (7.365 tế bào), suy luận bằng mô hình cố định; chọn ELBO cao nhất → `selected.json` | `TOTALVI.get_elbo`, `src.totalvi.encoder.selected_n_latent()` |
| Chẩn đoán bổ sung (§5.1) | NLL tái tạo gene/protein trên donor validation, báo cáo riêng từng modality | `TOTALVI.get_reconstruction_error` |
| Embedding (§5.2) | Trung bình hậu nghiệm z cho donor train và donor validation | `get_latent_representation(give_mean=True)` |
| Checkpoint | Mô hình tốt nhất theo `elbo_validation` trong `checkpoints/totalvi/<bước>_d<n>_<khóa>/`; bị ngắt thì train tiếp; xong giữ `final/` + `train_info.json` | `scvi.train.SaveCheckpoint(load_best_on_end=True)`, `TOTALVI.load` |
| Thiết bị | CPU; 3 cấu hình train song song, mỗi tiến trình `cpu_count // 3` luồng torch (lựa chọn của nhóm) | `joblib.Parallel`, `torch.set_num_threads` |

- **Chiều của ELBO (scvi-tools 1.3.3, đã đọc mã nguồn):** `get_elbo()` trả `−(NLL tái tạo + KL)`, tức ELBO, giá trị âm, cao hơn tốt hơn (đúng §5.1). `get_reconstruction_error()` trả NLL dương (`reconst_loss_gene`, `reconst_loss_protein`), **thấp hơn tốt hơn**, dù docstring ghi "higher is better"; giữ nguyên giá trị API, không đảo dấu. History `elbo_validation` dùng cho early stopping là ELBO âm (loss) và giảm khi mô hình tốt lên, nên `early_stopping_mode="min"` đúng; bằng chứng là kiểm chứng "history elbo_validation giảm" và bảng `loss_history.csv`.
- Chưa có lần lặp để đo dao động ELBO, nên chọn ELBO cao nhất, báo cáo mọi giá trị và không tuyên bố các cấu hình tương đương (§5.1).
- `max_epochs = 400`: KL warmup mặc định tăng trọng số KL từ 0 lên 1 trong $0{,}75\,n$ bước (≈ 213 epoch với 71.861 tế bào), cần đủ epoch sau warmup để early stopping có ý nghĩa.
- Train tiếp: nạp trọng số từ checkpoint, tiếp tục đoạn còn lại của lịch KL warmup; optimizer Adam và bộ đếm early stopping khởi tạo lại; cùng seed nên chia train/validation nội bộ giữ nguyên.
- Khóa checkpoint gồm bước, `n_latent`, mọi tham số train, danh sách HVG và danh sách tế bào train: đổi HVG hay tham số thì không nạp nhầm mô hình cũ.
- Mô hình ở `models/d<n>/model.pt`, embedding ở `embeddings/d<n>.npz` (khóa `z_train`, `z_val`, `cell_id_train`, `cell_id_val`; không commit). Donor test 28045 không dùng; muốn dùng thì mã hóa bằng `load_model` + `encode` (chỉ suy luận).
- Quyết định nhóm: embedding = toàn bộ chiều latent, không xếp hạng/chọn chiều.

### Cách kiểm chứng

- Đầu vào: counts nguyên ≥ 0; 2.000 + 134 đặc trưng; train chỉ donor train, validation chỉ donor validation; không có `cell_type`.
- Hội tụ: loss hữu hạn; history `elbo_validation` giảm; validation loss cuối ≤ 1,01 × min (không tăng lại; 1% là lựa chọn của nhóm).
- Suy luận cố định (§5.1): hash `state_dict` trước và sau `get_elbo`/`get_reconstruction_error`/`get_latent_representation` trên donor validation phải giống nhau; mã hóa lại validation cho cùng z.
- `get_elbo` hữu hạn và ≤ −(NLL gene + NLL protein) (vì KL ≥ 0): xác nhận giá trị là ELBO, không phải ELBO âm.
- Embedding hữu hạn, đúng kích thước (số tế bào × d).

### Đầu ra

`selected.json` (`n_latent` được chọn + ELBO từng d), `tables/validation_elbo.csv`, `tables/training.csv` (số epoch, dừng sớm, thời gian, RAM đỉnh), `tables/loss_history.csv`; hình đường loss train/validation nội bộ theo epoch.

### Cách đọc kết quả

- Hai đường loss giảm rồi đi ngang, early stopping dừng trước `max_epochs`: hội tụ theo tiêu chí dừng. Chạm `max_epochs` khi loss còn giảm: dừng do giới hạn tính toán, không gọi là hội tụ đầy đủ (§5.1).
- ELBO và NLL tái tạo xếp hạng khác nhau: báo cáo trade-off, vẫn chọn theo ELBO.

### Hạn chế

- Không dùng biến batch, nên latent không được hiệu chỉnh donor/site; không tuyên bố latent đã loại hiệu ứng donor (§5.1).
- Kết quả phụ thuộc seed khởi tạo; chưa lặp nhiều seed.
- Cả ba cấu hình chạy hết 400 epoch. Theo `loss_history.csv`, ELBO validation nội bộ 50 epoch cuối gần như phẳng ở d = 16/32 (thay đổi < 0,05%) nhưng d = 64 vẫn giảm (≈ 3 nat/tế bào, ≈ 0,3%), nên thứ hạng ELBO giữa các d có thể chịu ảnh hưởng của ngân sách epoch; §5.1 không cho tăng epoch sau khi xem kết quả, nên chỉ ghi nhận.
- Theo §5.1/§6, khi chạy mô hình trên từng fold/random split, totalVI phải train lại trên fold-train; mô hình ở đây là của donor split, nên bước `classification` không dùng totalVI cho random split và công bố hạn chế ở donor CV.

## Kiểm chứng tự động (25/25 đạt)

| Kiểm tra | Kết quả | Chi tiết |
|---|---|---|
| Đầu vào là counts nguyên ≥ 0, chưa log/CLR/z-score (§5.1) | ĐẠT | RNA 2000 HVG, ADT 134 protein |
| Đúng 2.000 HVG chọn trên train + 134 ADT (§5.1) | ĐẠT | 2000 + 134 |
| Train chỉ gồm donor train, validation chỉ donor validation; không có donor test (§6) | ĐẠT | train ['10886', '11466', '12710', '15078', '16710', '18303', '19593']; val ['13272'] |
| Không đưa cell_type vào totalVI (§5.1) | ĐẠT | obs: [] |
| d=16: loss hữu hạn | ĐẠT | 400 epoch |
| d=16: history elbo_validation giảm khi train (đúng early_stopping_mode=min, §5.1) | ĐẠT | epoch đầu 1641.1 → min 1048.3 |
| d=16: tham số mô hình không đổi sau suy luận validation (hash state_dict, §5.1) | ĐẠT | e46896d93321 |
| d=16: get_elbo() hữu hạn, ≤ −(NLL gene + NLL protein) vì KL ≥ 0: đúng là ELBO, cao hơn tốt hơn | ĐẠT | get_elbo = -1379.7; NLL = 1297.9 |
| d=16: validation loss không tăng lại (cuối ≤ 1.01 × min) | ĐẠT | cuối 1049.3, min 1048.3 (epoch 383) |
| d=16: encoder cố định (mã hóa lại validation cho cùng z) | ĐẠT | give_mean=True |
| d=16: embedding hữu hạn, đúng kích thước | ĐẠT | train (71861, 16), val (7365, 16) |
| d=32: loss hữu hạn | ĐẠT | 400 epoch |
| d=32: history elbo_validation giảm khi train (đúng early_stopping_mode=min, §5.1) | ĐẠT | epoch đầu 1695.5 → min 1049.3 |
| d=32: tham số mô hình không đổi sau suy luận validation (hash state_dict, §5.1) | ĐẠT | d1772f28c851 |
| d=32: get_elbo() hữu hạn, ≤ −(NLL gene + NLL protein) vì KL ≥ 0: đúng là ELBO, cao hơn tốt hơn | ĐẠT | get_elbo = -1388.8; NLL = 1303.7 |
| d=32: validation loss không tăng lại (cuối ≤ 1.01 × min) | ĐẠT | cuối 1050.1, min 1049.3 (epoch 398) |
| d=32: encoder cố định (mã hóa lại validation cho cùng z) | ĐẠT | give_mean=True |
| d=32: embedding hữu hạn, đúng kích thước | ĐẠT | train (71861, 32), val (7365, 32) |
| d=64: loss hữu hạn | ĐẠT | 400 epoch |
| d=64: history elbo_validation giảm khi train (đúng early_stopping_mode=min, §5.1) | ĐẠT | epoch đầu 1808.3 → min 1050.8 |
| d=64: tham số mô hình không đổi sau suy luận validation (hash state_dict, §5.1) | ĐẠT | a2323c25fc90 |
| d=64: get_elbo() hữu hạn, ≤ −(NLL gene + NLL protein) vì KL ≥ 0: đúng là ELBO, cao hơn tốt hơn | ĐẠT | get_elbo = -1383.5; NLL = 1300.6 |
| d=64: validation loss không tăng lại (cuối ≤ 1.01 × min) | ĐẠT | cuối 1051.0, min 1050.8 (epoch 398) |
| d=64: encoder cố định (mã hóa lại validation cho cùng z) | ĐẠT | give_mean=True |
| d=64: embedding hữu hạn, đúng kích thước | ĐẠT | train (71861, 64), val (7365, 64) |

## Phát hiện

- ELBO donor validation (cao hơn tốt hơn): d=16: -1379.67; d=32: -1388.76; d=64: -1383.55. Chọn n_latent = 16 (selected.json).
- d=16: 400 epoch (chạy hết 400 epoch, dùng trọng số epoch tốt nhất 383), 100.4 phút (15.07 s/epoch); ELBO âm (loss, history) train 1047.3, validation nội bộ 1049.3.
- d=32: 400 epoch (chạy hết 400 epoch, dùng trọng số epoch tốt nhất 398), 100.5 phút (15.07 s/epoch); ELBO âm (loss, history) train 1049.4, validation nội bộ 1050.1.
- d=64: 400 epoch (chạy hết 400 epoch, dùng trọng số epoch tốt nhất 398), 102.4 phút (15.36 s/epoch); ELBO âm (loss, history) train 1050.9, validation nội bộ 1051.0.

## Diễn giải kết quả

- d=16: validation nội bộ lệch train +0.2%; chạy hết max_epochs, early stopping chưa kích hoạt: validation loss có thể còn giảm, chưa xác nhận hội tụ.
- d=32: validation nội bộ lệch train +0.1%; chạy hết max_epochs, early stopping chưa kích hoạt: validation loss có thể còn giảm, chưa xác nhận hội tụ.
- d=64: validation nội bộ lệch train +0.0%; chạy hết max_epochs, early stopping chưa kích hoạt: validation loss có thể còn giảm, chưa xác nhận hội tụ.
- Thời gian train 1.71 giờ cho 3 cấu hình trên 71,861 tế bào (3 tiến trình song song; tính cả lần train trước khi train tiếp): dùng để ước lượng chi phí train lại trong từng fold/split (§6, §8.2).
- Xếp hạng theo ELBO validation: [16, 64, 32]; theo NLL tái tạo (gene + protein, thấp hơn tốt hơn): [16, 64, 32]. Hai tiêu chí cùng thứ hạng. Chưa có lần lặp để đo dao động nên không tuyên bố các cấu hình tương đương.

## Hình

### loss_curves

![loss_curves](figures/loss_curves.png)

ELBO âm theo epoch, train và 10% validation nội bộ, n = 71,861.

## Bảng

- [`training.csv`](tables/training.csv)
- [`validation_elbo.csv`](tables/validation_elbo.csv)
- [`loss_history.csv`](tables/loss_history.csv)
