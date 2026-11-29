# totalVI pilot: n_latent = 30 trên tập con train

Bước `totalvi_pilot` · 90,261 tế bào × 14,087 đặc trưng · seed 30
· tham số: `{'n_latent': [30], 'max_train_cells': 10000, 'n_jobs': 1, 'train': {'seed': 30, 'accelerator': 'cpu', 'batch_key': None, 'max_epochs': 400, 'early_stopping_patience': 45, 'checkpoint_dir': 'checkpoints/totalvi'}}`

## Lý thuyết và phương pháp

### Mục đích

Chạy thử totalVI `n_latent = 30` trên tập con train trước khi chạy cấu hình đầy đủ: kiểm tra hội tụ, suy luận validation bằng encoder cố định, ghi thời gian/RAM/thiết bị (giai đoạn 2; quy tắc triển khai công nghệ: "thử một lần chạy nhỏ trên subset trước khi chạy cấu hình đầy đủ").

### Cách thực hiện

- Cùng mã và cùng kiểm chứng với bước `totalvi` (xem `docs/totalvi.md`).
- Tập con: 10.000 tế bào train donor split lấy ngẫu nhiên, seed 30 (lựa chọn của nhóm). Validation: toàn bộ donor validation.

### Cách đọc kết quả

- Hội tụ và encoder cố định đạt thì mới chạy đủ 30/50/100 (§6, "Chọn cấu hình chính").
- s/epoch dùng để ước lượng thời gian cấu hình đầy đủ và pilot 711 chiều (giai đoạn 6).

## Kiểm chứng tự động (8/8 đạt)

| Kiểm tra | Kết quả | Chi tiết |
|---|---|---|
| Đầu vào là counts nguyên ≥ 0, chưa log/CLR/z-score (§5.1) | ĐẠT | RNA 2000 HVG, ADT 134 protein |
| Đúng 2.000 HVG chọn trên train + 134 ADT (§5.1) | ĐẠT | 2000 + 134 |
| Train chỉ gồm donor train, validation chỉ donor validation; không có donor test (§6) | ĐẠT | train ['10886', '11466', '12710', '15078', '16710', '18303', '19593']; val ['13272'] |
| Không đưa cell_type vào totalVI (§5.1) | ĐẠT | obs: [] |
| d=30: loss hữu hạn | ĐẠT | 400 epoch |
| d=30: validation loss không tăng lại (cuối ≤ 1.01 × min) | ĐẠT | cuối 948.8, min 947.3 (epoch 384) |
| d=30: encoder cố định (mã hóa lại validation cho cùng z) | ĐẠT | give_mean=True |
| d=30: embedding hữu hạn, đúng kích thước | ĐẠT | train (10000, 30), val (6767, 30) |

## Phát hiện

- d=30: 400 epoch (chạy hết 400 epoch, dùng trọng số epoch tốt nhất 384), 13.5 phút (2.02 s/epoch); ELBO train 929.0, validation nội bộ 948.8.

## Diễn giải kết quả

- d=30: validation nội bộ lệch train +2.1%; chạy hết max_epochs, early stopping chưa kích hoạt: validation loss có thể còn giảm, chưa xác nhận hội tụ.
- Thời gian train 0.22 giờ cho 1 cấu hình trên 10,000 tế bào (1 tiến trình song song; tính cả lần train trước khi train tiếp, gồm cả lúc máy ngủ nếu có): dùng để ước lượng chi phí train lại trong từng fold/split và pilot 711 chiều (§6, giai đoạn 6).

## Hình

### loss_curves

![loss_curves](figures/loss_curves.png)

ELBO âm theo epoch, train và 10% validation nội bộ, n = 10,000.

## Bảng

- [`training.csv`](tables/training.csv)
- [`loss_history.csv`](tables/loss_history.csv)
