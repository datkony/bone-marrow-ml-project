# totalVI theo fold donor CV: một encoder cho mỗi donor fold-train

Bước `totalvi_folds_d64` · 90,261 tế bào × 14,087 đặc trưng · seed 30
· tham số: `{'n_jobs': 1, 'max_cores': 4, 'train': {'seed': 30, 'accelerator': 'cpu', 'batch_key': None, 'max_epochs': 400, 'lr': 0.004, 'batch_size': 256, 'train_size': 0.9, 'early_stopping': True, 'early_stopping_monitor': 'elbo_validation', 'early_stopping_mode': 'min', 'early_stopping_patience': 45, 'early_stopping_min_delta': 0.0, 'check_val_every_n_epoch': 1, 'reduce_lr_on_plateau': True, 'checkpoint_dir': 'checkpoints/totalvi'}}`

## Lý thuyết và phương pháp

> THIẾU `docs/eda/totalvi_folds_d64.md`.

## Kiểm chứng tự động (12/12 đạt)

| Kiểm tra | Kết quả | Chi tiết |
|---|---|---|
| fold_0: counts nguyên ≥ 0, 2000 HVG + 134 ADT (§5.1) | ĐẠT | 2000 + 134 |
| fold_0: donor fold-train và fold-val tách rời, chỉ gồm donor train (§6) | ĐẠT | fit ['10886', '11466', '12710', '16710', '18303', '19593']; val ['15078'] |
| fold_1: counts nguyên ≥ 0, 2000 HVG + 134 ADT (§5.1) | ĐẠT | 2000 + 134 |
| fold_1: donor fold-train và fold-val tách rời, chỉ gồm donor train (§6) | ĐẠT | fit ['10886', '15078', '16710', '18303']; val ['11466', '12710', '19593'] |
| fold_2: counts nguyên ≥ 0, 2000 HVG + 134 ADT (§5.1) | ĐẠT | 2000 + 134 |
| fold_2: donor fold-train và fold-val tách rời, chỉ gồm donor train (§6) | ĐẠT | fit ['11466', '12710', '15078', '19593']; val ['10886', '16710', '18303'] |
| fold_0: loss và embedding hữu hạn, đúng kích thước | ĐẠT | train (41192, 64), val (30669, 64) |
| fold_0: tham số không đổi sau suy luận fold-val, encode lại cho cùng z (§5.1) | ĐẠT | 840c9735a152 |
| fold_1: loss và embedding hữu hạn, đúng kích thước | ĐẠT | train (50875, 64), val (20986, 64) |
| fold_1: tham số không đổi sau suy luận fold-val, encode lại cho cùng z (§5.1) | ĐẠT | c1be604556d4 |
| fold_2: loss và embedding hữu hạn, đúng kích thước | ĐẠT | train (51655, 64), val (20206, 64) |
| fold_2: tham số không đổi sau suy luận fold-val, encode lại cho cùng z (§5.1) | ĐẠT | 3b9c87485e6c |

## Phát hiện

- fold_0 (fit 41,192 tế bào của donor 10886, 11466, 12710, 16710, 18303, 19593): 400 epoch (chạy hết max_epochs, early stopping chưa kích hoạt), 130.3 phút; ELBO fold-val -1098.9.
- fold_1 (fit 50,875 tế bào của donor 10886, 15078, 16710, 18303): 400 epoch (chạy hết max_epochs, early stopping chưa kích hoạt), 157.7 phút; ELBO fold-val -1210.0.
- fold_2 (fit 51,655 tế bào của donor 11466, 12710, 15078, 19593): 400 epoch (chạy hết max_epochs, early stopping chưa kích hoạt), 9.6 phút; ELBO fold-val -1096.8.

## Diễn giải kết quả

- ELBO fold-val không so trực tiếp giữa các fold (donor và số tế bào khác nhau); chỉ dùng để kiểm tra từng encoder hội tụ và suy luận ổn định.

## Hình

## Bảng

- [`training.csv`](tables/training.csv)
- [`validation_elbo.csv`](tables/validation_elbo.csv)
- [`loss_history.csv`](tables/loss_history.csv)
