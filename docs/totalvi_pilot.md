### Mục đích

Chạy thử totalVI `n_latent = 30` trên tập con train trước khi chạy cấu hình đầy đủ: kiểm tra hội tụ, suy luận validation bằng encoder cố định, ghi thời gian/RAM/thiết bị (giai đoạn 2; quy tắc triển khai công nghệ: "thử một lần chạy nhỏ trên subset trước khi chạy cấu hình đầy đủ").

### Cách thực hiện

- Cùng mã và cùng kiểm chứng với bước `totalvi` (xem `docs/totalvi.md`).
- Tập con: 10.000 tế bào train donor split lấy ngẫu nhiên, seed 30 (lựa chọn của nhóm). Validation: toàn bộ donor validation.

### Cách đọc kết quả

- Hội tụ và encoder cố định đạt thì mới chạy đủ 30/50/100 (§6, "Chọn cấu hình chính").
- s/epoch dùng để ước lượng thời gian cấu hình đầy đủ và pilot 711 chiều (giai đoạn 6).
