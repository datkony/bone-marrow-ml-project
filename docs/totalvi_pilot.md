### Mục đích

Pilot totalVI trên subset 10% tế bào bảy donor train trước khi chạy cấu hình đầy đủ: kiểm tra hội tụ, đường đi suy luận validation bằng mô hình cố định, ELBO/NLL tái tạo, thời gian/RAM (§8.4 giai đoạn 1 "chạy pilot toàn pipeline ở subset 10%/25% của bảy donor train"; §5.1 "thử nghiệm đường đi inference và cả hai metric trên validation trước khi mở test").

### Cách thực hiện

- Cùng mã, cùng tham số train và cùng kiểm chứng với bước `totalvi` (xem `docs/totalvi.md`), lưới `n_latent` = 16, 32, 64.
- Subset: 10% tế bào donor train lấy ngẫu nhiên, seed 30 (chọn mức 10% trong 10%/25%: lựa chọn của nhóm). Validation: toàn bộ donor validation.
- `selected.json` của pilot chỉ để tham khảo; bước phân loại dùng `results/reduction/totalvi/selected.json`.

### Cách đọc kết quả

- Hội tụ, suy luận cố định và metric hữu hạn đạt thì mới chạy cấu hình đầy đủ.
- s/epoch và RAM đỉnh dùng để điền bảng tài nguyên §8.2 và ước lượng chi phí train lại trong từng fold/split.
