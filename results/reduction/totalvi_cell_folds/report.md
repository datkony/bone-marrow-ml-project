# Chọn số chiều latent totalVI

**Giữ 16 chiều.** Cấu hình này đạt ELBO trung bình cao nhất trong cả hai nhóm đánh giá. Trên donor 13272, cấu hình 16 chiều đứng đầu cả ba fold, hơn 64 chiều trung bình 2,86 điểm ELBO mỗi tế bào. Chênh lệch ở fold 0 chỉ khoảng 0,49 điểm. Chưa có lần lặp độc lập để kết luận mức chênh lệch có ý nghĩa thống kê.

| Số chiều | ELBO trung bình 3 fold donor | ELBO 3 fold tế bào, trung bình ± SD | Trung bình 6 fold |
|---:|---:|---:|---:|
| 16 | −1133,07 | −1380,41 ± 8,47 | −1256,74 |
| 32 | −1138,11 | −1387,55 ± 8,35 | −1262,83 |
| 64 | −1135,25 | −1383,27 ± 7,58 | −1259,26 |

## Cách đánh giá

Mỗi encoder được huấn luyện trên bảy donor train. Chia ngẫu nhiên toàn bộ 7.365 tế bào donor 13272 trước lọc lớp thành ba phần rời nhau, mỗi phần 2.455 tế bào, seed 30. Dùng chung [danh sách ID](tables/assignments.csv) cho cả ba cấu hình. Mỗi tế bào được chấm đúng một lần ở mỗi cấu hình. Không cập nhật trọng số. Hash trạng thái mô hình trước và sau suy luận trùng nhau ở cả 9 lượt. Không chấm donor test 28045.

ELBO càng cao càng tốt. Trung bình sáu fold cho mỗi fold trọng số 1/6, nên riêng donor 13272 đóng góp một nửa. Ba phần của donor này dùng chung encoder và chỉ mô tả biến thiên trong một donor. Ba fold donor dùng encoder và danh sách HVG học riêng trên từng fold-train. Vì vậy, ưu tiên đối chiếu các số chiều trong cùng fold. Không diễn giải chênh lệch điểm tuyệt đối giữa hai nhóm như mức suy giảm do donor mới. Fold 2 của mô hình 32 và 64 chiều đã tiếp tục từ checkpoint sau 389 và 363 epoch, với trạng thái optimizer khởi tạo lại.

## Tái lập

Từ thư mục gốc, chạy `python scripts/evaluate_totalvi_cells.py` với môi trường dự án và mô hình đã lưu. [Kết quả chi tiết](tables/validation.csv) gồm ELBO, lỗi tái tạo RNA và ADT, hash và phiên bản scvi-tools. [Bảng tổng hợp](tables/summary.csv) kết hợp kết quả này với các bảng donor [16 chiều](../totalvi_folds/tables/validation_elbo.csv), [32 chiều](../totalvi_folds_d32/tables/validation_elbo.csv) và [64 chiều](../totalvi_folds_d64/tables/validation_elbo.csv).
