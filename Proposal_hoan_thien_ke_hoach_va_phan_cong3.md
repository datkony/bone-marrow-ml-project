ĐỀ CƯƠNG ĐỒ ÁN MÔN HỌC MÁY

# 1  Thông tin đề tài

Tên đề tài: So sánh các phương pháp học máy cổ điển trong phân loại tế bào tủy xương từ dữ liệu RNA và protein đơn bào.

Tên tiếng Anh: Comparative Classical Machine Learning Methods for Bone Marrow Cell-Type Classification Using Single-Cell RNA and Protein Data.

Thành viên: Nguyễn Hoàng Đạt (Trưởng nhóm); Nguyễn Hải Yến; Phan Thị Mai Trang.\
Môn học: Học máy. Bài toán chính: phân loại đa lớp có giám sát; phân cụm là nhiệm vụ bổ trợ.

# 2  Đặt vấn đề

Tủy xương chứa nhiều quần thể tế bào có đặc điểm phân tử khác nhau. Công nghệ CITE-seq cho phép đo đồng thời RNA và protein thông qua thẻ kháng thể trên từng tế bào [1, 4]. Phân loại từ các phép đo này hỗ trợ mô tả thành phần quần thể, đồng thời tạo bài toán học máy có số chiều lớn, dữ liệu thưa và phân bố lớp không đồng đều.

Hiệu quả dự đoán phụ thuộc cả thuật toán, biểu diễn đặc trưng và cách đánh giá. Chia ngẫu nhiên tế bào có thể đặt mẫu của cùng người hiến ở cả tập huấn luyện và kiểm tra; vì vậy không trực tiếp phản ánh khả năng dự đoán trên người hiến mới. Đề tài xây dựng nhiệm vụ phân loại tế bào riêng, không sao chép nhiệm vụ tích hợp đa phương thức của cuộc thi gốc.

# 3  Mục tiêu nghiên cứu

Mục tiêu tổng quát là xây dựng quy trình tái lập để so sánh các mô hình phân loại thuộc ba nhóm: (1) K-NN, cây quyết định, Naïve Bayes; (2) hồi quy Softmax–Logistic, Multi-Layer Perceptron (MLP); và (3) SVM trong dự đoán loại tế bào từ RNA, protein và dữ liệu kết hợp. Phương án cơ sở là GaussianNB, multinomial Logistic Regression và RBF SVM; có thể chọn lại từ danh sách Mục 5.3 trước khi khóa thực nghiệm, bảo đảm đủ ba nhóm và các tiếp cận bắt buộc. Mỗi mô hình đã chọn phải được huấn luyện và đánh giá trên cả dữ liệu đầu vào chưa giảm chiều và dữ liệu sau giảm chiều bằng PCA, totalVI. Các mục tiêu cụ thể gồm mô tả dữ liệu theo từng trường và tổng thể; chuẩn hóa và đánh giá thống kê dữ liệu/biểu diễn; so sánh PCA và totalVI về thành phần quan trọng, lượng thông tin bảo tồn và khả năng hỗ trợ phân loại; phân cụm bằng K-Means; đánh giá hai chiến lược chia dữ liệu và hiện tượng quá khớp; đồng thời chuyển đầu ra quyết định của một bộ phân loại thành biến mục tiêu liên tục để thực hiện hồi quy.

RQ1: PCA và totalVI giữ lại, biểu diễn và làm nổi bật thông tin của dữ liệu RNA–protein khác nhau như thế nào? RQ2: Các mô hình được chọn từ ba nhóm khác nhau ra sao về hiệu quả, chi phí và độ nhạy giữa dữ liệu nguyên bản với dữ liệu giảm chiều? RQ3: Kết quả thay đổi thế nào giữa chia ngẫu nhiên theo các tỷ lệ 4:1, 7:3, 6:4 và chia theo Donor; chiến lược nào có dấu hiệu quá khớp và vì sao? RQ4: Các cụm K-Means có phản ánh mức tương đồng đầu vào và sự nhất quán của nhãn hay không? RQ5: Các mô hình hồi quy có thể tái tạo giá trị hàm quyết định của một phân lớp đến mức nào trên dữ liệu nguyên bản và dữ liệu giảm chiều?

Giả thuyết cần kiểm chứng là PCA và totalVI có thể bảo tồn những khía cạnh thông tin khác nhau; giảm chiều có thể hỗ trợ một số mô hình nhưng không bảo đảm cải thiện mọi mô hình; protein có thể bổ sung cho RNA ở một số lớp; chia ngẫu nhiên tế bào có thể cho kết quả lạc quan hơn đánh giá trên người hiến chưa xuất hiện trong huấn luyện; và chất lượng phân cụm có thể không trùng hoàn toàn với chú giải loại tế bào. Nhóm chưa có kết quả huấn luyện để xác nhận các giả thuyết này.

# 4  Bộ dữ liệu sử dụng

Dữ liệu người NeurIPS 2021 Open Problems — Bone Marrow CITE-seq, mã openproblems_bmmc_cite; GEO GSE194122 [1–3]. Tệp đã tải và đọc thành công: GSE194122_openproblems_neurips2021_cite_BMMC_processed.h5ad. Đây là dữ liệu gắn với công trình năm 2021; nhóm sẽ xác nhận chưa được sử dụng trong thực hành môn học.



Bảng 1. Đặc điểm dữ liệu theo kết quả kiểm tra Python của nhóm

| **Thuộc tính**                        | **Giá trị đã kiểm tra**                     |
| ------------------------------------- | ------------------------------------------- |
| Tế bào / tổng đặc trưng               | 90.261 / 14.087                             |
| RNA / ADT                             | 13.953 gene / 134 protein                   |
| Nhãn / người hiến / địa điểm          | 45 / 9 / 4                                  |
| Thiếu cell_type, DonorID, Site        | 0 ở từng trường                             |
| Tên đặc trưng trùng                   | 36 theo phép kiểm tra của nhóm              |
| Tập chính: lớp có mặt ở ≥7 người hiến | 33 lớp; 85.787 tế bào; khoảng 95,0%         |
| Đối chứng phạm vi lớp                 | 45 lớp: 100%; 21 lớp có ở cả 9 donor: 80,8% |

AnnData lưu dữ liệu đã xử lý trong X, số đếm trong layers["counts"], nhãn và nguồn mẫu trong obs; var["feature_types"] phân biệt GEX và ADT. Khảo sát mẫu nhỏ cho thấy RNA có cực đại X = 73,27557, cực đại counts = 62 và 89,29% phần tử X bằng 0; ADT tương ứng là 7,267659; 17.485; 11,08%. Số đếm khác 0 có giá trị nguyên và X khác counts. Đây không phải thống kê toàn ma trận, cũng không đủ để suy ra chính xác phép biến đổi của X.

Tập 33 lớp giữ phần lớn quan sát và giảm số lớp có độ phủ người hiến hạn chế, nhưng không bảo đảm cân bằng hay ưu thế sinh học. Quy tắc và danh sách lớp phải khóa trước huấn luyện, không sửa theo điểm test. Vì đã dùng nhãn toàn bộ dữ liệu để xác định phạm vi, đây là benchmark khám phá trên tập lớp được tuyển chọn. Dữ liệu 45 lớp được giữ nguyên; các lớp loại bỏ phải được công bố.

# 5  Phương pháp thực hiện

**Phạm vi đặc trưng đã chốt:** Chỉ sử dụng 2.134 đặc trưng đầu vào cho các thực nghiệm chính, gồm 2.000 gene RNA biến thiên cao và toàn bộ 134 protein ADT. Không bổ sung nhánh huấn luyện dùng toàn bộ 14.087 đặc trưng. Giữ ma trận đầy đủ làm dữ liệu nguồn để kiểm tra và chọn gene. Đầu vào chưa giảm chiều là ma trận 2.134 đặc trưng sau chọn gene và tiền xử lý, trước PCA/totalVI. Chọn gene chỉ trên train của từng split/fold và áp dụng cùng danh sách cho validation/test cùng các phương pháp so sánh trong split/fold đó. Quyết định này không thay đổi phạm vi nhãn ở Mục 4.

## 5.1  Khám phá và tiền xử lý

EDA dự kiến gồm phân bố lớp; số tế bào theo DonorID và Site; bảng chéo donor–site, lớp–donor và lớp–site; độ thưa RNA/ADT; trung bình, trung vị, phương sai, độ lệch chuẩn, min, max, các tứ phân vị, IQR, hệ số biến thiên, độ lệch (skewness), độ nhọn (kurtosis) và tỷ lệ giá trị 0. Các thống kê được tính theo từng đặc trưng (gene/protein), theo từng phương thức và trên toàn bộ ma trận; khi tổng hợp toàn ma trận phải báo cáo riêng RNA và ADT để tránh che khuất khác biệt phân bố giữa hai phương thức. Với các trường phân loại như cell_type, DonorID và Site, thống kê số lượng, tỷ lệ, số giá trị phân biệt và phân bố chéo. Với X và layers["counts"], báo cáo riêng vì hai ma trận không đồng nhất. Nhóm dùng biểu đồ cột, histogram, boxplot/violin plot, biểu đồ mật độ và bản đồ nhiệt; kiểm tra giá trị thiếu, không hữu hạn, ngoại lệ và tên trùng. Mỗi đặc trưng có mã duy nhất kèm phương thức đo, giữ tên gốc trong bảng ánh xạ; không tự cộng cột trùng tên.

Trên tập huấn luyện của từng split/fold, chọn đúng 2.000 gene biến thiên cao (HVG) từ RNA và giữ toàn bộ 134 protein ADT, tạo thành bộ đặc trưng thống nhất gồm 2.134 đặc trưng đầu vào. Danh sách 2.000 HVG được xác định chỉ từ tập huấn luyện và cố định để áp dụng cho validation/test; không lựa chọn lại theo các tập này. Quy tắc chọn đặc trưng này được áp dụng đồng thời cho PCA, totalVI và tất cả mô hình phân loại, phân cụm, hồi quy, cũng như các thí nghiệm trên dữ liệu đầu vào nguyên bản. Với nhánh PCA, bắt đầu từ counts, chuẩn hóa tổng số đếm mỗi tế bào về 10.000, log1p và chọn HVG [5]. Dự kiến dùng phương pháp độ phân tán trên dữ liệu log; nếu dùng seurat_v3, phải chuyển sang đầu vào counts đúng yêu cầu. Sau đó chuẩn hóa từng gene bằng z-score, sử dụng trung bình và độ lệch chuẩn chỉ học từ tập huấn luyện; áp dụng nguyên các thống kê đó cho validation/test. Với 134 ADT ở nhánh PCA, dự kiến CLR theo tế bào bằng log(count+1) trừ trung bình log của 134 protein trong cùng tế bào; sau đó chuẩn hóa từng protein bằng thống kê huấn luyện. Ghi rõ công thức và trục CLR. Chuẩn hóa theo từng khối trước khi ghép để RNA và ADT có thang đo phù hợp.

Nhánh totalVI sử dụng số đếm RNA của đúng 2.000 HVG đã chọn trên tập huấn luyện và counts của toàn bộ 134 protein ADT; giữ hai phương thức ở dạng số đếm theo yêu cầu của mô hình, không áp dụng log1p, CLR hoặc z-score lên ma trận đầu vào totalVI. totalVI tự mô hình hóa phân bố số đếm RNA và nền/tín hiệu protein để học biểu diễn tiềm ẩn chung [9, 10]. Danh sách HVG và tên protein phải thống nhất giữa train, validation và test; không chọn lại đặc trưng trên validation/test. Không đưa cell_type vào đầu vào hoặc dùng nhãn để huấn luyện biểu diễn totalVI. Khi đánh giá theo Donor, không dùng DonorID của người hiến kiểm tra làm biến batch đã học; chỉ dùng biến kỹ thuật có thể ánh xạ hợp lệ ở dữ liệu mới, chẳng hạn Site nếu các mức cần thiết đã có trong tập huấn luyện. Mọi bước chuẩn hóa, chọn HVG và ước lượng thống kê đều phải được khớp riêng trong từng split/fold; cùng danh sách 2.000 HVG và 134 ADT sau khi khớp được dùng nhất quán cho PCA, totalVI và mọi mô hình downstream trong split/fold đó.



## 5.2  Giảm chiều và biểu diễn kết hợp

**PCA (Principal Component Analysis).** PCA được khớp trên ma trận đặc trưng đã chuẩn hóa của tập huấn luyện, tìm các hướng biến thiên lớn và tạo các điểm thành phần chính (principal component scores). Với phân loại và phân cụm, chọn số chiều d trong {30, 50, 100} bằng validation nội bộ và ngân sách tính toán đã khóa; so sánh PCA và totalVI tại cùng d. Riêng thí nghiệm hồi quy theo yêu cầu 2.4(c), dùng d = floor(2.134/3) = 711 [6]. Với mỗi thành phần, báo cáo eigenvalue, tỷ lệ phương sai giải thích, tỷ lệ phương sai giải thích tích lũy, trung bình, trung vị, phương sai, độ lệch chuẩn, min, max và các tứ phân vị của điểm chiếu. Do PCA được định tâm, trung bình điểm chiếu trên tập khớp phải xấp xỉ 0; sai khác đáng kể cần được kiểm tra.

**totalVI.** totalVI là mô hình xác suất học biểu diễn tiềm ẩn chung từ số đếm RNA và protein của từng tế bào [9, 10]. Phân loại và phân cụm sử dụng số chiều latent được chọn trong {30, 50, 100} theo cùng giao thức so sánh với PCA. Cấu hình `n_latent` = 711 chỉ dành cho hồi quy theo yêu cầu một phần ba số chiều; phải kiểm tra khả thi trước khi cam kết chạy đầy đủ. Cấu hình được đánh giá bằng khả năng tái tạo trên validation và hiệu quả downstream; không sử dụng cell_type để học latent representation. Sau huấn luyện, lấy trung bình hậu nghiệm của z cho từng tế bào làm tọa độ latent. Với từng chiều latent, báo cáo trung bình, trung vị, phương sai, độ lệch chuẩn, min, max, các tứ phân vị và phân bố giá trị. Khác PCA, các chiều latent của totalVI không được sắp thứ tự sẵn theo tỷ lệ phương sai giải thích. Vì vậy, nhóm xếp hạng độ quan trọng của mỗi chiều bằng phép hoán vị: lần lượt hoán vị giá trị của một chiều giữa các tế bào validation, giữ nguyên các chiều còn lại, rồi đo mức tăng negative log-likelihood (NLL) tái tạo RNA và protein trên validation. Lặp lại phép hoán vị với seed cố định; chiều làm NLL tăng nhiều hơn được xem là đóng góp quan trọng hơn. Báo cáo đóng góp riêng RNA, ADT và tổng hợp; đồng thời nêu hạn chế do các chiều latent có thể tương quan hoặc mang thông tin dư thừa.

**Chọn sáu thành phần và trực quan hóa.** Đối với PCA, tính toán và trực quan hóa tỷ lệ phương sai giải thích (Explained Variance Ratio – EVR) của các thành phần được giữ trong cấu hình đang đánh giá, thông qua biểu đồ Scree Plot và biểu đồ phương sai giải thích tích lũy (Cumulative Explained Variance). Việc này nhằm đánh giá mức độ đóng góp thông tin của từng thành phần cũng như lượng thông tin được bảo tồn khi tăng số chiều. Sau đó, lựa chọn sáu thành phần PC1–PC6 theo thứ tự tỷ lệ phương sai giải thích giảm dần.

Đối với totalVI, thực hiện phép hoán vị lần lượt trên tất cả các chiều latent để xác định mức độ đóng góp của từng chiều vào khả năng tái tạo dữ liệu. Cụ thể, lần lượt hoán vị giá trị của từng chiều giữa các tế bào trong tập validation, giữ nguyên các chiều còn lại, sau đó tính mức tăng negative log-likelihood (ΔNLL) so với trường hợp không hoán vị. Thực hiện lặp lại với nhiều seed cố định và báo cáo mức tăng NLL trung bình, độ lệch chuẩn cho từng chiều; đồng thời phân tích riêng mức đóng góp đối với dữ liệu RNA, ADT và tổng hợp cả hai phương thức. Trực quan hóa mức tăng NLL do hoán vị của toàn bộ các chiều latent bằng biểu đồ, sắp xếp theo thứ tự mức đóng góp giảm dần. Từ kết quả này, lựa chọn sáu chiều latent có mức tăng NLL lớn nhất theo tiêu chí đã đề ra.

Sau khi lựa chọn sáu thành phần quan trọng nhất của mỗi phương pháp, thực hiện trực quan hóa scatter plot cho tất cả các cặp hai chiều trong sáu chiều đã chọn, tương ứng 15 cặp cho mỗi phương pháp. Các điểm dữ liệu được tô màu theo nhãn `cell_type` để quan sát khả năng phân tách giữa các loại tế bào; đồng thời có thể tạo thêm các phiên bản tô màu theo `DonorID` và `Site` nhằm kiểm tra ảnh hưởng của người hiến và địa điểm thu thập mẫu đến cấu trúc phân bố. Báo cáo rõ số lượng điểm được sử dụng trong từng biểu đồ, quy tắc lấy mẫu (nếu có) và sử dụng cùng một tập tế bào, cùng quy tắc lấy mẫu và seed giữa các phương pháp để bảo đảm tính nhất quán khi so sánh.

**Lượng thông tin được bảo tồn.** Với PCA, báo cáo tỷ lệ phương sai giải thích của từng thành phần, tổng phương sai tích lũy của sáu thành phần quan trọng và của số chiều được giữ lại. Với totalVI, do latent dimensions không có explained-variance ratio tương đương PCA, đánh giá bằng khả năng tái tạo trên dữ liệu validation chưa tham gia huấn luyện: NLL của RNA và ADT, mức giảm NLL so với mô hình mốc không sử dụng thông tin latent theo từng tế bào, và sai số tái tạo/độ tương quan giữa số đếm quan sát với giá trị tái tạo. Có thể báo cáo tỷ lệ giảm NLL như một chỉ báo thông tin tái tạo; chỉ báo này không đồng nhất về ý nghĩa với explained variance của PCA nên không diễn giải hai con số như cùng một thước đo tuyệt đối.

**Quan hệ giữa thành phần và đầu ra.** Trực quan hóa phân bố điểm của sáu thành phần theo cell_type bằng boxplot/violin plot, đồng thời biểu diễn scatter theo từng cặp thành phần và tô màu theo nhãn. Định lượng mức liên hệ bằng mutual information giữa từng chiều với cell_type và effect size eta-squared từ phân tích phương sai một yếu tố; với phân bố không đáp ứng giả định, bổ sung kiểm định phi tham số và effect size phù hợp. Báo cáo thêm silhouette khi xem cell_type là nhãn tham chiếu trong không gian biểu diễn. Phân tích tương tự theo DonorID/Site để nhận biết chiều nào có thể phản ánh khác biệt nguồn mẫu thay vì khác biệt loại tế bào.

**So sánh biểu diễn kết hợp.** Nhánh PCA dùng ma trận nối các gene HVG và 134 ADT đã xử lý theo quy trình PCA; mỗi khối được chuẩn hóa theo thống kê huấn luyện trước khi ghép. Nhánh totalVI học trực tiếp biểu diễn chung từ RNA và protein counts. Khi so sánh riêng RNA, riêng ADT và kết hợp, giữ cùng tế bào, split và quy tắc chọn đặc trưng; chỉ thay đổi phương thức đầu vào tương ứng. Hai nhánh có giả định phân bố và cách chuẩn hóa khác nhau nên phải mô tả rõ, không xem kết quả của chúng là hai phép biến đổi có cùng cơ chế.

## 5.3  Phân cụm và phân loại

**Phân cụm K-Means.** K-Means được áp dụng trên các biểu diễn PCA và totalVI đã chuẩn hóa phù hợp với khoảng cách Euclidean, không sử dụng cell_type trong bước học cụm. Khởi đầu k=33 để đối chiếu với 33 lớp của benchmark; đồng thời khảo sát một khoảng k hợp lý (ví dụ 2–50) bằng elbow/inertia, Silhouette, Davies–Bouldin và Calinski–Harabasz. Cố định số lần khởi tạo và thử nhiều seed. Đánh giá quan hệ giữa các mẫu đầu vào trong cụm bằng khoảng cách trung bình nội cụm, khoảng cách giữa tâm cụm, inertia và Silhouette; đánh giá quan hệ giữa nhãn trong từng cụm bằng purity, entropy nhãn, homogeneity, completeness, V-measure, ARI và NMI. Chỉ dùng nhãn sau khi đã tạo cụm để đánh giá, không dùng nhãn để huấn luyện K-Means. Cụm có thể phản ánh trạng thái chuyển tiếp hoặc nguồn mẫu nên không buộc trùng loại tế bào.

Trực quan hóa các cặp hai chiều của biểu diễn đã chọn: màu sắc biểu thị cluster_id, hình dạng marker biểu thị cell_type; dùng ánh xạ màu/hình dạng cố định và chú giải rõ ràng. Do có nhiều lớp, nếu đồ thị tổng thể khó đọc, chia thành các panel theo nhóm lớp hoặc cụm nhưng giữ nguyên quy tắc ánh xạ để vẫn phân biệt được cả cụm và nhãn. Tạo thêm đồ thị đối chiếu màu theo cell_type và hình dạng theo cluster_id khi cần kiểm tra độ nhất quán.

**Danh sách mô hình hợp lệ để lựa chọn theo Mục 2.4(a) của PDF.**

| Nhóm | Họ mô hình | Biến thể và lưu ý |
| --- | --- | --- |
| 1 | K-Nearest Neighbors (K-NN) | Dựa trên khoảng cách, thường phi tuyến; cần chuẩn hóa, chọn k và kiểm soát chi phí dự đoán. |
| 1 | Decision Tree | Phân biệt, phi tuyến; điều chuẩn bằng độ sâu, số mẫu tối thiểu ở lá và pruning. |
| 1 | Naive Bayes | Tiếp cận sinh. GaussianNB phù hợp đầu vào liên tục có thể âm sau scaling/PCA. MultinomialNB/ComplementNB yêu cầu không âm, không dùng trực tiếp với PCA/z-score. BernoulliNB cần quy tắc nhị phân hóa phù hợp. Các biến thể vẫn thuộc cùng một họ. |
| 2 | Softmax / Logistic Regression | Phân biệt, tuyến tính; dùng softmax cho đa lớp, điều chuẩn L2 và chọn C. |
| 2 | Multi-Layer Perceptron (MLP) | Phân biệt, phi tuyến khi có hidden layers với activation phi tuyến; chọn kiến trúc, alpha và early stopping. |
| 3 | Support Vector Machine (SVM) | Linear SVM là tuyến tính; RBF/polynomial SVM là phi tuyến. Chọn kernel, C và gamma khi áp dụng; kiểm soát chi phí. |

**Quy tắc lựa chọn:** ít nhất ba mô hình, ít nhất một từ mỗi nhóm, có tiếp cận sinh/phân biệt và tuyến tính/phi tuyến. Để bảo đảm phần sinh theo danh sách, giữ Naive Bayes. Hai phương án rõ ràng: GaussianNB + Logistic Regression + RBF SVM; hoặc GaussianNB + MLP + Linear SVM. K-NN/Decision Tree có thể bổ sung. Không coi các biến thể SVM là các nhóm khác nhau. Random Forest/XGBoost không được liệt kê trong ba nhóm của PDF nên không thay thế mô hình bắt buộc nếu chưa được giảng viên chấp nhận.

Các bảng và phân công phía sau dùng GaussianNB + Logistic Regression + RBF SVM làm phương án cơ sở để ước lượng công việc. Nhóm được chọn phương án khác trong danh sách trước khi khóa thực nghiệm; phải cập nhật phân công, tham số, số lượt chạy và giữ đủ các yêu cầu trên. Nếu thay RBF SVM bằng Linear SVM, cần mô hình phi tuyến khác, chẳng hạn MLP. Mọi lựa chọn dựa trên EDA/validation nội bộ, không dựa trên test.

**Phương án cơ sở hiện tại (có thể điều chỉnh trước khi khóa thực nghiệm).** EDA dùng để giải thích dữ liệu và xác định tiền xử lý, không thay thế ba mô hình bắt buộc dưới đây. Bộ mô hình bảo đảm đủ ba nhóm, tiếp cận sinh/phân biệt và tuyến tính/phi tuyến.

| Nhóm | Mô hình | Vai trò và tham số |
| --- | --- | --- |
| 1 | Gaussian Naive Bayes | Mô hình sinh; điều chỉnh var_smoothing trong {1e-9, 1e-8, 1e-7}; không giả định các gene độc lập thực sự. Trang phụ trách triển khai. |
| 2 | Multinomial Logistic Regression | Phân biệt tuyến tính; L2, C trong {0,1; 1; 10}; thử trọng số lớp. Đạt phụ trách. |
| 3 | RBF SVM | Phân biệt phi tuyến; C trong {0,1; 1; 10}, gamma trong {scale, 0,01}. Đạt phụ trách; Yến triển khai và giải thích một cấu hình SVM cùng đánh giá để bảo đảm mỗi người thực hiện phương pháp đã học. |

Nếu RBF SVM vượt ngân sách, dùng tập train con cố định, phân tầng theo lớp và dùng cùng tập con cho cả ba mô hình trong bảng so sánh chính; giữ nguyên tập đánh giá. Không thay RBF bằng LinearSVC mà bỏ mất đối chứng phi tuyến. Ghi số mẫu, seed, giới hạn thời gian/RAM và mọi thay đổi trước khi mở test.

Mỗi mô hình đã chọn phải chạy trên cả ba dạng đầu vào: (i) ma trận đặc trưng nguyên bản sau tiền xử lý nhưng trước giảm chiều; (ii) biểu diễn PCA; và (iii) biểu diễn totalVI. Dùng cùng split, cùng tập tế bào và quy tắc chọn siêu tham số tương đương để so sánh công bằng. Nhóm 2 và Nhóm 3 cũng là nguồn ứng viên để chọn bộ phân loại tạo đầu ra liên tục cho thí nghiệm hồi quy ở Mục 6. Các mô hình phân loại được triển khai theo Scikit-learn [7]; totalVI là phương pháp học biểu diễn, không được tính là một bộ phân loại trong ba nhóm.

# 6  Thiết kế thực nghiệm

Bảng 2. Phân chia khám phá đã được nhóm tạo; mỗi tập có đủ 33 lớp

| **Tập**    | **Người hiến**                                  | **Tế bào** |
| ---------- | ----------------------------------------------- | ---------- |
| Huấn luyện | 10886, 11466, 12710, 15078, 16710, 18303, 19593 | 68.539     |
| Validation | 13272                                           | 6.767      |
| Kiểm tra   | 28045                                           | 10.481     |



Không có người hiến chung giữa ba tập. Donor 15078 xuất hiện ở bốn địa điểm, phần lớn donor khác chỉ ở một địa điểm; do đó hiệu ứng donor và site có thể bị trộn lẫn. Nhóm dự kiến GroupKFold ba fold trên bảy donor huấn luyện cho cấu hình rút gọn, học lại tiền xử lý và mô hình totalVI trong từng fold [8]. Báo cáo độ phủ lớp, điểm từng fold và độ phân tán; không dùng số tế bào thay cho số người hiến độc lập.

**Chiến lược chia ngẫu nhiên.** Với phân loại, tạo các split ngẫu nhiên có phân tầng theo cell_type với tỷ lệ train:validation lần lượt là 4:1, 7:3 và 6:4. Lặp lại bằng một số seed cố định (tối thiểu 3 seed) để báo cáo trung bình và độ lệch chuẩn. Các tập giữ lại được dùng làm đánh giá ngoài tập huấn luyện; siêu tham số được chọn bằng cross-validation bên trong tập train, không tối ưu trực tiếp trên tập giữ lại dùng để báo cáo cuối cùng.

**Chiến lược chia theo Donor.** Giữ nguyên phân chia đã tạo ở Bảng 2: 7 donor cho train, donor 13272 cho validation và donor 28045 cho test; không có donor giao nhau giữa các tập. Validation donor dùng để chọn cấu hình; test donor chỉ được mở sau khi khóa pipeline, mô hình và siêu tham số. GroupKFold ba fold trên bảy donor train dùng để đánh giá độ ổn định bổ sung. Do chỉ có một donor validation và một donor test trong split cố định, phải báo cáo giới hạn về số người hiến độc lập và ảnh hưởng có thể có của Site.

**Kiểm tra quá khớp và khả năng khái quát hóa.** Với từng mô hình, từng biểu diễn và từng chiến lược chia, ghi nhận điểm trên train và tập giữ lại; tính generalization gap (Macro-F1 train trừ Macro-F1 validation/test), đồng thời vẽ learning curve theo số mẫu huấn luyện và theo dõi diễn biến điểm validation khi thay đổi độ phức tạp/regularization. Với hồi quy, sử dụng chênh lệch RMSE train–validation/test và R² tương ứng. Kết luận quá khớp khi điểm train cao rõ rệt nhưng điểm tập giữ lại thấp hơn ổn định, đặc biệt khi khoảng cách tăng theo độ phức tạp hoặc thêm dữ liệu huấn luyện không cải thiện tập giữ lại. Phải chỉ rõ hiện tượng đó xuất hiện ở tỷ lệ random nào, ở split Donor nào, với mô hình/biểu diễn nào; không kết luận trước khi có kết quả. Phân biệt quá khớp với dịch chuyển phân bố: điểm donor thấp hơn random nhưng generalization gap trong split donor không lớn có thể chủ yếu phản ánh khác biệt donor/site, không tự động chứng minh overfitting. Chia ngẫu nhiên tế bào có donor trùng giữa train và validation/test có thể tạo đánh giá lạc quan do mô hình khai thác dấu hiệu đặc thù donor.

**Bảng 3. Kế hoạch thực nghiệm**

| **TN và mục tiêu** | **Thiết kế và biến kiểm soát** | **Chỉ số và hiểu biết** |
| ------------------ | ----------------------------- | ------------------------ |
| 1. EDA và thống kê | Thống kê theo từng gene/protein, từng phương thức và toàn thể; phân bố lớp, DonorID, Site; kiểm tra thiếu, 0, ngoại lệ và tương quan | Mean, median, variance, SD, min/max, quartile, IQR, skewness, kurtosis, tỷ lệ 0; mô tả đặc điểm dữ liệu |
| 2. Giảm chiều | PCA và totalVI; chọn d trong {30, 50, 100} cho phân loại/phân cụm, d=711 riêng cho hồi quy; chọn sáu chiều theo tiêu chí riêng | Explained variance của PCA; NLL tái tạo/độ giảm NLL của totalVI; thống kê điểm chiếu và latent |
| 3. Phân loại | GaussianNB, Logistic Regression và RBF SVM; chạy từng mô hình trên đầu vào nguyên bản, PCA và totalVI | Macro-F1, Accuracy, Weighted-F1, precision/recall, ma trận nhầm lẫn, thời gian và bộ nhớ |
| 4. Phương thức | RNA, ADT, kết hợp; trong nhánh kết hợp dùng thống nhất 2.000 HVG và 134 ADT; cùng tế bào, split và quy tắc xử lý từng khối | Macro-F1, recall lớp; mức đóng góp bổ sung của từng phương thức |
| 5. Chiến lược chia | Random train:validation = 4:1, 7:3, 6:4 so với chia theo Donor; cùng pipeline và mô hình | Macro-F1, kết quả từng donor/fold, độ phân tán; khác biệt bối cảnh dự đoán |
| 6. Quá khớp | So sánh train với validation/test cho từng tỷ lệ random và split Donor; learning curve, độ phức tạp và regularization | Generalization gap, learning curve; xác định chiến lược/mô hình/biểu diễn có dấu hiệu overfitting và nguyên nhân |
| 7. Phân cụm | Chỉ dùng K-Means trên PCA và totalVI; k=33 ban đầu và khảo sát k; không dùng nhãn khi fit | Inertia, khoảng cách nội/ngoại cụm, Silhouette, Davies–Bouldin, Calinski–Harabasz, purity, entropy, ARI, NMI, homogeneity/completeness |
| 8. Độ nhạy và độ bền | Lưới nhỏ siêu tham số; GroupKFold trên donor train; khóa test | Macro-F1 validation, chi phí; điểm từng fold, trung bình và độ lệch chuẩn |
| 9. Hồi quy từ hàm quyết định | Chọn một bộ phân loại từ Nhóm 2 hoặc 3 và một lớp; tạo score liên tục; tối thiểu hai hồi quy trên đầu vào nguyên bản, PCA 1/3 chiều và totalVI 1/3 chiều; hai chiến lược chia | MAE, RMSE, R², tương quan Pearson/Spearman; khả năng tái tạo score và ảnh hưởng của biểu diễn |

**Thực nghiệm phân loại.** Thực nghiệm đi theo giai đoạn, không chạy tích mọi tổ hợp: EDA và khóa phạm vi; chọn mô hình từ ba nhóm; đánh giá đầu vào nguyên bản; so sánh PCA/totalVI và phương thức; kiểm tra split, quá khớp và độ bền. Mọi mô hình đã chọn phải được chạy trên cả dữ liệu nguyên bản lẫn dữ liệu giảm chiều bằng từng phương pháp. Nếu K-NN trên dữ liệu nguyên bản quá tốn tài nguyên, dùng tập huấn luyện con cố định và áp dụng cùng tập con cho các đối chứng liên quan; mọi lấy mẫu phải được ghi rõ. Dữ liệu nguyên bản trong các thí nghiệm downstream là ma trận 2.134 đặc trưng sau chọn HVG và giữ 134 ADT, không phải toàn bộ 14.087 đặc trưng ban đầu.

Macro-F1 là chỉ số chính vì cho mỗi lớp trọng số bằng nhau. Báo cáo thêm Accuracy, Weighted-F1, precision/recall và số mẫu từng lớp, ma trận nhầm lẫn chuẩn hóa theo nhãn thật. Lớp hiếm có thể làm Macro-F1 biến động mạnh. Thời gian tiền xử lý, huấn luyện, dự đoán và bộ nhớ được ghi riêng trên cùng môi trường.

**Chuyển sang bài toán hồi quy.** Chọn một bộ phân loại đã được chọn từ Nhóm 2 (Softmax–Logistic hoặc MLP) hoặc Nhóm 3 (SVM), sau đó chọn một lớp cell_type có đủ số mẫu trong các tập đánh giá. Nếu dùng Softmax–Logistic, biến mục tiêu liên tục là xác suất softmax của lớp đã chọn, p(y=c|x). Nếu dùng SVM, biến mục tiêu là giá trị decision_function/one-vs-rest score tương ứng với lớp đó. Bộ phân loại tham chiếu được huấn luyện trên ma trận đặc trưng nguyên bản sau tiền xử lý nhưng trước giảm chiều; chỉ chọn một nguồn score từ bộ phân loại này làm mục tiêu tham chiếu cho toàn bộ phép so sánh, để ba dạng đầu vào cùng dự đoán một biến mục tiêu và kết quả có thể đối chiếu trực tiếp.

Để tránh tạo score huấn luyện quá lạc quan, score của các mẫu train được tạo bằng out-of-fold prediction: mỗi mẫu được chấm bởi bộ phân loại không được huấn luyện trên chính mẫu đó. Score validation/test được tạo bởi bộ phân loại tham chiếu trên, chỉ huấn luyện bằng ma trận đặc trưng nguyên bản của train. Chuẩn hóa score mục tiêu (nếu cần) chỉ bằng thống kê từ score train out-of-fold. Từ đó huấn luyện tối thiểu hai mô hình hồi quy, dự kiến Ridge Regression và RandomForestRegressor, trên cùng biến mục tiêu liên tục nhưng với ba bộ đặc trưng đầu vào: (i) ma trận nguyên bản sau tiền xử lý, trước giảm chiều; (ii) PCA giữ lại d = floor(P/3) thành phần; (iii) totalVI có số chiều latent d = floor(P/3). P là tổng số đặc trưng đầu vào thống nhất sau tiền xử lý và chọn đặc trưng; P = 2.000 HVG + 134 ADT = 2.134, do đó d = floor(P/3) = 711. Cùng một giá trị d được dùng cho PCA và totalVI để so sánh tỷ lệ giảm chiều tương đương. Cấu hình totalVI có 711 chiều latent có thể tốn tài nguyên đáng kể; phải ghi rõ thời gian, bộ nhớ, cấu hình phần cứng và tình trạng hội tụ. Nếu cấu hình 711 chiều không khả thi, báo cáo kết quả pilot và xin thống nhất phương án với giảng viên; không âm thầm thay bằng cấu hình nhỏ hơn.

Với hồi quy, chiến lược random dùng train:test = 4:1, 7:3 và 6:4; có thể phân tầng theo cell_type trước khi chia để giữ độ phủ lớp. Chiến lược Donor dùng train trên bảy donor, validation trên donor 13272 để chọn mô hình hồi quy và test cuối trên donor 28045; không trộn donor giữa các tập. Với split random, chọn siêu tham số hồi quy bằng cross-validation trong train; với split Donor, chỉ dùng validation donor cho lựa chọn. Đánh giá bằng MAE, RMSE, R², tương quan Pearson và Spearman giữa score dự đoán với score tham chiếu. So sánh từng mô hình hồi quy giữa ba dạng đầu vào, từng tỷ lệ chia và split Donor; giải thích khác biệt dựa trên lượng thông tin bảo tồn, sai số biểu diễn, tính tuyến tính/phi tuyến của quan hệ và dịch chuyển donor/site. Biến mục tiêu này là score do bộ phân loại tạo ra, không phải phép đo sinh học liên tục độc lập.

Test donor 28045 chỉ được đánh giá sau khi khóa danh sách cấu hình và siêu tham số; không dùng điểm test để chọn lại mô hình. So sánh chia ngẫu nhiên cũng thực hiện sau khi khóa lựa chọn. Do thành phần kiểm tra khác nhau, chênh lệch giữa giao thức không được coi là hiệu ứng nhân quả thuần túy của donor.

HVG, scaling, PCA, totalVI, chuẩn hóa score và mọi thống kê tiền xử lý chỉ được khớp trên tập huấn luyện hoặc fold tương ứng, rồi áp dụng cho validation/test bằng tham số đã học. totalVI của mỗi fold được học trên dữ liệu train; biểu diễn của các mẫu validation/test được suy luận bằng cơ chế ánh xạ/query phù hợp, không tái huấn luyện chung trên test. Môi trường gồm Python, Jupyter, Scanpy, Pandas, NumPy, Scikit-learn, Matplotlib và scvi-tools. Kho GitHub lưu phiên bản thư viện, seed, checksum dữ liệu, danh sách lớp, mã tế bào từng split, cấu hình, kết quả và hướng dẫn chạy.





## 6.1. Đối chiếu yêu cầu môn học và giới hạn phạm vi

- Dữ liệu có nhãn obs["cell_type"] gồm 45 loại; benchmark chính vẫn dùng 33 lớp theo quy tắc độ phủ donor ở Mục 4. Chọn 2.134 đặc trưng không làm thay đổi phạm vi nhãn. Không dùng cell_type làm đầu vào; DonorID/Site/batch là metadata để chia tập và phân tích, không tự động tính là thuộc tính phân loại đầu vào.
- Cần thống nhất với giảng viên về dữ liệu đầu vào chỉ gồm số dưới mục 3 của Projects_Ideas.pdf hoặc ngoại lệ cho mục 2; không thêm metadata chỉ để đáp ứng hình thức.
- totalVI không có explained-variance ratio tương đương PCA. Cần xác nhận chấp nhận NLL/tái tạo làm tiêu chí thay thế. Nếu không được chấp nhận, thống nhất phương pháp giảm chiều thứ hai đáp ứng rubric trước khi triển khai và giữ totalVI là mở rộng; không gọi tỷ lệ giảm NLL là explained variance.
- Xác nhận cách hiểu số chiều ban đầu là P=2.134 sau chọn đặc trưng và làm tròn xuống d=711 trong mục 2.4(c). Một phần ba chỉ bắt buộc cho so sánh hồi quy, không áp dụng cho mọi thí nghiệm.
- Hồi quy từ score là nhiệm vụ bắt buộc của mục 2.4(c), đánh giá khả năng xấp xỉ bộ phân loại, không phải dự đoán một đại lượng sinh học đo độc lập. Tạo score out-of-fold phải học lại toàn bộ tiền xử lý của teacher trong từng fold.
- Số liệu bổ sung do nhóm cung cấp: 12 batch; split nguồn train=66.175, test=15.066, IID holdout=9.020, tổng 90.261 tế bào. Phải đối chiếu tên trường và membership bằng script trước khi sử dụng; batch không đồng nghĩa donor. Các split nguồn không thay thế giao thức random/Donor đã định nghĩa và chưa được xác nhận là donor độc lập.
- Khóa ba tỷ lệ random 4:1, 7:3, 6:4; ba classifier; đầu vào 2.134 đặc trưng và hai biểu diễn giảm chiều; K-Means; hai hồi quy và cấu hình một phần ba. RNA-only/ADT-only là phân tích bổ sung giới hạn ở baseline Logistic Regression, không chạy toàn bộ tích tổ hợp totalVI theo từng modality.
- Chọn số chiều và tham số bằng validation nội bộ; chỉ báo cáo test sau khi khóa cấu hình. Xếp hạng latent trên validation nội bộ là bước lựa chọn/phân tích, không phải phép fit trên train; giữ test độc lập. Suy luận totalVI bằng encoder cố định; nếu query adaptation cập nhật tham số từ dữ liệu giữ lại, phải báo cáo thành giao thức riêng, không gọi là đánh giá inductive với mô hình cố định.
- Phép hoán vị latent chỉ làm cho cấu hình chính được chọn, trên tập validation nội bộ lấy mẫu cố định tối đa 2.000 tế bào với 3 seed. Ghi công thức reconstruction NLL có điều kiện, giữ nguyên library size/covariates, định nghĩa cách tổng hợp RNA/ADT và so sánh cùng tế bào. Đây là độ nhạy tái tạo, không phải độ quan trọng sinh học hay explained variance. Chỉ triển khai sau khi kiểm chứng phép tính trên pilot.
- Giữa kỳ: hoàn thành tiền xử lý, hai phương pháp giảm chiều và trực quan hóa tương ứng, ít nhất hai mô hình phân loại, cùng đủ bốn nhóm tài liệu. Nếu totalVI còn vướng khả thi/rubric, thống nhất phương án trước mốc này.
- PDF quy định report khoảng 15–20 trang A4, Times New Roman 13, giãn dòng 1,3–1,5; không quy định ngày 14/12, 28/12, năm cập nhật dữ liệu 2024 hoặc bắt buộc Word/PowerPoint. Các ngày trong kế hoạch là mốc nhóm đặt ra, cần đối chiếu lịch giảng viên. Chọn PowerPoint + PDF làm bản trình bày chính; LaTeX/Beamer chỉ tùy chọn khi không phát sinh bộ sản phẩm trùng lặp. Không cần đồng thời duy trì hai bản báo cáo Word và LaTeX.



### 6.2. Giao thức triển khai và tiêu chí hoàn thành

**Chọn cấu hình chính.** Bắt đầu pilot PCA/totalVI ở d=30. Chỉ mở rộng sang 50 và 100 khi pilot ổn định và ngân sách cho phép. Chọn một d chung cho PCA/totalVI bằng Macro-F1 validation nội bộ của Logistic Regression; cell_type chỉ phục vụ chọn cấu hình downstream, không đưa vào hàm mất mát huấn luyện totalVI. Không tuyên bố toàn bộ lựa chọn biểu diễn là không giám sát. Dùng cùng d đã khóa cho cả ba classifier trong bảng chính.

**Tập thí nghiệm bắt buộc.** Với mỗi tỷ lệ random 4:1, 7:3, 6:4 và mỗi seed trong {0, 1, 2}, chạy ba classifier trên ba đầu vào (2.134 đặc trưng, PCA d, totalVI d): 81 lượt fit classifier sau khi khóa tham số, chưa tính tuning. Thêm chín lượt cho split Donor cố định. Các biểu diễn được dùng lại giữa classifier trong cùng split nhưng không dùng lại giữa các fold có train khác nhau. Với hồi quy, chạy Ridge và RandomForestRegressor trên ba đầu vào (2.134, PCA 711, totalVI 711) cho ba tỷ lệ random cùng ba seed: 54 lượt, thêm sáu lượt split Donor. Tham số, teacher và preprocessing được fit riêng theo split. Không đồng nhất target score giữa các split khác nhau; chỉ giữ cùng target giữa các mô hình/biểu diễn trong một split. GroupKFold là phân tích bổ sung giới hạn ở cấu hình chính, chỉ thực hiện khi đủ tài nguyên; không mở rộng mọi tổ hợp.

**Tuning và chống rò rỉ.** Với random split, tuning dùng CV nội bộ trên train; mọi bước HVG, scaling, PCA/totalVI trong CV được học lại trên fold-train. Không dùng outer validation để early stopping hoặc chọn d rồi báo cáo nó như điểm đánh giá độc lập. totalVI dùng validation nội bộ trong train để early stopping; tập giữ lại ngoài chỉ để suy luận và tính điểm. Với giao thức Donor, donor validation được phép dùng chọn cấu hình nên điểm của donor này là điểm lựa chọn, không phải đánh giá cuối độc lập. Nếu GroupKFold thiếu lớp trong fold-train, công bố lớp thiếu và quy tắc tính metric; không thay split theo kết quả test.

**K-Means và đồ thị.** Chạy trên train với cấu hình chính; chọn k bằng chỉ số không dùng nhãn (thử k trong {10, 20, 33, 40, 50}), báo cáo riêng k=33 là đối chứng biết trước số lớp. Nhãn chỉ dùng đối chiếu sau fit. Silhouette dùng tối đa 5.000 tế bào với seed cố định để kiểm soát chi phí; cùng tập tế bào giữa biểu diễn. Chuẩn hóa latent theo thống kê train; với PCA, nêu rõ có chuẩn hóa PC scores hay không vì thao tác này thay đổi trọng số khoảng cách. Hình 15 cặp đưa vào phụ lục; report 15–20 trang chỉ giữ hình tiêu biểu. Không bắt buộc tính full-rank PCA chỉ để tạo scree plot; EVR tích lũy được tính theo tổng phương sai đầu vào, không chuẩn hóa lại để các PC giữ lại luôn cộng thành 100%.

**Kiểm soát nguồn dữ liệu và tài nguyên.** Các số 90.261 tế bào, 45 lớp, 9 donor, 12 batch và các split nguồn cần được lưu kèm script kiểm tra, checksum và tên trường metadata. Chưa coi số batch hay split người dùng cung cấp là kết quả kiểm tra độc lập. Giữ nguyên 33 lớp làm benchmark chính đã công bố; không đổi lớp theo điểm validation/test. Sau pilot, cập nhật ước lượng giờ làm, thời gian máy và giới hạn phần cứng; 68 giờ/người là dự toán, không phải bằng chứng toàn bộ kế hoạch đã khả thi. Cấu hình 711 chiều có pilot và quyết định tiếp tục riêng ở giai đoạn 6. Nếu cần thay phương pháp để đáp ứng rubric/khả thi, ghi rõ quyết định giảng viên trước khi thay thiết kế.

# 7  Kết quả dự kiến

Sản phẩm của đồ án gồm bốn nhóm tài liệu bắt buộc: (1) báo cáo kết quả; (2) bản trình bày; (3) chương trình nguồn của các phương pháp thực nghiệm; và (4) tệp hướng dẫn dạng văn bản về dữ liệu, cấu trúc thư mục và cách chạy các kịch bản thực nghiệm. Các sản phẩm phải được đóng gói đầy đủ ở cả mốc giữa kỳ và cuối kỳ; không gửi kèm dữ liệu gốc, dữ liệu đã xử lý, checkpoint hoặc các tệp dữ liệu trung gian có thể tái tạo từ dữ liệu gốc.

**7.1. Báo cáo (report).** Báo cáo cuối kỳ dài khoảng 15–20 trang khổ A4, sử dụng Times New Roman cỡ 13, căn đều hai bên (Justify), khoảng cách dòng 1,3–1,5. Báo cáo cần có trang bìa, mục lục, danh mục hình/bảng nếu cần, các đề mục đánh số nhất quán và tài liệu tham khảo. Nội dung tối thiểu gồm: (i) giới thiệu bài toán, động cơ và mục tiêu; (ii) cơ sở lý thuyết của các phương pháp được sử dụng, gồm PCA, totalVI (nếu được chấp nhận), các mô hình phân loại đã chốt, K-Means và các mô hình hồi quy; (iii) mô tả dữ liệu, EDA, thống kê, tiền xử lý và thiết kế đánh giá; (iv) kết quả thực nghiệm, bảng/biểu đồ và phân tích so sánh; (v) thảo luận hạn chế, kết luận và hướng phát triển. Phần kết quả phải trình bày rõ các cấu hình, seed, split, chỉ số đánh giá và điều kiện thực nghiệm; phân biệt kết quả đã đo với giả thuyết hoặc nhận định.

**7.2. Bản trình bày.** Chuẩn bị tệp trình chiếu PowerPoint (`.pptx`) và bản xuất PDF để trình bày. Nội dung gồm bài toán và dữ liệu, quy trình phương pháp, các quyết định lựa chọn mô hình, thiết kế chia dữ liệu, kết quả chính, các biểu đồ trực quan, hạn chế và kết luận. Hình và bảng trên slide phải có tiêu đề, đơn vị/định nghĩa chỉ số và chú thích dễ đọc; chỉ đưa các kết quả đã được kiểm tra và thống nhất với báo cáo.

**7.3. Chương trình nguồn.** Cung cấp mã nguồn để tái lập các bước đọc dữ liệu, EDA, tiền xử lý, PCA, totalVI, phân loại, phân cụm, hồi quy, đánh giá và tạo hình/bảng. Mã nguồn gồm notebook khám phá khi phù hợp, các module Python dùng chung, tệp cấu hình tham số/seed và tệp mô tả môi trường (`environment.yml` hoặc `requirements.txt`). Mỗi kịch bản phải chỉ rõ đầu vào, đầu ra dự kiến và lệnh chạy; tránh phụ thuộc vào đường dẫn tuyệt đối trên máy của một thành viên. Không đưa tệp dữ liệu vào kho mã nguồn.

**7.4. Tệp hướng dẫn dạng text.** Cung cấp `HUONG_DAN.txt` hoặc `README.md`, trong đó ghi: liên kết chính thức để tải dữ liệu; tên và vị trí tệp dữ liệu cần tải; cách tổ chức thư mục sau khi tải; cách tạo môi trường và cài thư viện; cách chạy từng kịch bản; tham số, seed và split tương ứng; nơi lưu kết quả; cách khắc phục các lỗi phổ biến; và thông tin phần cứng cần thiết. Hướng dẫn phải nêu rõ dữ liệu không được gửi kèm và người chấm cần tự tải dữ liệu từ nguồn được dẫn.

**7.5. Điều kiện bàn giao giữa kỳ và cuối kỳ (mốc kế hoạch nội bộ, xác nhận lại với giảng viên).** Đến hết ngày **14/12/2026**, cả bốn nhóm tài liệu trên phải tồn tại ở trạng thái có thể mở và kiểm tra: báo cáo giữa kỳ có đủ cấu trúc và phần kết quả thực nghiệm trên ít nhất hai mô hình đã nêu trong proposal; bản trình bày giữa kỳ; mã nguồn chạy được cho các thực nghiệm đã báo cáo; và tệp hướng dẫn tải/tổ chức dữ liệu, môi trường, lệnh chạy. Các nội dung chưa hoàn tất phải được đánh dấu rõ là đang thực hiện, không trình bày như kết quả đã có. Đến hết ngày **28/12/2026**, nộp phiên bản cuối đã rà soát, cập nhật đầy đủ kết quả theo phạm vi thực nghiệm, hoàn thiện trình bày, kiểm tra khả năng tái lập và loại bỏ toàn bộ dữ liệu khỏi gói bàn giao.

Về học máy, đề tài làm rõ quan hệ giữa biểu diễn, mô hình, mất cân bằng và dịch chuyển phân bố. Về tin sinh học, nhóm khảo sát khả năng tái tạo chú giải và đóng góp RNA/protein. Nhãn có thể được xây dựng từ chính các phép đo đầu vào; điểm cao chỉ phản ánh nhất quán với chú giải, không phải xác nhận sinh học độc lập hoặc phát hiện mới.

# 8  Kế hoạch thực hiện và phân công

## 8.1. Nguyên tắc phân công và trách nhiệm thành viên

Nhóm phân công theo thế mạnh hiện có, đồng thời bố trí nhiệm vụ phối hợp và kiểm tra chéo để mọi thành viên đều tham gia phần kỹ thuật, phân tích kết quả và hoàn thiện sản phẩm. Ước lượng khối lượng được tính theo giờ làm việc dự kiến, không chỉ theo số đầu việc; mục tiêu là khoảng 65–70 giờ/người (ước lượng ban đầu, chưa bao gồm thời gian máy chạy không giám sát) trong toàn bộ thời gian thực hiện đồ án. Số giờ là kế hoạch để cân bằng công việc, có thể điều chỉnh trong họp nhóm nhưng không chuyển toàn bộ phần khó cho một thành viên.

| Thành viên | Vai trò chính phù hợp hồ sơ năng lực | Đầu việc chịu trách nhiệm chính | Khối lượng dự kiến |
| --- | --- | --- | ---: |
| **Nguyễn Hoàng Đạt – Trưởng nhóm** | Thiết kế học máy, toán và đánh giá mô hình; phụ trách điều phối và chuẩn hóa quy trình thực nghiệm | Thiết kế split/validation, triển khai Logistic Regression và rà soát/tích hợp RBF SVM cùng Yến, phân tích overfitting, xây dựng teacher score và thí nghiệm hồi quy, kiểm tra tính đúng đắn của đánh giá | Khoảng 68 giờ |
| **Nguyễn Hải Yến** | Dữ liệu đơn bào và diễn giải tin sinh học; phụ trách kiểm tra dữ liệu và nhánh totalVI | Kiểm tra AnnData/counts/metadata, quy tắc chọn lớp và đặc trưng, tiền xử lý sinh học, huấn luyện/đánh giá totalVI và trực tiếp triển khai RBF SVM, phân tích DonorID/Site và diễn giải RNA–ADT | Khoảng 68 giờ |
| **Phan Thị Mai Trang** | Phân tích dữ liệu, triển khai trực quan hóa và quy trình tái lập; phụ trách nhánh PCA và phân cụm | Thống kê/biểu đồ EDA, chuẩn hóa và PCA, Scree Plot/EVR, trực quan hóa các cặp thành phần, K-Means và chỉ số cụm, triển khai GaussianNB, đóng gói hướng dẫn chạy | Khoảng 68 giờ |

**Phân bổ chi tiết và cân bằng khối lượng.** Đạt dự kiến dành 8 giờ thiết kế giao thức và rà soát thống kê; 16 giờ triển khai/tinh chỉnh mô hình Nhóm 2–3; 12 giờ đánh giá chiến lược chia và overfitting; 14 giờ cho teacher score và hồi quy; 18 giờ viết phần lý thuyết, phân tích kết quả, tích hợp mã và kiểm tra chéo. Yến dự kiến dành 12 giờ kiểm tra dữ liệu và metadata; 12 giờ tiền xử lý và giải thích đặc điểm RNA/ADT; 20 giờ cho totalVI, pilot và phân tích tái tạo; phân bổ thêm thời gian SVM từ phần phối hợp và rà soát; 8 giờ phân tích DonorID/Site; 16 giờ viết phần dữ liệu, tiền xử lý, totalVI và rà soát kết quả. Trang dự kiến dành 8 giờ thiết lập cấu trúc dự án và EDA; 14 giờ PCA/EVR; 10 giờ K-Means và đánh giá cụm; 10 giờ triển khai mô hình Nhóm 1; 10 giờ trực quan hóa/bảng kết quả; 16 giờ viết phần PCA, phân cụm, hướng dẫn chạy, slide và kiểm tra gói bàn giao. Các giờ này bao gồm phần việc chung được phân theo đầu ra; cả ba cùng tham gia họp, tích hợp và rà soát cuối.

**Nguyên tắc phối hợp và kiểm tra chéo.** Đạt rà soát tính đúng đắn toán học, thiết kế split, chống rò rỉ dữ liệu và chỉ số đánh giá; Yến rà soát cách hiểu dữ liệu đơn bào, nguồn counts, metadata, DonorID/Site và diễn giải sinh học; Trang rà soát tính đầy đủ của hình/bảng, tính nhất quán của cấu hình, hướng dẫn chạy và khả năng tái lập. Mỗi kết quả quan trọng phải có người thực hiện và ít nhất một người khác kiểm tra. Thành viên phụ trách không được tự ý thay đổi split, nhãn, seed hoặc quy tắc tiền xử lý sau khi đã khóa mà không ghi lại lý do và phiên bản.

Việc viết báo cáo và slide là trách nhiệm chung: Đạt soạn phần bài toán, lý thuyết mô hình phân loại, thiết kế đánh giá và hồi quy; Yến soạn phần dữ liệu, EDA sinh học, tiền xử lý và totalVI; Trang soạn phần PCA, K-Means, trực quan hóa và hướng dẫn tái lập. Mỗi thành viên phải đọc và góp ý toàn bộ báo cáo, cùng thuyết trình và trả lời câu hỏi về phần việc của mình.

## 8.2. Công nghệ và công cụ sử dụng

| Công nghệ/công cụ | Công dụng và cách sử dụng trong đồ án | Ưu điểm | Nhược điểm/lưu ý |
| --- | --- | --- | --- |
| **Python** | Ngôn ngữ chính cho EDA, tiền xử lý, PCA, totalVI, phân loại, K-Means, hồi quy và tạo hình. Viết các hàm dùng chung trong thư mục `src/`; notebook chỉ dùng để gọi hàm và trình bày kết quả. | Hệ sinh thái khoa học dữ liệu và học máy phong phú; dễ tái lập và kết hợp nhiều thư viện. | Khác biệt phiên bản thư viện có thể làm thay đổi API/kết quả; phải khóa phiên bản và seed, kiểm tra kiểu dữ liệu/sparse-dense. |
| **Miniforge/Conda hoặc Mamba** | Tạo môi trường riêng cho đồ án; quản lý Python và thư viện qua `environment.yml`. Mỗi thành viên tạo môi trường từ cùng tệp cấu hình; không cài thư viện tùy tiện vào môi trường hệ thống. | Hạn chế xung đột phiên bản; thuận tiện quản lý gói có phụ thuộc nhị phân và môi trường CPU/GPU. | Tốn dung lượng; giải dependency có thể chậm hoặc gặp xung đột nếu trộn nhiều kênh cài đặt. Nên thống nhất một kênh và chỉ cập nhật sau khi cả nhóm kiểm tra. |
| **Visual Studio Code (VS Code)** | IDE chính để chỉnh sửa `.py`, notebook, cấu hình, README và quản lý Git. Cài các extension Python, Jupyter và Pylance; chọn đúng Conda interpreter/kernel của dự án. Debug các hàm tiền xử lý và chạy từng notebook theo thứ tự. | Tích hợp editor, terminal, debugger, Git và notebook; phù hợp làm việc với cả mã nguồn và tài liệu. | Notebook lớn có thể nặng; cấu hình interpreter/kernel sai dễ khiến mỗi thành viên chạy môi trường khác nhau. Phải kiểm tra đường dẫn interpreter trước khi chạy. |
| **Jupyter Notebook / JupyterLab** | Dùng cho EDA, thử nghiệm nhỏ, biểu đồ và trình bày kết quả trung gian. Mỗi notebook cần có phần mô tả mục tiêu, đầu vào, cấu hình và kết quả; không dùng notebook làm nơi duy nhất chứa logic quan trọng. | Kết hợp mã, giải thích, bảng và biểu đồ; thuận tiện khám phá dữ liệu từng bước. | Dễ phát sinh trạng thái ẩn do chạy cell không theo thứ tự; notebook có output lớn khó quản lý phiên bản. Trước khi nộp cần Restart Kernel và Run All, xóa output nặng/nhạy cảm nếu không cần. |
| **Google Colab** | Môi trường dự phòng để chạy totalVI hoặc thực nghiệm cần GPU khi máy cá nhân thiếu tài nguyên. Đồng bộ mã nguồn qua GitHub hoặc Drive; dữ liệu được tải riêng vào runtime/Drive theo quyền truy cập; lưu checkpoint và log thường xuyên. | Không cần tự cấu hình GPU cục bộ; chia sẻ notebook nhanh; tiện thử nghiệm mô hình deep generative như totalVI. | Tài nguyên, GPU, thời lượng phiên và hạn mức thay đổi theo thời điểm, không được bảo đảm; runtime có thể ngắt và dữ liệu cục bộ runtime có thể mất. Vì vậy phải checkpoint, ghi log và không phụ thuộc Colab là nơi lưu duy nhất. |
| **Scanpy và AnnData** | Đọc/kiểm tra tệp `.h5ad`, truy cập `X`, `layers['counts']`, `obs`, `var`, `varm` và metadata; thực hiện các bước tiền xử lý RNA theo quy trình đã khóa. Yến phụ trách xác minh ý nghĩa trường; Trang hỗ trợ kiểm tra trực quan. | Phù hợp dữ liệu single-cell; giữ dữ liệu, metadata và chú giải trong cùng cấu trúc AnnData; hỗ trợ sparse matrix. | Cần hiểu rõ ý nghĩa `X` so với `counts`, trục tế bào/đặc trưng và feature type; thao tác chuyển dense toàn ma trận có thể gây tốn RAM. |
| **NumPy, SciPy, pandas, Matplotlib** | NumPy/SciPy xử lý mảng và sparse matrix; pandas tổng hợp metadata, bảng chéo và kết quả; Matplotlib vẽ phân bố, heatmap, Scree Plot, scatter plot và biểu đồ so sánh. | Các thư viện nền tảng, linh hoạt, dễ tích hợp với Scanpy và Scikit-learn. | Có thể tốn RAM nếu chuyển ma trận sparse thành dense; cần lấy mẫu có kiểm soát khi vẽ số lượng điểm rất lớn và ghi rõ số điểm được vẽ. |
| **scvi-tools, totalVI và PyTorch** | Yến xây dựng `AnnData` đầu vào, khai báo RNA/protein counts, thiết lập model, huấn luyện totalVI và lấy latent representation; thực hiện đánh giá tái tạo/NLL và phép hoán vị trên validation. PyTorch cung cấp backend tính toán và GPU nếu tương thích. | totalVI được thiết kế cho dữ liệu RNA–protein đơn bào và mô hình hóa hai phương thức trong một mô hình xác suất; có hướng dẫn và API chuyên biệt. | Huấn luyện tốn tài nguyên và cần kiểm soát phiên bản; khó diễn giải trực tiếp từng latent dimension; phải tránh dùng nhãn hoặc test để học biểu diễn. |
| **Scikit-learn** | Triển khai PCA, các mô hình phân loại Nhóm 1–3, K-Means, Ridge/RandomForestRegressor, split, cross-validation và metric. Dùng `Pipeline`/`ColumnTransformer` khi phù hợp để tránh fit preprocessing trên validation/test. | API nhất quán, nhiều thuật toán và chỉ số; thuận lợi cho so sánh baseline và lưới tham số nhỏ. | Không phải mọi estimator đều hỗ trợ sparse matrix hoặc xác suất; cần chọn biến thể đúng và ghi nhận khác biệt giữa `predict_proba`, `decision_function`. |
| **Git và GitHub (repository riêng tư)** | Lưu mã nguồn, issue, checklist, lịch sử thay đổi và bản phát hành. Mỗi thành viên làm việc trên branch riêng; commit theo nhiệm vụ; mở pull request để người khác rà soát trước khi merge. Dùng `.gitignore` để loại `.h5ad`, dữ liệu, checkpoint, cache và file dung lượng lớn. | Theo dõi được ai thay đổi gì, khôi phục phiên bản, cộng tác và rà soát mã; hỗ trợ quản lý tiến độ bằng Issues/Projects. | Cần thống nhất quy tắc branch/commit; không commit dữ liệu hoặc thông tin cá nhân; xử lý merge conflict cần kỷ luật. Repository nên để private trong thời gian làm đồ án. |
| **Google Drive hoặc OneDrive** | Lưu tệp dữ liệu do thành viên tải riêng (không đưa vào gói nộp), bản dự phòng, biên bản và tài liệu cộng tác. Chỉ chia sẻ với thành viên cần truy cập; không dùng Drive thay cho Git để quản lý phiên bản mã nguồn. | Đồng bộ và chia sẻ tệp lớn thuận tiện; có thể dùng chung khi Colab đọc dữ liệu. | Quyền truy cập và đồng bộ có thể sai lệch; dễ tạo nhiều bản trùng. Cần chỉ định một bản chính, không đưa dữ liệu vào liên kết công khai. |
| **Word và PowerPoint; LaTeX tùy chọn** | Báo cáo dùng Word xuất PDF, slide dùng PowerPoint xuất PDF. Chỉ chuyển báo cáo sang LaTeX nếu cả nhóm thống nhất và vẫn bảo đảm định dạng; không duy trì đồng thời hai bản nguồn. | Thuận tiện cộng tác và bàn giao. | Kiểm tra font Times New Roman 13, căn đều, giãn dòng 1,3–1,5 và bố cục PDF. |
| **YAML, CSV và TXT/Markdown** | YAML lưu cấu hình thí nghiệm (seed, split, model, số chiều, tham số); CSV lưu bảng metric và kết quả gọn; TXT/Markdown lưu README, data guide và hướng dẫn chạy. Không dùng các tệp này để lưu dữ liệu tế bào nhạy cảm hoặc bản sao ma trận. | Dễ đọc, dễ so sánh cấu hình và tự động hóa; thuận tiện cho người chấm tái lập. | Cần ghi rõ đơn vị, tên trường và phiên bản schema; không sửa tay kết quả mà không ghi lại nguồn tạo. |

**Quy tắc triển khai công nghệ.** Nhóm dùng VS Code + Conda/Mamba làm môi trường phát triển mặc định; Jupyter dùng cho khám phá và báo cáo thực nghiệm; Colab là phương án tăng tốc có điều kiện, không phải môi trường duy nhất. Cấu hình môi trường phải được thử trên ít nhất một máy thành viên trước khi mở rộng thực nghiệm. Tên thư viện và phiên bản đã cài được lưu trong `environment.yml` hoặc `requirements.txt`; mỗi lần thay đổi phải cập nhật cùng kết quả kiểm tra. Đối với totalVI, phải thử một lần chạy nhỏ trên subset trước khi chạy cấu hình đầy đủ; ghi rõ CPU/GPU, RAM, thời gian và checkpoint. Hướng dẫn sử dụng VS Code/Jupyter, Colab, scvi-tools, Git và định dạng báo cáo tham khảo tài liệu chính thức [11]–[17].

## 8.3. Cấu trúc thư mục và quy tắc quản lý dự án

Nhóm thống nhất cấu trúc thư mục ở mức mã nguồn và kết quả như sau; dữ liệu gốc và dữ liệu trung gian được lưu bên ngoài repository:

```text
bone-marrow-ml-project/
├── README.md
├── HUONG_DAN.txt
├── environment.yml
├── requirements.txt                 # nếu cần cho môi trường pip
├── .gitignore
├── configs/
│   ├── data.yaml
│   ├── splits.yaml
│   ├── pca.yaml
│   ├── totalvi.yaml
│   ├── classification.yaml
│   └── regression.yaml
├── notebooks/
│   ├── 01_data_audit_eda.ipynb
│   ├── 02_preprocessing.ipynb
│   ├── 03_pca.ipynb
│   ├── 04_totalvi.ipynb
│   ├── 05_classification.ipynb
│   ├── 06_kmeans.ipynb
│   └── 07_regression.ipynb
├── src/
│   ├── data/
│   ├── preprocessing/
│   ├── reduction/
│   ├── models/
│   ├── clustering/
│   ├── evaluation/
│   └── visualization/
├── scripts/
│   ├── run_eda.py
│   ├── run_classification.py
│   ├── run_clustering.py
│   └── run_regression.py
├── results/
│   ├── tables/
│   ├── figures/
│   └── logs/
├── report/
│   ├── report.tex
│   └── report.pdf
└── presentation/
    ├── presentation.tex
    └── presentation.pdf
```

Đường dẫn dữ liệu được khai báo trong `configs/data.yaml` hoặc biến môi trường cục bộ, không ghi cố định đường dẫn máy cá nhân vào mã nguồn. Thư mục dữ liệu thực tế có thể đặt ngoài repository, ví dụ `data/raw/` và `data/processed/`, nhưng phải được `.gitignore` loại khỏi Git. Mỗi thí nghiệm ghi mã cấu hình, seed, phiên bản thư viện, thời gian chạy và split; tên file kết quả cần thể hiện phương thức, mô hình, chiến lược chia và seed. Không ghi đè kết quả cũ; dùng thư mục hoặc tên file có mã phiên bản.

Quy tắc làm việc: (i) cập nhật issue/checklist trước khi nhận nhiệm vụ; (ii) tạo branch theo dạng `feature/ten-nhiem-vu`; (iii) commit với nội dung mô tả rõ; (iv) mở pull request và nhờ một thành viên khác kiểm tra; (v) chỉ merge sau khi chạy được kiểm tra tối thiểu; (vi) trước mỗi mốc nộp tạo tag/commit cố định. Mỗi notebook phải chạy từ đầu đến cuối trong môi trường đã khai báo; phần xử lý lặp lại hoặc dùng trong nhiều kịch bản phải chuyển vào `src/` hoặc `scripts/`.

## 8.4. Tiến độ, checklist và hai mốc nộp báo cáo

Các mốc dưới đây được tính theo năm 2026. **14/12/2026 là hạn hoàn thiện bộ sản phẩm giữa kỳ; 28/12/2026 là hạn nộp bộ sản phẩm cuối kỳ.** Không đặt thêm deadline nội bộ trong kế hoạch này. Mỗi nhiệm vụ vẫn có mục tiêu, hướng dẫn thực hiện, người chịu trách nhiệm và sản phẩm đầu ra; nhóm chủ động phối hợp để bảo đảm hai mốc nộp chính.

### Giai đoạn 0 – Khởi động, khóa giao thức và môi trường

**Mục tiêu:** thống nhất cách làm, repository, môi trường, dữ liệu và quy ước thí nghiệm trước khi chạy mô hình.

- [ ] **Đạt:** lập danh sách thí nghiệm, quy ước train/validation/test, seed, chỉ số chính và quy tắc không dùng test để chọn mô hình; tạo GitHub repository riêng tư, Issues/Projects và lịch họp. Đầu ra: `project_protocol.md` và bảng nhiệm vụ.
- [ ] **Yến:** xác nhận nguồn dữ liệu, tệp `.h5ad`, cấu trúc AnnData, vị trí `X`, `layers['counts']`, `obs`, `var` và ý nghĩa GEX/ADT; lập ghi chú những điểm chưa chắc chắn cần xác minh. Đầu ra: `data_audit_notes.md`.
- [ ] **Trang:** tạo cấu trúc thư mục, `.gitignore`, notebook template, `environment.yml` khởi tạo và hướng dẫn tạo môi trường; thử chạy Python/Jupyter/Scanpy/Scikit-learn trên dữ liệu mẫu nhỏ. Đầu ra: repository có cấu trúc và môi trường ban đầu.
- [ ] **Cả nhóm:** xác nhận phân công, cách đặt tên file, lịch cập nhật và thống nhất không tải dữ liệu lên repository hoặc gói nộp.

### Giai đoạn 1 – Kiểm tra dữ liệu, EDA và tiền xử lý ban đầu

**Mục tiêu:** xác nhận dữ liệu có thể đọc, tạo báo cáo thống kê và khóa pipeline tiền xử lý tương ứng cho PCA và totalVI, đồng thời bảo đảm cùng quy tắc chọn đặc trưng được dùng cho mọi mô hình downstream.

- [ ] **Yến:** hoàn tất audit counts/metadata, kiểm tra giá trị thiếu/không hữu hạn, mapping feature type, DonorID/Site/cell_type; mô tả nguồn và giới hạn sinh học. Hướng dẫn: không suy diễn phép biến đổi của `X` khi chưa xác minh; phân biệt counts với giá trị đã xử lý. Đầu ra: bảng data dictionary và ghi chú chất lượng dữ liệu.
- [ ] **Yến:** đề xuất pipeline RNA/ADT cho PCA và đầu vào counts cho totalVI; xác nhận phạm vi 33 lớp khám phá đã khóa theo Mục 4; gene HVG và các thống kê tiền xử lý chỉ được học trên train. Đầu ra: `preprocessing_spec.md`.
- [ ] **Đạt:** rà soát thống kê cần báo cáo, thiết kế split random/Donor, chỉ số phân loại và cách ghi nhận generalization gap; kiểm tra không có rò rỉ thông tin. Đầu ra: `evaluation_protocol.md`.
- [ ] **Trang:** tạo bảng/biểu đồ thống kê từng đặc trưng và tổng thể theo RNA/ADT, phân bố lớp, DonorID, Site, bảng chéo và độ thưa; ghi rõ số mẫu và trục. Đầu ra: notebook EDA và bộ hình/bảng phiên bản 1.
- [ ] **Cả nhóm:** họp khóa phạm vi lớp, feature, split thử nghiệm, seed và pipeline; mọi thay đổi phải được ghi thành issue/commit.

### Giai đoạn 2 – Pipeline cơ sở, PCA và hai mô hình phân loại đầu tiên

**Mục tiêu:** có baseline chạy được, bắt đầu PCA/totalVI và tạo kết quả thực nghiệm đầu tiên cho báo cáo giữa kỳ.

- [ ] **Đạt:** triển khai Logistic Regression và phối hợp Trang chạy GaussianNB làm hai baseline giữa kỳ; lưu train/validation metrics, confusion matrix, thời gian, cấu hình và seed.
- [ ] **Đạt và Yến:** xây dựng RBF SVM và quy tắc lấy mẫu dùng chung nếu vượt ngân sách; Yến trực tiếp triển khai, giải thích và đánh giá SVM, Đạt rà soát tuning và tích hợp pipeline.
- [ ] **Yến:** hoàn thiện tiền xử lý counts cho totalVI, kiểm tra RNA/protein và covariate; chạy pilot `n_latent=30` trên subset train, kiểm tra hội tụ và suy luận validation bằng encoder cố định. Chưa yêu cầu huấn luyện 711 chiều ở giai đoạn này. Đầu ra: notebook pilot, log thời gian/RAM/GPU và kiểm tra đầu vào.
- [ ] **Trang:** xây dựng PCA pipeline, thống kê điểm chiếu, EVR, phương sai tích lũy và biểu đồ Scree Plot trên train; kiểm tra áp dụng transform cho validation. Đầu ra: notebook PCA và bộ hình EVR phiên bản 1.
- [ ] **Trang:** chạy thử GaussianNB trên dữ liệu nguyên bản; tích hợp vào interface đánh giá chung. Đầu ra: baseline Nhóm 1 và ghi nhận chi phí.
- [ ] **Cả nhóm:** soát kết quả của ít nhất hai mô hình đã chạy, xác nhận kết quả không phải chỉ số trên train; chọn kết quả có thể đưa vào báo cáo giữa kỳ.

### Giai đoạn 3 – Hoàn thiện nhánh giảm chiều, trực quan hóa và K-Means

**Mục tiêu:** tạo kết quả sơ bộ PCA/totalVI, chọn thành phần quan trọng, phân cụm và đánh giá cấu trúc.

- [ ] **Yến:** chạy totalVI trên cấu hình chính đã thống nhất; lấy latent representation; đánh giá tái tạo RNA/ADT và NLL validation; thực hiện hoán vị lần lượt các chiều latent, tổng hợp ΔNLL theo chiều và theo phương thức. Nếu cấu hình đầy đủ vượt tài nguyên, báo cáo rõ cấu hình chạy được, giới hạn và kế hoạch hoàn thiện, không thay thế kết quả mà không ghi chú.
- [ ] **Đạt:** kiểm tra quy trình totalVI không dùng cell_type để học latent, kiểm tra phép tính NLL/ΔNLL và split; đề xuất cách so sánh công bằng với PCA, đọc kết quả baseline và cập nhật phân tích overfitting sơ bộ.
- [ ] **Trang:** hoàn thiện biểu đồ EVR các thành phần PCA đã giữ; chọn PC1–PC6; tạo 15 scatter plot các cặp PC và các phiên bản tô màu cell_type/DonorID/Site theo quy tắc lấy mẫu chung. Đầu ra: bộ hình PCA và bảng EVR.
- [ ] **Trang:** triển khai K-Means trên các biểu diễn đã sẵn sàng; tạo các bảng inertia, Silhouette, Davies–Bouldin, Calinski–Harabasz, ARI/NMI và purity/entropy; tạo hình phân biệt cluster và nhãn. Đầu ra: notebook K-Means và bộ hình/bảng.
- [ ] **Yến:** cung cấp bảng xếp hạng toàn bộ chiều latent theo ΔNLL, chọn sáu chiều và tạo 15 scatter plot các cặp; ghi rõ seed và số điểm được lấy mẫu. Trang hỗ trợ chuẩn hóa kiểu đồ thị/legend để so sánh với PCA.
- [ ] **Cả nhóm:** thống nhất những kết quả nào đã đủ độ tin cậy để đưa vào bản giữa kỳ; ghi rõ các kết quả còn thiếu.

### Giai đoạn 4 – Hoàn thiện và nộp bộ sản phẩm giữa kỳ

**Mục tiêu:** theo mốc nội bộ 14/12, hoàn thành tiền xử lý, hai phương pháp giảm chiều và trực quan hóa theo phương án được giảng viên chấp nhận, ít nhất hai baseline phân loại và đủ bốn nhóm tài liệu. Xác nhận lại ngày nộp với giảng viên.

- [ ] **Đạt:** hoàn thiện phần giới thiệu bài toán, lý thuyết các mô hình đã chạy, giao thức đánh giá, bảng kết quả baseline và nhận xét sơ bộ; kiểm tra tính nhất quán của chỉ số và log. Đầu ra: phần báo cáo do Đạt phụ trách.
- [ ] **Yến:** hoàn thiện phần mô tả dữ liệu, EDA sinh học, tiền xử lý, totalVI và diễn giải kết quả/giới hạn đã có; kiểm tra các mô tả counts, RNA/ADT và DonorID/Site. Đầu ra: phần báo cáo do Yến phụ trách.
- [ ] **Trang:** hoàn thiện hình PCA/EVR, trực quan hóa thành phần, K-Means và các bảng/hình; viết hướng dẫn tạo môi trường, vị trí đặt dữ liệu, cấu trúc thư mục và cách chạy các kịch bản đã hoàn thành. Đầu ra: phần báo cáo do Trang phụ trách và `HUONG_DAN.txt` phiên bản giữa kỳ.
- [ ] **Đạt:** tích hợp mã nguồn các mô hình đã chạy, config, seed và script/notebook; thêm README về cách tái chạy các kết quả tối thiểu hai mô hình.
- [ ] **Yến:** kiểm tra mã nguồn dữ liệu/totalVI có thể chạy theo hướng dẫn, không chứa dữ liệu; xác minh liên kết nguồn và quy tắc tải dữ liệu.
- [ ] **Trang:** tích hợp notebook/hình/bảng, kiểm tra trình tự chạy, tạo bản trình bày giữa kỳ và xuất PDF; rà soát không có dữ liệu hoặc checkpoint trong gói.
- [ ] **Cả nhóm:** ghép báo cáo đầy đủ các phần, kiểm tra độ dài/định dạng; slide phải tương thích với báo cáo; mọi kết quả có nguồn sinh ra và cấu hình.
- [ ] **Cả nhóm:** chạy thử gói bàn giao trên môi trường sạch hoặc tài khoản/máy thành viên khác; sửa lỗi, khóa phiên bản và tạo bản sao lưu.
- [ ] **Cả nhóm:** nộp bộ giữa kỳ gồm báo cáo, trình bày, chương trình nguồn và tệp hướng dẫn. Báo cáo phải có kết quả của ít nhất hai mô hình trong proposal; nếu một kết quả đang chạy dở, phải ghi đúng trạng thái và không sử dụng số liệu chưa kiểm tra.

### Giai đoạn 5 – Hoàn thiện thực nghiệm phân loại và đánh giá chiến lược chia

**Mục tiêu:** hoàn thiện GaussianNB, Logistic Regression và RBF SVM; chạy các mô hình đã chọn trên dữ liệu nguyên bản, PCA và totalVI; so sánh random và Donor, xác định dấu hiệu overfitting.

- [ ] **Đạt:** khóa mô hình Logistic Regression và RBF SVM; chạy đủ các biểu diễn nguyên bản/PCA/totalVI và các tỷ lệ random 4:1, 7:3, 6:4; lưu train/validation/test metrics và learning curve.
- [ ] **Trang:** hoàn thiện GaussianNB và chạy trên ba biểu diễn; thống nhất cách ghi nhận thời gian, bộ nhớ và kết quả với pipeline của Đạt; hoàn thiện bảng so sánh mô hình.
- [ ] **Yến:** hoàn thiện biểu diễn totalVI cho các split/fold cần thiết; kiểm tra ánh xạ validation/test và không đưa Donor test vào fit; tổng hợp khác biệt DonorID/Site và các giới hạn về batch.
- [ ] **Đạt:** phân tích generalization gap và learning curve cho từng mô hình/biểu diễn/chiến lược; so sánh random với split Donor và phân biệt overfitting với distribution shift.
- [ ] **Cả nhóm:** họp chốt bảng kết quả phân loại chính, xác nhận đã có ít nhất một mô hình cho mỗi nhóm; ghi lại cấu hình cuối và danh sách kết quả sẽ đưa vào báo cáo.

### Giai đoạn 6 – Thí nghiệm chuyển score thành hồi quy

**Mục tiêu:** xây dựng một biến mục tiêu score tham chiếu từ Softmax–Logistic hoặc SVM; huấn luyện tối thiểu hai mô hình hồi quy trên dữ liệu nguyên bản, PCA 1/3 chiều và totalVI 1/3 chiều với cả hai chiến lược chia.

- [ ] **Đạt:** chọn Logistic Regression làm teacher và lớp đích theo số mẫu train, khóa trước khi xem điểm test; tạo score train bằng out-of-fold prediction, score validation/test bằng teacher chỉ fit trên train; khóa một biến mục tiêu chung. Cài đặt ít nhất hai mô hình hồi quy, dự kiến Ridge và RandomForestRegressor; lưu cấu hình và pipeline.
- [ ] **Yến:** chạy pilot riêng 711 chiều để kiểm tra khả thi trước, sau đó tạo biểu diễn totalVI 711 chiều cho hồi quy theo giao thức đã được giảng viên xác nhận; kiểm tra tài nguyên/hội tụ; cung cấp biểu diễn cho hồi quy và ghi lại thời gian/RAM/GPU.
- [ ] **Trang:** tạo PCA có số chiều bằng một phần ba số đặc trưng, kiểm tra số chiều thực tế và thống kê EVR tích lũy; chuẩn bị bảng/biểu đồ so sánh ba dạng đầu vào.
- [ ] **Đạt:** chạy các hồi quy trên đầu vào nguyên bản, PCA 1/3 và totalVI 1/3 theo split random 4:1, 7:3, 6:4 và split Donor; báo cáo MAE, RMSE, R², Pearson/Spearman.
- [ ] **Cả nhóm:** kiểm tra mục tiêu score thống nhất giữa các biểu diễn; thảo luận nguyên nhân chênh lệch và xác nhận không dùng score test để chọn teacher/hyperparameter.

### Giai đoạn 7 – Tổng hợp, kiểm tra tái lập và nộp cuối kỳ

**Mục tiêu:** khóa kết quả, hoàn thiện bốn nhóm sản phẩm và kiểm tra định dạng theo mốc nội bộ 28/12; xác nhận lại hạn nộp chính thức.

- [ ] **Đạt:** hoàn thiện phần phân loại, chia dữ liệu, overfitting, hồi quy và thảo luận định lượng; rà soát các bảng metric và kết luận không vượt quá bằng chứng.
- [ ] **Yến:** hoàn thiện phần dữ liệu, totalVI, phân tích ảnh hưởng nguồn mẫu và giới hạn sinh học; rà soát tính chính xác của diễn giải RNA/ADT.
- [ ] **Trang:** hoàn thiện hình/bảng PCA, K-Means, hồi quy và so sánh; kiểm tra caption, legend, màu/hình dạng và độ phân giải; cập nhật hướng dẫn chạy toàn bộ kịch bản.
- [ ] **Đạt:** tích hợp mã nguồn, cấu hình và kết quả; chạy kiểm tra các script phân loại/hồi quy trong môi trường đã khóa; kiểm tra Git history và loại bỏ file dữ liệu/checkpoint.
- [ ] **Yến:** rà soát hướng dẫn tải dữ liệu, metadata, tiền xử lý, totalVI và môi trường; xác nhận người khác có thể thực hiện các bước theo hướng dẫn mà không cần dữ liệu đính kèm.
- [ ] **Trang:** hoàn thiện báo cáo Word theo Times New Roman 13, căn đều, giãn dòng 1,3–1,5; cập nhật mục lục, số trang, danh mục hình/bảng; xuất PDF và kiểm tra lỗi bố cục. Hoàn thiện PowerPoint và PDF.
- [ ] **Cả nhóm:** đọc chéo toàn bộ báo cáo, diễn tập thuyết trình, kiểm tra bốn nhóm sản phẩm, đường dẫn, lệnh chạy, seed và kết quả; tạo tag/commit phát hành và bản sao lưu cuối.
- [ ] **Cả nhóm:** nộp báo cáo, bản trình bày, chương trình nguồn và tệp hướng dẫn. Không đính kèm dữ liệu, checkpoint hoặc thư mục cache.

**Điều kiện hoàn thành từng mốc.** Một nhiệm vụ chỉ được đánh dấu hoàn thành khi có tệp đầu ra hoặc commit tương ứng, người phụ trách đã tự chạy/kiểm tra và ít nhất một thành viên khác đã rà soát. Nếu một nhiệm vụ chưa hoàn thành trước mốc nộp tương ứng, người phụ trách phải nêu rõ nguyên nhân, tác động đến các nhiệm vụ phụ thuộc và phương án xử lý; không âm thầm bỏ nhiệm vụ hoặc sửa phạm vi thực nghiệm.

# 9  Khó khăn và phương án xử lý

| **Khó khăn**                    | **Phương án xử lý**                                                                 |
| ------------------------------- | ----------------------------------------------------------------------------------- |
| Nhiều chiều, dữ liệu thưa       | Giữ sparse khi phù hợp, chọn HVG, PCA/totalVI theo split; cache biểu diễn và kết quả |
| Mất cân bằng lớp                | Macro-F1, recall và số mẫu từng lớp; thử trọng số lớp cho mô hình hỗ trợ             |
| Batch và donor/site trộn lẫn    | Phân tích bảng chéo, đánh giá theo donor, giới hạn diễn giải                         |
| Tuyển chọn 33 lớp               | Công bố lớp bị loại, giữ dữ liệu 45 lớp; không suy rộng ra mọi loại tế bào            |
| Chi phí tính toán của totalVI   | Mini-batch, cố định cấu hình/seed, theo dõi GPU/RAM, ghi nhận thời gian và hội tụ    |
| Chọn sáu chiều totalVI          | Xếp hạng bằng mức tăng NLL do hoán vị; lặp seed và công bố hạn chế do latent tương quan |
| Quá khớp và dịch chuyển donor   | So sánh train–validation/test, learning curve và GroupKFold; phân biệt gap với batch shift |
| Chuyển score sang hồi quy       | Tạo score train bằng out-of-fold prediction; cố định một teacher và cùng target cho mọi biểu diễn |
| Chú giải và khái quát hóa       | Không xem nhãn là xác nhận độc lập; bổ sung nhiều donor đánh giá                    |

Phạm vi cốt lõi phù hợp ba sinh viên nhưng totalVI và thí nghiệm hồi quy có thể làm tăng đáng kể chi phí tính toán; nhóm phải khóa cấu hình và giới hạn tài nguyên trước khi chạy. Hiệu chỉnh batch nâng cao chỉ bổ sung khi có cách áp dụng hợp lệ cho donor mới mà không học từ tập kiểm tra. Trước huấn luyện phải chốt lịch sử xử lý X, đầu vào counts cho totalVI, công thức CLR của nhánh PCA, danh sách lớp, split, quy tắc xếp hạng latent, lưới tham số, teacher tạo score hồi quy và giới hạn tài nguyên.



# 10  Tài liệu tham khảo

[1] Luecken, M. D., và cộng sự (2021). A sandbox for prediction and integration of DNA, RNA, and proteins in single cells. NeurIPS Datasets and Benchmarks.

https\://datasets-benchmarks-proceedings.neurips.cc/paper_files/paper/2021/hash/158f3069a435b314a80bdcb024f8e422-Abstract-round2.html

[2] NCBI Gene Expression Omnibus. Hồ sơ GSE194122.

https\://www\.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE194122

[3] OpenProblems. Danh mục dữ liệu và notebook NeurIPS 2021.

https\://openproblems.netlify.app/datasets/\
https\://github.com/openproblems-bio/neurips2021-notebooks

[4] Stoeckius, M., và cộng sự (2017). Simultaneous epitope and transcriptome measurement in single cells. Nature Methods, 14, 865–868.

https\://doi.org/10.1038/nmeth.4380

[5] Scanpy. Tài liệu chuẩn hóa tổng số đếm và lựa chọn gene biến thiên cao.

https\://scanpy.readthedocs.io/en/stable/generated/scanpy.pp.normalize_total.html\
https\://scanpy.readthedocs.io/en/stable/generated/scanpy.pp.highly_variable_genes.html

[6] Scikit-learn. Principal Component Analysis (PCA).

https\://scikit-learn.org/stable/modules/generated/sklearn.decomposition.PCA.html

[7] Scikit-learn. Nearest Neighbors, Decision Trees, Naïve Bayes, Logistic Regression, Multi-layer Perceptron, Support Vector Machines và các mô hình hồi quy.

https\://scikit-learn.org/stable/modules/neighbors.html\
https\://scikit-learn.org/stable/modules/tree.html\
https\://scikit-learn.org/stable/modules/naive_bayes.html\
https\://scikit-learn.org/stable/modules/linear_model.html\
https\://scikit-learn.org/stable/modules/neural_networks_supervised.html\
https\://scikit-learn.org/stable/modules/svm.html\
https\://scikit-learn.org/stable/modules/ensemble.html

[8] Scikit-learn. Cross-validation: evaluating estimator performance.

https\://scikit-learn.org/stable/modules/cross_validation.html

[9] Gayoso, A., Steier, Z., Lopez, R., và cộng sự (2021). Joint probabilistic modeling of single-cell multi-omic data with totalVI. Nature Methods, 18, 272–282.

https\://doi.org/10.1038/s41592-020-01050-x

[10] scvi-tools. Documentation: totalVI model, dimensionality reduction and latent representation.

https\://docs.scvi-tools.org/en/latest/user_guide/models/totalvi.html\
https\://docs.scvi-tools.org/en/latest/api/reference/scvi.model.TOTALVI.html

[11] Visual Studio Code. Jupyter Notebooks in VS Code.

https://code.visualstudio.com/docs/datascience/jupyter-notebooks

[12] Google Colaboratory. Frequently Asked Questions.

https://research.google.com/colaboratory/faq.html

[13] scvi-tools. Documentation and totalVI user guide.

https://docs.scvi-tools.org/en/stable/\
https://docs.scvi-tools.org/en/stable/user_guide/models/totalvi.html

[14] Scanpy. Usage principles.

https://scanpy.readthedocs.io/en/stable/usage-principles.html

[15] GitHub Docs. About Git; Planning and tracking work for your team or project.

https://docs.github.com/en/get-started/using-git/about-git\
https://docs.github.com/en/issues/tracking-your-work-with-issues/learning-about-issues/planning-and-tracking-work-for-your-team-or-project

[16] Microsoft Support. Change the line and paragraph spacing in Word; Align text left or right, center text, or justify text on a page.

https://support.microsoft.com/en-us/word/change-the-line-spacing-in-word\
https://support.microsoft.com/en-us/word/align-text-left-or-right-center-text-or-justify-text-on-a-page

[17] Google Docs Editors Help. Work with Microsoft Office files.

https://support.google.com/docs/answer/9406611
