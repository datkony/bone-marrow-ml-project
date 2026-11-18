# Hướng Dẫn Khởi Tạo Môi Trường Làm Việc (Environment Setup Guide)

Tài liệu này hướng dẫn chi tiết các bước thiết lập môi trường lập trình chuẩn cho dự án **Bone Marrow Single-Cell ML** bằng Conda / Mamba. Mọi thành viên trong nhóm cần thực hiện theo các bước sau để đảm bảo tính đồng nhất về phiên bản thư viện và tránh xung đột khi chạy mã nguồn.

---

## 1. Yêu Cầu Tiên Quyết
* Đã cài đặt một trong các trình quản lý môi trường:
  * **Miniforge** (Khuyến nghị vì tích hợp sẵn `conda-forge` và `mamba` cực nhanh): [Tải Miniforge](https://github.com/conda-forge/miniforge)
  * Hoặc **Miniconda** / **Anaconda**.
* Trình soạn thảo **Visual Studio Code (VS Code)** đã cài các extension:
  * `Python` (Microsoft)
  * `Jupyter` (Microsoft)
  * `Pylance` (Microsoft)
* Git đã được cài đặt và cấu hình SSH/Personal Access Token.

---

## 2. Các Bước Khởi Tạo Môi Trường

Mở **Terminal** (PowerShell hoặc Git Bash trên Windows; Terminal trên macOS/Linux) tại thư mục gốc của dự án (`bone-marrow-ml-project/`).

### Bước 2.1: Tạo môi trường từ tệp `environment.yml`
Sử dụng lệnh sau để tải và cài đặt toàn bộ gói thư viện đã được cấu hình sẵn:

```bash
# Sử dụng mamba (khuyến nghị, nhanh hơn):
mamba env create -f environment.yml

# Hoặc sử dụng conda tiêu chuẩn:
conda env create -f environment.yml
```

> **Lưu ý:** Quá trình cài đặt có thể mất từ 3–8 phút tùy thuộc vào tốc độ mạng và cấu hình máy.

---

### Bước 2.2: Kích hoạt môi trường
Sau khi cài đặt hoàn tất, kích hoạt môi trường làm việc:

```bash
conda activate bone-marrow-ml
```

Khi kích hoạt thành công, đầu dòng lệnh của bạn sẽ hiển thị tiền tố `(bone-marrow-ml)`.

---

### Bước 2.3: Đăng ký Kernel với Jupyter & VS Code
Để các tệp Notebook trong thư mục `notebooks/` có thể nhận diện và sử dụng đúng môi trường, hãy đăng ký kernel vào hệ thống:

```bash
python -m ipykernel install --user --name bone-marrow-ml --display-name "Python 3.10 (bone-marrow-ml)"
```

---

## 3. Kiểm Tra Cài Đặt (Smoke Test)

Chạy kịch bản kiểm tra nhanh một dòng sau trên Terminal để xác nhận các thư viện cốt lõi đã sẵn sàng:

```bash
python -c "
import scanpy as sc
import scvi
import sklearn
import torch
import pandas as pd
import numpy as np

print('=== KIỂM TRA MÔI TRƯỜNG THÀNH CÔNG ===')
print(f'- Scanpy: {sc.__version__}')
print(f'- scvi-tools: {scvi.__version__}')
print(f'- Scikit-learn: {sklearn.__version__}')
print(f'- PyTorch: {torch.__version__} (CUDA available: {torch.cuda.is_available()})')
print(f'- NumPy: {np.__version__}')
print(f'- Pandas: {pd.__version__}')
"
```

---

## 4. Thiết Lập Trên Visual Studio Code

1. Mở thư mục dự án `bone-marrow-ml-project` trong VS Code.
2. **Chọn Python Interpreter:**
   * Nhấn tổ hợp phím `Ctrl + Shift + P` (hoặc `Cmd + Shift + P` trên macOS).
   * Gõ `Python: Select Interpreter`.
   * Chọn môi trường `bone-marrow-ml` (đường dẫn thường dạng `.../envs/bone-marrow-ml/python.exe`).
3. **Chọn Kernel cho Jupyter Notebook:**
   * Mở một notebook bất kỳ trong `notebooks/`.
   * Ở góc trên cùng bên phải của giao diện notebook, bấm vào nút **Select Kernel**.
   * Chọn **Jupyter Kernel...** -> chọn **Python 3.10 (bone-marrow-ml)**.

---

## 5. Hỗ Trợ GPU (Tùy Chọn Cho Huấn Luyện totalVI)
Mặc định `torch` được cài đặt hỗ trợ tính toán CPU/GPU tự động.
* Nếu máy bạn có card đồ họa rời NVIDIA và muốn tăng tốc GPU cục bộ:
  ```bash
  pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118 --force-reinstall
  ```
* Nếu máy không có GPU rời, việc huấn luyện mô hình phức tạp `totalVI` sẽ được chạy trên **Google Colab** như đã đề ra trong kế hoạch thực hiện.

---

## 6. Xử Lý Lỗi Thường Gặp (Troubleshooting)

| Vấn đề | Nguyên nhân | Cách khắc phục |
| :--- | :--- | :--- |
| **Solver chạy lâu / treo khi giải dependency** | Conda solver cũ chạy chậm | Sử dụng `mamba` hoặc cập nhật conda: `conda update -n base conda -c conda-forge` |
| **Không tìm thấy kernel trong VS Code** | Chưa đăng ký ipykernel | Chạy lại bước 2.3 và khởi động lại (Reload Window) VS Code (`Ctrl + Shift + P` -> `Developer: Reload Window`). |
| **Lỗi `ModuleNotFoundError` dù đã cài** | Chạy nhầm Python của môi trường gốc (base) | Đảm bảo terminal đã được kích hoạt `conda activate bone-marrow-ml`. |
| **Xung đột Numba / ABI NumPy** | Phiên bản NumPy >= 2.0 | Tệp `environment.yml` đã chặn `numpy<2.0.0`. Nếu lỡ cài sai, gõ: `pip install "numpy<2.0.0" --force-reinstall`. |