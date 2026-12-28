# Hướng dẫn chạy 12 notebook phân loại trên Kaggle

Mục tiêu: chạy đúng phân công 12 notebook, **tuần tự** để mọi kết quả được lưu ngay sau khi mỗi tập hoàn tất.

## Chuẩn bị chung (làm một lần trước khi chạy notebook)

1. Tạo dataset Kaggle có tên **`bone-marrow-data`** (chủ sở hữu `datkony`, đường dẫn `/kaggle/input/datasets/datkony/bone-marrow-data`)
   từ `bone-marrow-data.zip` trong repo, **giữ nguyên cấu trúc**:
   - `data/raw/GSE194122_openproblems_neurips2021_cite_BMMC_processed.h5ad`
   - `results/splits/tables/assignments.csv`
   - `results/reduction/...` (đầy đủ checkpoint của `preprocessing`, `pca`, `totalvi`, `totalvi_eval`, gồm `results/reduction/totalvi/selected.json` và `embeddings/d16.npz`, `d32.npz`, `d64.npz`)
   - Khuyến nghị **bổ sung `src/`, `configs/`, `docs/`** từ nhánh `Hoàng-Đạt` vào cùng dataset để notebook chạy hoàn toàn offline. Nếu không bổ sung, Cell 2 sẽ `git clone` nhánh `Hoàng-Đạt` → bật **Internet = On** trong Notebook Settings.
2. Tạo 12 Kaggle Notebook (Python kernel, **Accelerator = CPU**, **Save Output = On**, **Internet = On** nếu dataset chưa có `src/`), mỗi notebook dán đúng các cell dưới đây.
3. Mỗi notebook chạy **Cell 1 → 2 → 3** giống hệt nhau, sau đó các cell riêng của notebook đó.
   - **Cell 1** luôn cài `scikit-learn==1.8.0` trước khi import bất kỳ mã nguồn nào.
   - `src/classification/kaggle.py` (đã commit trên nhánh `Hoàng-Đạt`) dùng `set_params(...)` để chọn đúng protocol / tỷ lệ / seed / biểu diễn / mô hình từ `configs/classification.yaml`, chạy `ClassificationStep`, rồi gọi `save_result(...)` **ngay** sau mỗi tập. Mỗi tập ghi vào thư mục riêng `/kaggle/working/bone-marrow-ml-project/results/sets/<tên_tập>/classification/` (có `tables/`, `figures/`, `report.md`, `seeds/<split>/{log.txt,tables/,models/}`), nên không bao giờ bị xoá hay ghi đè bởi notebook khác.
4. Sau mỗi cell chạy tập, kiểm tra dòng `[xong] ...` và `Kiểm chứng KHÔNG ĐẠT: 0`; sau đó chạy cell đóng gói `.zip` để tải kết quả về (mọi tệp trong `/kaggle/working` cũng được Kaggle lưu khi bật Save Output).

### Phân công 12 notebook

| Notebook | Mô hình | Biểu diễn | Giao thức / tập | Số tập |
|---|---|---|---|---|
| 1 | `dummy`, `logistic_regression` | donor: `raw, pca, totalvi`; random: `raw, pca` | donor 7/1/1 + 3 tỷ lệ × 3 seed | 1 lần chạy (10 split) |
| 2 | `linear_svc` | `pca` (random + donor), `totalvi` (donor) | 3 tỷ lệ × 3 seed + donor/pca + donor/totalvi | 11 |
| 3 | `linear_svc` | `raw` | donor 7/1/1 | 1 |
| 4–12 | `linear_svc` | `raw` | từng (tỷ lệ, seed) random | 1 mỗi notebook |

Tổng tập raw = 1 donor + 9 random = 10 (Notebook 3–12); Notebook 2 = 9 random + 2 donor = 11.

## Notebook 1 — Dummy + Softmax–Logistic (cả hai nhánh)

**Cell 1**

```python
!pip install -q --upgrade scikit-learn==1.8.0 pyyaml joblib anndata scanpy
import sklearn
print("scikit-learn", sklearn.__version__)
assert sklearn.__version__ == "1.8.0"
```

**Cell 2**

```python
from pathlib import Path
import shutil
import subprocess

DATASET = next((p for p in (
    Path("/kaggle/input/datasets/datkony/bone-marrow-data"),
    Path("/kaggle/input/bone-marrow-data"),
) if p.exists()), None)
if DATASET is None:
    raise FileNotFoundError("Chưa gắn dataset 'bone-marrow-data' vào notebook")
ROOT = Path("/kaggle/working/bone-marrow-ml-project")
if ROOT.exists():
    shutil.rmtree(ROOT)
ROOT.mkdir(parents=True)

# Dữ liệu + mọi checkpoint của giai đoạn trước, giữ nguyên cấu trúc repo
for folder in ("data", "results"):
    if (DATASET / folder).exists():
        shutil.copytree(DATASET / folder, ROOT / folder)

# Mã nguồn / cấu hình / docs: ưu tiên lấy từ dataset; nếu chưa có thì tải nhánh Hoàng-Đạt
for folder in ("src", "configs", "docs"):
    if (DATASET / folder).exists():
        shutil.copytree(DATASET / folder, ROOT / folder)
if not (ROOT / "src" / "classification" / "kaggle.py").exists():
    subprocess.run(["git", "clone", "--quiet", "--branch", "Hoàng-Đạt", "--depth", "1",
                    "https://github.com/datkony/bone-marrow-ml-project.git", "/tmp/bmrepo"], check=True)
    for folder in ("src", "configs", "docs"):
        shutil.copytree(Path("/tmp/bmrepo") / folder, ROOT / folder, dirs_exist_ok=True)
    shutil.rmtree("/tmp/bmrepo", ignore_errors=True)

assert (ROOT / "data/raw/GSE194122_openproblems_neurips2021_cite_BMMC_processed.h5ad").exists()
assert (ROOT / "results/splits/tables/assignments.csv").exists()
assert (ROOT / "results/reduction/totalvi/selected.json").exists()
print("ROOT =", ROOT)
```

**Cell 3**

```python
import sys, yaml
import anndata as ad
sys.path.insert(0, str(ROOT))
from src.classification.kaggle import set_params, run_classification_set
from src.eda.base import ROOT as CODE_ROOT
from src.system import utf8_stdout
utf8_stdout()
assert CODE_ROOT == ROOT, (CODE_ROOT, ROOT)

raw_path = ROOT / yaml.safe_load((ROOT / "configs/data.yml").read_text(encoding="utf-8"))["data"]["raw_path"]
adata = ad.read_h5ad(raw_path)
print("adata:", adata.shape)
```

**Cell 4**

```python
P = set_params(
    protocols=["donor", "random"],
    representations=["raw", "pca", "totalvi"],
    representations_by_protocol={"donor": ["raw", "pca", "totalvi"], "random": ["raw", "pca"]},
    models=["dummy", "logistic_regression"],
)
print("Mô hình bật:", [m for m, c in P["models"].items() if c["enabled"]])
print("Biểu diễn:", P["representations_by_protocol"])
```

**Cell 5**

```python
ctx, res = run_classification_set("nb1_dummy_logistic", P, adata=adata)
```

**Cell 6**

```python
print("Kiểm chứng KHÔNG ĐẠT:", sum(not c.passed for c in res.checks))
display(res.tables["summary"][["split_name", "representation", "model", "params", "val_macro_f1"]])
print("Thư mục kết quả:", ROOT / "results" / "sets" / "nb1_dummy_logistic" / "classification")
```

**Cell 7**

```python
import zipfile
dirs = [
    ROOT / "results" / "sets" / "nb1_dummy_logistic" / "classification",
]
z = Path("/kaggle/working") / "nb1_dummy_logistic.zip"
with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as f:
    for d in dirs:
        for p in d.rglob("*"):
            if p.is_file():
                f.write(p, p.relative_to(ROOT))
print("Đã lưu:", z, f"{z.stat().st_size / 2**20:.1f} MB")
```

## Notebook 2 — Linear SVM trên PCA/totalVI (11 tập)

**Cell 1**

```python
!pip install -q --upgrade scikit-learn==1.8.0 pyyaml joblib anndata scanpy
import sklearn
print("scikit-learn", sklearn.__version__)
assert sklearn.__version__ == "1.8.0"
```

**Cell 2**

```python
from pathlib import Path
import shutil
import subprocess

DATASET = next((p for p in (
    Path("/kaggle/input/datasets/datkony/bone-marrow-data"),
    Path("/kaggle/input/bone-marrow-data"),
) if p.exists()), None)
if DATASET is None:
    raise FileNotFoundError("Chưa gắn dataset 'bone-marrow-data' vào notebook")
ROOT = Path("/kaggle/working/bone-marrow-ml-project")
if ROOT.exists():
    shutil.rmtree(ROOT)
ROOT.mkdir(parents=True)

# Dữ liệu + mọi checkpoint của giai đoạn trước, giữ nguyên cấu trúc repo
for folder in ("data", "results"):
    if (DATASET / folder).exists():
        shutil.copytree(DATASET / folder, ROOT / folder)

# Mã nguồn / cấu hình / docs: ưu tiên lấy từ dataset; nếu chưa có thì tải nhánh Hoàng-Đạt
for folder in ("src", "configs", "docs"):
    if (DATASET / folder).exists():
        shutil.copytree(DATASET / folder, ROOT / folder)
if not (ROOT / "src" / "classification" / "kaggle.py").exists():
    subprocess.run(["git", "clone", "--quiet", "--branch", "Hoàng-Đạt", "--depth", "1",
                    "https://github.com/datkony/bone-marrow-ml-project.git", "/tmp/bmrepo"], check=True)
    for folder in ("src", "configs", "docs"):
        shutil.copytree(Path("/tmp/bmrepo") / folder, ROOT / folder, dirs_exist_ok=True)
    shutil.rmtree("/tmp/bmrepo", ignore_errors=True)

assert (ROOT / "data/raw/GSE194122_openproblems_neurips2021_cite_BMMC_processed.h5ad").exists()
assert (ROOT / "results/splits/tables/assignments.csv").exists()
assert (ROOT / "results/reduction/totalvi/selected.json").exists()
print("ROOT =", ROOT)
```

**Cell 3**

```python
import sys, yaml
import anndata as ad
sys.path.insert(0, str(ROOT))
from src.classification.kaggle import set_params, run_classification_set
from src.eda.base import ROOT as CODE_ROOT
from src.system import utf8_stdout
utf8_stdout()
assert CODE_ROOT == ROOT, (CODE_ROOT, ROOT)

raw_path = ROOT / yaml.safe_load((ROOT / "configs/data.yml").read_text(encoding="utf-8"))["data"]["raw_path"]
adata = ad.read_h5ad(raw_path)
print("adata:", adata.shape)
```

**Cell 4**

```python
def run_svc_set(tag, *, protocol="random", ratio=None, seed=None, rep="pca"):
    p = set_params(
        protocols=[protocol],
        representations=[rep],
        representations_by_protocol={protocol: [rep]},
        models=["linear_svc"],
        random_ratios=[ratio] if ratio else None,
        random_seeds=[seed] if seed else None,
    )
    return run_classification_set(f"nb2_{tag}", p, adata=adata)
```

**Cell 5**

```python
ctx, res = run_svc_set("donor_pca", protocol="donor", rep="pca")
```

**Cell 6**

```python
ctx, res = run_svc_set("donor_totalvi", protocol="donor", rep="totalvi")
```

**Cell 7**

```python
ctx, res = run_svc_set("RATIO_4_1_s30", ratio="RATIO_4_1", seed=30)
```

**Cell 8**

```python
ctx, res = run_svc_set("RATIO_4_1_s42", ratio="RATIO_4_1", seed=42)
```

**Cell 9**

```python
ctx, res = run_svc_set("RATIO_4_1_s52", ratio="RATIO_4_1", seed=52)
```

**Cell 10**

```python
ctx, res = run_svc_set("RATIO_7_3_s30", ratio="RATIO_7_3", seed=30)
```

**Cell 11**

```python
ctx, res = run_svc_set("RATIO_7_3_s42", ratio="RATIO_7_3", seed=42)
```

**Cell 12**

```python
ctx, res = run_svc_set("RATIO_7_3_s52", ratio="RATIO_7_3", seed=52)
```

**Cell 13**

```python
ctx, res = run_svc_set("RATIO_6_4_s30", ratio="RATIO_6_4", seed=30)
```

**Cell 14**

```python
ctx, res = run_svc_set("RATIO_6_4_s42", ratio="RATIO_6_4", seed=42)
```

**Cell 15**

```python
ctx, res = run_svc_set("RATIO_6_4_s52", ratio="RATIO_6_4", seed=52)
```

**Cell 16**

```python
print("Kiểm chứng KHÔNG ĐẠT:", sum(not c.passed for c in res.checks))
display(res.tables["summary"][["split_name", "representation", "model", "params", "val_macro_f1"]])
print("Thư mục kết quả:", ROOT / "results" / "sets" / "nb2_RATIO_6_4_s52" / "classification")
```

**Cell 17**

```python
import zipfile
dirs = [
    ROOT / "results" / "sets" / "nb2_donor_pca" / "classification",
    ROOT / "results" / "sets" / "nb2_donor_totalvi" / "classification",
    ROOT / "results" / "sets" / "nb2_RATIO_4_1_s30" / "classification",
    ROOT / "results" / "sets" / "nb2_RATIO_4_1_s42" / "classification",
    ROOT / "results" / "sets" / "nb2_RATIO_4_1_s52" / "classification",
    ROOT / "results" / "sets" / "nb2_RATIO_7_3_s30" / "classification",
    ROOT / "results" / "sets" / "nb2_RATIO_7_3_s42" / "classification",
    ROOT / "results" / "sets" / "nb2_RATIO_7_3_s52" / "classification",
    ROOT / "results" / "sets" / "nb2_RATIO_6_4_s30" / "classification",
    ROOT / "results" / "sets" / "nb2_RATIO_6_4_s42" / "classification",
    ROOT / "results" / "sets" / "nb2_RATIO_6_4_s52" / "classification",
]
z = Path("/kaggle/working") / "nb2_linear_svc_reduced.zip"
with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as f:
    for d in dirs:
        for p in d.rglob("*"):
            if p.is_file():
                f.write(p, p.relative_to(ROOT))
print("Đã lưu:", z, f"{z.stat().st_size / 2**20:.1f} MB")
```

## Notebook 3 — Linear SVM trên raw, donor 7/1/1

**Cell 1**

```python
!pip install -q --upgrade scikit-learn==1.8.0 pyyaml joblib anndata scanpy
import sklearn
print("scikit-learn", sklearn.__version__)
assert sklearn.__version__ == "1.8.0"
```

**Cell 2**

```python
from pathlib import Path
import shutil
import subprocess

DATASET = next((p for p in (
    Path("/kaggle/input/datasets/datkony/bone-marrow-data"),
    Path("/kaggle/input/bone-marrow-data"),
) if p.exists()), None)
if DATASET is None:
    raise FileNotFoundError("Chưa gắn dataset 'bone-marrow-data' vào notebook")
ROOT = Path("/kaggle/working/bone-marrow-ml-project")
if ROOT.exists():
    shutil.rmtree(ROOT)
ROOT.mkdir(parents=True)

# Dữ liệu + mọi checkpoint của giai đoạn trước, giữ nguyên cấu trúc repo
for folder in ("data", "results"):
    if (DATASET / folder).exists():
        shutil.copytree(DATASET / folder, ROOT / folder)

# Mã nguồn / cấu hình / docs: ưu tiên lấy từ dataset; nếu chưa có thì tải nhánh Hoàng-Đạt
for folder in ("src", "configs", "docs"):
    if (DATASET / folder).exists():
        shutil.copytree(DATASET / folder, ROOT / folder)
if not (ROOT / "src" / "classification" / "kaggle.py").exists():
    subprocess.run(["git", "clone", "--quiet", "--branch", "Hoàng-Đạt", "--depth", "1",
                    "https://github.com/datkony/bone-marrow-ml-project.git", "/tmp/bmrepo"], check=True)
    for folder in ("src", "configs", "docs"):
        shutil.copytree(Path("/tmp/bmrepo") / folder, ROOT / folder, dirs_exist_ok=True)
    shutil.rmtree("/tmp/bmrepo", ignore_errors=True)

assert (ROOT / "data/raw/GSE194122_openproblems_neurips2021_cite_BMMC_processed.h5ad").exists()
assert (ROOT / "results/splits/tables/assignments.csv").exists()
assert (ROOT / "results/reduction/totalvi/selected.json").exists()
print("ROOT =", ROOT)
```

**Cell 3**

```python
import sys, yaml
import anndata as ad
sys.path.insert(0, str(ROOT))
from src.classification.kaggle import set_params, run_classification_set
from src.eda.base import ROOT as CODE_ROOT
from src.system import utf8_stdout
utf8_stdout()
assert CODE_ROOT == ROOT, (CODE_ROOT, ROOT)

raw_path = ROOT / yaml.safe_load((ROOT / "configs/data.yml").read_text(encoding="utf-8"))["data"]["raw_path"]
adata = ad.read_h5ad(raw_path)
print("adata:", adata.shape)
```

**Cell 4**

```python
P = set_params(
    protocols=["donor"],
    representations=["raw"],
    representations_by_protocol={"donor": ["raw"]},
    models=["linear_svc"],
)
```

**Cell 5**

```python
ctx, res = run_classification_set("nb3_donor_raw", P, adata=adata)
```

**Cell 6**

```python
print("Kiểm chứng KHÔNG ĐẠT:", sum(not c.passed for c in res.checks))
display(res.tables["summary"][["split_name", "representation", "model", "params", "val_macro_f1"]])
print("Thư mục kết quả:", ROOT / "results" / "sets" / "nb3_donor_raw" / "classification")
```

**Cell 7**

```python
import zipfile
dirs = [
    ROOT / "results" / "sets" / "nb3_donor_raw" / "classification",
]
z = Path("/kaggle/working") / "nb3_donor_raw.zip"
with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as f:
    for d in dirs:
        for p in d.rglob("*"):
            if p.is_file():
                f.write(p, p.relative_to(ROOT))
print("Đã lưu:", z, f"{z.stat().st_size / 2**20:.1f} MB")
```

## Notebook 4 — Linear SVM trên raw, random RATIO_4_1 seed 30

**Cell 1**

```python
!pip install -q --upgrade scikit-learn==1.8.0 pyyaml joblib anndata scanpy
import sklearn
print("scikit-learn", sklearn.__version__)
assert sklearn.__version__ == "1.8.0"
```

**Cell 2**

```python
from pathlib import Path
import shutil
import subprocess

DATASET = next((p for p in (
    Path("/kaggle/input/datasets/datkony/bone-marrow-data"),
    Path("/kaggle/input/bone-marrow-data"),
) if p.exists()), None)
if DATASET is None:
    raise FileNotFoundError("Chưa gắn dataset 'bone-marrow-data' vào notebook")
ROOT = Path("/kaggle/working/bone-marrow-ml-project")
if ROOT.exists():
    shutil.rmtree(ROOT)
ROOT.mkdir(parents=True)

# Dữ liệu + mọi checkpoint của giai đoạn trước, giữ nguyên cấu trúc repo
for folder in ("data", "results"):
    if (DATASET / folder).exists():
        shutil.copytree(DATASET / folder, ROOT / folder)

# Mã nguồn / cấu hình / docs: ưu tiên lấy từ dataset; nếu chưa có thì tải nhánh Hoàng-Đạt
for folder in ("src", "configs", "docs"):
    if (DATASET / folder).exists():
        shutil.copytree(DATASET / folder, ROOT / folder)
if not (ROOT / "src" / "classification" / "kaggle.py").exists():
    subprocess.run(["git", "clone", "--quiet", "--branch", "Hoàng-Đạt", "--depth", "1",
                    "https://github.com/datkony/bone-marrow-ml-project.git", "/tmp/bmrepo"], check=True)
    for folder in ("src", "configs", "docs"):
        shutil.copytree(Path("/tmp/bmrepo") / folder, ROOT / folder, dirs_exist_ok=True)
    shutil.rmtree("/tmp/bmrepo", ignore_errors=True)

assert (ROOT / "data/raw/GSE194122_openproblems_neurips2021_cite_BMMC_processed.h5ad").exists()
assert (ROOT / "results/splits/tables/assignments.csv").exists()
assert (ROOT / "results/reduction/totalvi/selected.json").exists()
print("ROOT =", ROOT)
```

**Cell 3**

```python
import sys, yaml
import anndata as ad
sys.path.insert(0, str(ROOT))
from src.classification.kaggle import set_params, run_classification_set
from src.eda.base import ROOT as CODE_ROOT
from src.system import utf8_stdout
utf8_stdout()
assert CODE_ROOT == ROOT, (CODE_ROOT, ROOT)

raw_path = ROOT / yaml.safe_load((ROOT / "configs/data.yml").read_text(encoding="utf-8"))["data"]["raw_path"]
adata = ad.read_h5ad(raw_path)
print("adata:", adata.shape)
```

**Cell 4**

```python
P = set_params(
    protocols=["random"],
    representations=["raw"],
    representations_by_protocol={"random": ["raw"]},
    models=["linear_svc"],
    random_ratios=["RATIO_4_1"],
    random_seeds=[30],
)
```

**Cell 5**

```python
ctx, res = run_classification_set("nb4_raw_RATIO_4_1_s30", P, adata=adata)
```

**Cell 6**

```python
print("Kiểm chứng KHÔNG ĐẠT:", sum(not c.passed for c in res.checks))
display(res.tables["summary"][["split_name", "representation", "model", "params", "val_macro_f1"]])
print("Thư mục kết quả:", ROOT / "results" / "sets" / "nb4_raw_RATIO_4_1_s30" / "classification")
```

**Cell 7**

```python
import zipfile
dirs = [
    ROOT / "results" / "sets" / "nb4_raw_RATIO_4_1_s30" / "classification",
]
z = Path("/kaggle/working") / "nb4_raw_RATIO_4_1_s30.zip"
with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as f:
    for d in dirs:
        for p in d.rglob("*"):
            if p.is_file():
                f.write(p, p.relative_to(ROOT))
print("Đã lưu:", z, f"{z.stat().st_size / 2**20:.1f} MB")
```

## Notebook 5 — Linear SVM trên raw, random RATIO_4_1 seed 42

**Cell 1**

```python
!pip install -q --upgrade scikit-learn==1.8.0 pyyaml joblib anndata scanpy
import sklearn
print("scikit-learn", sklearn.__version__)
assert sklearn.__version__ == "1.8.0"
```

**Cell 2**

```python
from pathlib import Path
import shutil
import subprocess

DATASET = next((p for p in (
    Path("/kaggle/input/datasets/datkony/bone-marrow-data"),
    Path("/kaggle/input/bone-marrow-data"),
) if p.exists()), None)
if DATASET is None:
    raise FileNotFoundError("Chưa gắn dataset 'bone-marrow-data' vào notebook")
ROOT = Path("/kaggle/working/bone-marrow-ml-project")
if ROOT.exists():
    shutil.rmtree(ROOT)
ROOT.mkdir(parents=True)

# Dữ liệu + mọi checkpoint của giai đoạn trước, giữ nguyên cấu trúc repo
for folder in ("data", "results"):
    if (DATASET / folder).exists():
        shutil.copytree(DATASET / folder, ROOT / folder)

# Mã nguồn / cấu hình / docs: ưu tiên lấy từ dataset; nếu chưa có thì tải nhánh Hoàng-Đạt
for folder in ("src", "configs", "docs"):
    if (DATASET / folder).exists():
        shutil.copytree(DATASET / folder, ROOT / folder)
if not (ROOT / "src" / "classification" / "kaggle.py").exists():
    subprocess.run(["git", "clone", "--quiet", "--branch", "Hoàng-Đạt", "--depth", "1",
                    "https://github.com/datkony/bone-marrow-ml-project.git", "/tmp/bmrepo"], check=True)
    for folder in ("src", "configs", "docs"):
        shutil.copytree(Path("/tmp/bmrepo") / folder, ROOT / folder, dirs_exist_ok=True)
    shutil.rmtree("/tmp/bmrepo", ignore_errors=True)

assert (ROOT / "data/raw/GSE194122_openproblems_neurips2021_cite_BMMC_processed.h5ad").exists()
assert (ROOT / "results/splits/tables/assignments.csv").exists()
assert (ROOT / "results/reduction/totalvi/selected.json").exists()
print("ROOT =", ROOT)
```

**Cell 3**

```python
import sys, yaml
import anndata as ad
sys.path.insert(0, str(ROOT))
from src.classification.kaggle import set_params, run_classification_set
from src.eda.base import ROOT as CODE_ROOT
from src.system import utf8_stdout
utf8_stdout()
assert CODE_ROOT == ROOT, (CODE_ROOT, ROOT)

raw_path = ROOT / yaml.safe_load((ROOT / "configs/data.yml").read_text(encoding="utf-8"))["data"]["raw_path"]
adata = ad.read_h5ad(raw_path)
print("adata:", adata.shape)
```

**Cell 4**

```python
P = set_params(
    protocols=["random"],
    representations=["raw"],
    representations_by_protocol={"random": ["raw"]},
    models=["linear_svc"],
    random_ratios=["RATIO_4_1"],
    random_seeds=[42],
)
```

**Cell 5**

```python
ctx, res = run_classification_set("nb5_raw_RATIO_4_1_s42", P, adata=adata)
```

**Cell 6**

```python
print("Kiểm chứng KHÔNG ĐẠT:", sum(not c.passed for c in res.checks))
display(res.tables["summary"][["split_name", "representation", "model", "params", "val_macro_f1"]])
print("Thư mục kết quả:", ROOT / "results" / "sets" / "nb5_raw_RATIO_4_1_s42" / "classification")
```

**Cell 7**

```python
import zipfile
dirs = [
    ROOT / "results" / "sets" / "nb5_raw_RATIO_4_1_s42" / "classification",
]
z = Path("/kaggle/working") / "nb5_raw_RATIO_4_1_s42.zip"
with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as f:
    for d in dirs:
        for p in d.rglob("*"):
            if p.is_file():
                f.write(p, p.relative_to(ROOT))
print("Đã lưu:", z, f"{z.stat().st_size / 2**20:.1f} MB")
```

## Notebook 6 — Linear SVM trên raw, random RATIO_4_1 seed 52

**Cell 1**

```python
!pip install -q --upgrade scikit-learn==1.8.0 pyyaml joblib anndata scanpy
import sklearn
print("scikit-learn", sklearn.__version__)
assert sklearn.__version__ == "1.8.0"
```

**Cell 2**

```python
from pathlib import Path
import shutil
import subprocess

DATASET = next((p for p in (
    Path("/kaggle/input/datasets/datkony/bone-marrow-data"),
    Path("/kaggle/input/bone-marrow-data"),
) if p.exists()), None)
if DATASET is None:
    raise FileNotFoundError("Chưa gắn dataset 'bone-marrow-data' vào notebook")
ROOT = Path("/kaggle/working/bone-marrow-ml-project")
if ROOT.exists():
    shutil.rmtree(ROOT)
ROOT.mkdir(parents=True)

# Dữ liệu + mọi checkpoint của giai đoạn trước, giữ nguyên cấu trúc repo
for folder in ("data", "results"):
    if (DATASET / folder).exists():
        shutil.copytree(DATASET / folder, ROOT / folder)

# Mã nguồn / cấu hình / docs: ưu tiên lấy từ dataset; nếu chưa có thì tải nhánh Hoàng-Đạt
for folder in ("src", "configs", "docs"):
    if (DATASET / folder).exists():
        shutil.copytree(DATASET / folder, ROOT / folder)
if not (ROOT / "src" / "classification" / "kaggle.py").exists():
    subprocess.run(["git", "clone", "--quiet", "--branch", "Hoàng-Đạt", "--depth", "1",
                    "https://github.com/datkony/bone-marrow-ml-project.git", "/tmp/bmrepo"], check=True)
    for folder in ("src", "configs", "docs"):
        shutil.copytree(Path("/tmp/bmrepo") / folder, ROOT / folder, dirs_exist_ok=True)
    shutil.rmtree("/tmp/bmrepo", ignore_errors=True)

assert (ROOT / "data/raw/GSE194122_openproblems_neurips2021_cite_BMMC_processed.h5ad").exists()
assert (ROOT / "results/splits/tables/assignments.csv").exists()
assert (ROOT / "results/reduction/totalvi/selected.json").exists()
print("ROOT =", ROOT)
```

**Cell 3**

```python
import sys, yaml
import anndata as ad
sys.path.insert(0, str(ROOT))
from src.classification.kaggle import set_params, run_classification_set
from src.eda.base import ROOT as CODE_ROOT
from src.system import utf8_stdout
utf8_stdout()
assert CODE_ROOT == ROOT, (CODE_ROOT, ROOT)

raw_path = ROOT / yaml.safe_load((ROOT / "configs/data.yml").read_text(encoding="utf-8"))["data"]["raw_path"]
adata = ad.read_h5ad(raw_path)
print("adata:", adata.shape)
```

**Cell 4**

```python
P = set_params(
    protocols=["random"],
    representations=["raw"],
    representations_by_protocol={"random": ["raw"]},
    models=["linear_svc"],
    random_ratios=["RATIO_4_1"],
    random_seeds=[52],
)
```

**Cell 5**

```python
ctx, res = run_classification_set("nb6_raw_RATIO_4_1_s52", P, adata=adata)
```

**Cell 6**

```python
print("Kiểm chứng KHÔNG ĐẠT:", sum(not c.passed for c in res.checks))
display(res.tables["summary"][["split_name", "representation", "model", "params", "val_macro_f1"]])
print("Thư mục kết quả:", ROOT / "results" / "sets" / "nb6_raw_RATIO_4_1_s52" / "classification")
```

**Cell 7**

```python
import zipfile
dirs = [
    ROOT / "results" / "sets" / "nb6_raw_RATIO_4_1_s52" / "classification",
]
z = Path("/kaggle/working") / "nb6_raw_RATIO_4_1_s52.zip"
with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as f:
    for d in dirs:
        for p in d.rglob("*"):
            if p.is_file():
                f.write(p, p.relative_to(ROOT))
print("Đã lưu:", z, f"{z.stat().st_size / 2**20:.1f} MB")
```

## Notebook 7 — Linear SVM trên raw, random RATIO_7_3 seed 30

**Cell 1**

```python
!pip install -q --upgrade scikit-learn==1.8.0 pyyaml joblib anndata scanpy
import sklearn
print("scikit-learn", sklearn.__version__)
assert sklearn.__version__ == "1.8.0"
```

**Cell 2**

```python
from pathlib import Path
import shutil
import subprocess

DATASET = next((p for p in (
    Path("/kaggle/input/datasets/datkony/bone-marrow-data"),
    Path("/kaggle/input/bone-marrow-data"),
) if p.exists()), None)
if DATASET is None:
    raise FileNotFoundError("Chưa gắn dataset 'bone-marrow-data' vào notebook")
ROOT = Path("/kaggle/working/bone-marrow-ml-project")
if ROOT.exists():
    shutil.rmtree(ROOT)
ROOT.mkdir(parents=True)

# Dữ liệu + mọi checkpoint của giai đoạn trước, giữ nguyên cấu trúc repo
for folder in ("data", "results"):
    if (DATASET / folder).exists():
        shutil.copytree(DATASET / folder, ROOT / folder)

# Mã nguồn / cấu hình / docs: ưu tiên lấy từ dataset; nếu chưa có thì tải nhánh Hoàng-Đạt
for folder in ("src", "configs", "docs"):
    if (DATASET / folder).exists():
        shutil.copytree(DATASET / folder, ROOT / folder)
if not (ROOT / "src" / "classification" / "kaggle.py").exists():
    subprocess.run(["git", "clone", "--quiet", "--branch", "Hoàng-Đạt", "--depth", "1",
                    "https://github.com/datkony/bone-marrow-ml-project.git", "/tmp/bmrepo"], check=True)
    for folder in ("src", "configs", "docs"):
        shutil.copytree(Path("/tmp/bmrepo") / folder, ROOT / folder, dirs_exist_ok=True)
    shutil.rmtree("/tmp/bmrepo", ignore_errors=True)

assert (ROOT / "data/raw/GSE194122_openproblems_neurips2021_cite_BMMC_processed.h5ad").exists()
assert (ROOT / "results/splits/tables/assignments.csv").exists()
assert (ROOT / "results/reduction/totalvi/selected.json").exists()
print("ROOT =", ROOT)
```

**Cell 3**

```python
import sys, yaml
import anndata as ad
sys.path.insert(0, str(ROOT))
from src.classification.kaggle import set_params, run_classification_set
from src.eda.base import ROOT as CODE_ROOT
from src.system import utf8_stdout
utf8_stdout()
assert CODE_ROOT == ROOT, (CODE_ROOT, ROOT)

raw_path = ROOT / yaml.safe_load((ROOT / "configs/data.yml").read_text(encoding="utf-8"))["data"]["raw_path"]
adata = ad.read_h5ad(raw_path)
print("adata:", adata.shape)
```

**Cell 4**

```python
P = set_params(
    protocols=["random"],
    representations=["raw"],
    representations_by_protocol={"random": ["raw"]},
    models=["linear_svc"],
    random_ratios=["RATIO_7_3"],
    random_seeds=[30],
)
```

**Cell 5**

```python
ctx, res = run_classification_set("nb7_raw_RATIO_7_3_s30", P, adata=adata)
```

**Cell 6**

```python
print("Kiểm chứng KHÔNG ĐẠT:", sum(not c.passed for c in res.checks))
display(res.tables["summary"][["split_name", "representation", "model", "params", "val_macro_f1"]])
print("Thư mục kết quả:", ROOT / "results" / "sets" / "nb7_raw_RATIO_7_3_s30" / "classification")
```

**Cell 7**

```python
import zipfile
dirs = [
    ROOT / "results" / "sets" / "nb7_raw_RATIO_7_3_s30" / "classification",
]
z = Path("/kaggle/working") / "nb7_raw_RATIO_7_3_s30.zip"
with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as f:
    for d in dirs:
        for p in d.rglob("*"):
            if p.is_file():
                f.write(p, p.relative_to(ROOT))
print("Đã lưu:", z, f"{z.stat().st_size / 2**20:.1f} MB")
```

## Notebook 8 — Linear SVM trên raw, random RATIO_7_3 seed 42

**Cell 1**

```python
!pip install -q --upgrade scikit-learn==1.8.0 pyyaml joblib anndata scanpy
import sklearn
print("scikit-learn", sklearn.__version__)
assert sklearn.__version__ == "1.8.0"
```

**Cell 2**

```python
from pathlib import Path
import shutil
import subprocess

DATASET = next((p for p in (
    Path("/kaggle/input/datasets/datkony/bone-marrow-data"),
    Path("/kaggle/input/bone-marrow-data"),
) if p.exists()), None)
if DATASET is None:
    raise FileNotFoundError("Chưa gắn dataset 'bone-marrow-data' vào notebook")
ROOT = Path("/kaggle/working/bone-marrow-ml-project")
if ROOT.exists():
    shutil.rmtree(ROOT)
ROOT.mkdir(parents=True)

# Dữ liệu + mọi checkpoint của giai đoạn trước, giữ nguyên cấu trúc repo
for folder in ("data", "results"):
    if (DATASET / folder).exists():
        shutil.copytree(DATASET / folder, ROOT / folder)

# Mã nguồn / cấu hình / docs: ưu tiên lấy từ dataset; nếu chưa có thì tải nhánh Hoàng-Đạt
for folder in ("src", "configs", "docs"):
    if (DATASET / folder).exists():
        shutil.copytree(DATASET / folder, ROOT / folder)
if not (ROOT / "src" / "classification" / "kaggle.py").exists():
    subprocess.run(["git", "clone", "--quiet", "--branch", "Hoàng-Đạt", "--depth", "1",
                    "https://github.com/datkony/bone-marrow-ml-project.git", "/tmp/bmrepo"], check=True)
    for folder in ("src", "configs", "docs"):
        shutil.copytree(Path("/tmp/bmrepo") / folder, ROOT / folder, dirs_exist_ok=True)
    shutil.rmtree("/tmp/bmrepo", ignore_errors=True)

assert (ROOT / "data/raw/GSE194122_openproblems_neurips2021_cite_BMMC_processed.h5ad").exists()
assert (ROOT / "results/splits/tables/assignments.csv").exists()
assert (ROOT / "results/reduction/totalvi/selected.json").exists()
print("ROOT =", ROOT)
```

**Cell 3**

```python
import sys, yaml
import anndata as ad
sys.path.insert(0, str(ROOT))
from src.classification.kaggle import set_params, run_classification_set
from src.eda.base import ROOT as CODE_ROOT
from src.system import utf8_stdout
utf8_stdout()
assert CODE_ROOT == ROOT, (CODE_ROOT, ROOT)

raw_path = ROOT / yaml.safe_load((ROOT / "configs/data.yml").read_text(encoding="utf-8"))["data"]["raw_path"]
adata = ad.read_h5ad(raw_path)
print("adata:", adata.shape)
```

**Cell 4**

```python
P = set_params(
    protocols=["random"],
    representations=["raw"],
    representations_by_protocol={"random": ["raw"]},
    models=["linear_svc"],
    random_ratios=["RATIO_7_3"],
    random_seeds=[42],
)
```

**Cell 5**

```python
ctx, res = run_classification_set("nb8_raw_RATIO_7_3_s42", P, adata=adata)
```

**Cell 6**

```python
print("Kiểm chứng KHÔNG ĐẠT:", sum(not c.passed for c in res.checks))
display(res.tables["summary"][["split_name", "representation", "model", "params", "val_macro_f1"]])
print("Thư mục kết quả:", ROOT / "results" / "sets" / "nb8_raw_RATIO_7_3_s42" / "classification")
```

**Cell 7**

```python
import zipfile
dirs = [
    ROOT / "results" / "sets" / "nb8_raw_RATIO_7_3_s42" / "classification",
]
z = Path("/kaggle/working") / "nb8_raw_RATIO_7_3_s42.zip"
with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as f:
    for d in dirs:
        for p in d.rglob("*"):
            if p.is_file():
                f.write(p, p.relative_to(ROOT))
print("Đã lưu:", z, f"{z.stat().st_size / 2**20:.1f} MB")
```

## Notebook 9 — Linear SVM trên raw, random RATIO_7_3 seed 52

**Cell 1**

```python
!pip install -q --upgrade scikit-learn==1.8.0 pyyaml joblib anndata scanpy
import sklearn
print("scikit-learn", sklearn.__version__)
assert sklearn.__version__ == "1.8.0"
```

**Cell 2**

```python
from pathlib import Path
import shutil
import subprocess

DATASET = next((p for p in (
    Path("/kaggle/input/datasets/datkony/bone-marrow-data"),
    Path("/kaggle/input/bone-marrow-data"),
) if p.exists()), None)
if DATASET is None:
    raise FileNotFoundError("Chưa gắn dataset 'bone-marrow-data' vào notebook")
ROOT = Path("/kaggle/working/bone-marrow-ml-project")
if ROOT.exists():
    shutil.rmtree(ROOT)
ROOT.mkdir(parents=True)

# Dữ liệu + mọi checkpoint của giai đoạn trước, giữ nguyên cấu trúc repo
for folder in ("data", "results"):
    if (DATASET / folder).exists():
        shutil.copytree(DATASET / folder, ROOT / folder)

# Mã nguồn / cấu hình / docs: ưu tiên lấy từ dataset; nếu chưa có thì tải nhánh Hoàng-Đạt
for folder in ("src", "configs", "docs"):
    if (DATASET / folder).exists():
        shutil.copytree(DATASET / folder, ROOT / folder)
if not (ROOT / "src" / "classification" / "kaggle.py").exists():
    subprocess.run(["git", "clone", "--quiet", "--branch", "Hoàng-Đạt", "--depth", "1",
                    "https://github.com/datkony/bone-marrow-ml-project.git", "/tmp/bmrepo"], check=True)
    for folder in ("src", "configs", "docs"):
        shutil.copytree(Path("/tmp/bmrepo") / folder, ROOT / folder, dirs_exist_ok=True)
    shutil.rmtree("/tmp/bmrepo", ignore_errors=True)

assert (ROOT / "data/raw/GSE194122_openproblems_neurips2021_cite_BMMC_processed.h5ad").exists()
assert (ROOT / "results/splits/tables/assignments.csv").exists()
assert (ROOT / "results/reduction/totalvi/selected.json").exists()
print("ROOT =", ROOT)
```

**Cell 3**

```python
import sys, yaml
import anndata as ad
sys.path.insert(0, str(ROOT))
from src.classification.kaggle import set_params, run_classification_set
from src.eda.base import ROOT as CODE_ROOT
from src.system import utf8_stdout
utf8_stdout()
assert CODE_ROOT == ROOT, (CODE_ROOT, ROOT)

raw_path = ROOT / yaml.safe_load((ROOT / "configs/data.yml").read_text(encoding="utf-8"))["data"]["raw_path"]
adata = ad.read_h5ad(raw_path)
print("adata:", adata.shape)
```

**Cell 4**

```python
P = set_params(
    protocols=["random"],
    representations=["raw"],
    representations_by_protocol={"random": ["raw"]},
    models=["linear_svc"],
    random_ratios=["RATIO_7_3"],
    random_seeds=[52],
)
```

**Cell 5**

```python
ctx, res = run_classification_set("nb9_raw_RATIO_7_3_s52", P, adata=adata)
```

**Cell 6**

```python
print("Kiểm chứng KHÔNG ĐẠT:", sum(not c.passed for c in res.checks))
display(res.tables["summary"][["split_name", "representation", "model", "params", "val_macro_f1"]])
print("Thư mục kết quả:", ROOT / "results" / "sets" / "nb9_raw_RATIO_7_3_s52" / "classification")
```

**Cell 7**

```python
import zipfile
dirs = [
    ROOT / "results" / "sets" / "nb9_raw_RATIO_7_3_s52" / "classification",
]
z = Path("/kaggle/working") / "nb9_raw_RATIO_7_3_s52.zip"
with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as f:
    for d in dirs:
        for p in d.rglob("*"):
            if p.is_file():
                f.write(p, p.relative_to(ROOT))
print("Đã lưu:", z, f"{z.stat().st_size / 2**20:.1f} MB")
```

## Notebook 10 — Linear SVM trên raw, random RATIO_6_4 seed 30

**Cell 1**

```python
!pip install -q --upgrade scikit-learn==1.8.0 pyyaml joblib anndata scanpy
import sklearn
print("scikit-learn", sklearn.__version__)
assert sklearn.__version__ == "1.8.0"
```

**Cell 2**

```python
from pathlib import Path
import shutil
import subprocess

DATASET = next((p for p in (
    Path("/kaggle/input/datasets/datkony/bone-marrow-data"),
    Path("/kaggle/input/bone-marrow-data"),
) if p.exists()), None)
if DATASET is None:
    raise FileNotFoundError("Chưa gắn dataset 'bone-marrow-data' vào notebook")
ROOT = Path("/kaggle/working/bone-marrow-ml-project")
if ROOT.exists():
    shutil.rmtree(ROOT)
ROOT.mkdir(parents=True)

# Dữ liệu + mọi checkpoint của giai đoạn trước, giữ nguyên cấu trúc repo
for folder in ("data", "results"):
    if (DATASET / folder).exists():
        shutil.copytree(DATASET / folder, ROOT / folder)

# Mã nguồn / cấu hình / docs: ưu tiên lấy từ dataset; nếu chưa có thì tải nhánh Hoàng-Đạt
for folder in ("src", "configs", "docs"):
    if (DATASET / folder).exists():
        shutil.copytree(DATASET / folder, ROOT / folder)
if not (ROOT / "src" / "classification" / "kaggle.py").exists():
    subprocess.run(["git", "clone", "--quiet", "--branch", "Hoàng-Đạt", "--depth", "1",
                    "https://github.com/datkony/bone-marrow-ml-project.git", "/tmp/bmrepo"], check=True)
    for folder in ("src", "configs", "docs"):
        shutil.copytree(Path("/tmp/bmrepo") / folder, ROOT / folder, dirs_exist_ok=True)
    shutil.rmtree("/tmp/bmrepo", ignore_errors=True)

assert (ROOT / "data/raw/GSE194122_openproblems_neurips2021_cite_BMMC_processed.h5ad").exists()
assert (ROOT / "results/splits/tables/assignments.csv").exists()
assert (ROOT / "results/reduction/totalvi/selected.json").exists()
print("ROOT =", ROOT)
```

**Cell 3**

```python
import sys, yaml
import anndata as ad
sys.path.insert(0, str(ROOT))
from src.classification.kaggle import set_params, run_classification_set
from src.eda.base import ROOT as CODE_ROOT
from src.system import utf8_stdout
utf8_stdout()
assert CODE_ROOT == ROOT, (CODE_ROOT, ROOT)

raw_path = ROOT / yaml.safe_load((ROOT / "configs/data.yml").read_text(encoding="utf-8"))["data"]["raw_path"]
adata = ad.read_h5ad(raw_path)
print("adata:", adata.shape)
```

**Cell 4**

```python
P = set_params(
    protocols=["random"],
    representations=["raw"],
    representations_by_protocol={"random": ["raw"]},
    models=["linear_svc"],
    random_ratios=["RATIO_6_4"],
    random_seeds=[30],
)
```

**Cell 5**

```python
ctx, res = run_classification_set("nb10_raw_RATIO_6_4_s30", P, adata=adata)
```

**Cell 6**

```python
print("Kiểm chứng KHÔNG ĐẠT:", sum(not c.passed for c in res.checks))
display(res.tables["summary"][["split_name", "representation", "model", "params", "val_macro_f1"]])
print("Thư mục kết quả:", ROOT / "results" / "sets" / "nb10_raw_RATIO_6_4_s30" / "classification")
```

**Cell 7**

```python
import zipfile
dirs = [
    ROOT / "results" / "sets" / "nb10_raw_RATIO_6_4_s30" / "classification",
]
z = Path("/kaggle/working") / "nb10_raw_RATIO_6_4_s30.zip"
with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as f:
    for d in dirs:
        for p in d.rglob("*"):
            if p.is_file():
                f.write(p, p.relative_to(ROOT))
print("Đã lưu:", z, f"{z.stat().st_size / 2**20:.1f} MB")
```

## Notebook 11 — Linear SVM trên raw, random RATIO_6_4 seed 42

**Cell 1**

```python
!pip install -q --upgrade scikit-learn==1.8.0 pyyaml joblib anndata scanpy
import sklearn
print("scikit-learn", sklearn.__version__)
assert sklearn.__version__ == "1.8.0"
```

**Cell 2**

```python
from pathlib import Path
import shutil
import subprocess

DATASET = next((p for p in (
    Path("/kaggle/input/datasets/datkony/bone-marrow-data"),
    Path("/kaggle/input/bone-marrow-data"),
) if p.exists()), None)
if DATASET is None:
    raise FileNotFoundError("Chưa gắn dataset 'bone-marrow-data' vào notebook")
ROOT = Path("/kaggle/working/bone-marrow-ml-project")
if ROOT.exists():
    shutil.rmtree(ROOT)
ROOT.mkdir(parents=True)

# Dữ liệu + mọi checkpoint của giai đoạn trước, giữ nguyên cấu trúc repo
for folder in ("data", "results"):
    if (DATASET / folder).exists():
        shutil.copytree(DATASET / folder, ROOT / folder)

# Mã nguồn / cấu hình / docs: ưu tiên lấy từ dataset; nếu chưa có thì tải nhánh Hoàng-Đạt
for folder in ("src", "configs", "docs"):
    if (DATASET / folder).exists():
        shutil.copytree(DATASET / folder, ROOT / folder)
if not (ROOT / "src" / "classification" / "kaggle.py").exists():
    subprocess.run(["git", "clone", "--quiet", "--branch", "Hoàng-Đạt", "--depth", "1",
                    "https://github.com/datkony/bone-marrow-ml-project.git", "/tmp/bmrepo"], check=True)
    for folder in ("src", "configs", "docs"):
        shutil.copytree(Path("/tmp/bmrepo") / folder, ROOT / folder, dirs_exist_ok=True)
    shutil.rmtree("/tmp/bmrepo", ignore_errors=True)

assert (ROOT / "data/raw/GSE194122_openproblems_neurips2021_cite_BMMC_processed.h5ad").exists()
assert (ROOT / "results/splits/tables/assignments.csv").exists()
assert (ROOT / "results/reduction/totalvi/selected.json").exists()
print("ROOT =", ROOT)
```

**Cell 3**

```python
import sys, yaml
import anndata as ad
sys.path.insert(0, str(ROOT))
from src.classification.kaggle import set_params, run_classification_set
from src.eda.base import ROOT as CODE_ROOT
from src.system import utf8_stdout
utf8_stdout()
assert CODE_ROOT == ROOT, (CODE_ROOT, ROOT)

raw_path = ROOT / yaml.safe_load((ROOT / "configs/data.yml").read_text(encoding="utf-8"))["data"]["raw_path"]
adata = ad.read_h5ad(raw_path)
print("adata:", adata.shape)
```

**Cell 4**

```python
P = set_params(
    protocols=["random"],
    representations=["raw"],
    representations_by_protocol={"random": ["raw"]},
    models=["linear_svc"],
    random_ratios=["RATIO_6_4"],
    random_seeds=[42],
)
```

**Cell 5**

```python
ctx, res = run_classification_set("nb11_raw_RATIO_6_4_s42", P, adata=adata)
```

**Cell 6**

```python
print("Kiểm chứng KHÔNG ĐẠT:", sum(not c.passed for c in res.checks))
display(res.tables["summary"][["split_name", "representation", "model", "params", "val_macro_f1"]])
print("Thư mục kết quả:", ROOT / "results" / "sets" / "nb11_raw_RATIO_6_4_s42" / "classification")
```

**Cell 7**

```python
import zipfile
dirs = [
    ROOT / "results" / "sets" / "nb11_raw_RATIO_6_4_s42" / "classification",
]
z = Path("/kaggle/working") / "nb11_raw_RATIO_6_4_s42.zip"
with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as f:
    for d in dirs:
        for p in d.rglob("*"):
            if p.is_file():
                f.write(p, p.relative_to(ROOT))
print("Đã lưu:", z, f"{z.stat().st_size / 2**20:.1f} MB")
```

## Notebook 12 — Linear SVM trên raw, random RATIO_6_4 seed 52

**Cell 1**

```python
!pip install -q --upgrade scikit-learn==1.8.0 pyyaml joblib anndata scanpy
import sklearn
print("scikit-learn", sklearn.__version__)
assert sklearn.__version__ == "1.8.0"
```

**Cell 2**

```python
from pathlib import Path
import shutil
import subprocess

DATASET = next((p for p in (
    Path("/kaggle/input/datasets/datkony/bone-marrow-data"),
    Path("/kaggle/input/bone-marrow-data"),
) if p.exists()), None)
if DATASET is None:
    raise FileNotFoundError("Chưa gắn dataset 'bone-marrow-data' vào notebook")
ROOT = Path("/kaggle/working/bone-marrow-ml-project")
if ROOT.exists():
    shutil.rmtree(ROOT)
ROOT.mkdir(parents=True)

# Dữ liệu + mọi checkpoint của giai đoạn trước, giữ nguyên cấu trúc repo
for folder in ("data", "results"):
    if (DATASET / folder).exists():
        shutil.copytree(DATASET / folder, ROOT / folder)

# Mã nguồn / cấu hình / docs: ưu tiên lấy từ dataset; nếu chưa có thì tải nhánh Hoàng-Đạt
for folder in ("src", "configs", "docs"):
    if (DATASET / folder).exists():
        shutil.copytree(DATASET / folder, ROOT / folder)
if not (ROOT / "src" / "classification" / "kaggle.py").exists():
    subprocess.run(["git", "clone", "--quiet", "--branch", "Hoàng-Đạt", "--depth", "1",
                    "https://github.com/datkony/bone-marrow-ml-project.git", "/tmp/bmrepo"], check=True)
    for folder in ("src", "configs", "docs"):
        shutil.copytree(Path("/tmp/bmrepo") / folder, ROOT / folder, dirs_exist_ok=True)
    shutil.rmtree("/tmp/bmrepo", ignore_errors=True)

assert (ROOT / "data/raw/GSE194122_openproblems_neurips2021_cite_BMMC_processed.h5ad").exists()
assert (ROOT / "results/splits/tables/assignments.csv").exists()
assert (ROOT / "results/reduction/totalvi/selected.json").exists()
print("ROOT =", ROOT)
```

**Cell 3**

```python
import sys, yaml
import anndata as ad
sys.path.insert(0, str(ROOT))
from src.classification.kaggle import set_params, run_classification_set
from src.eda.base import ROOT as CODE_ROOT
from src.system import utf8_stdout
utf8_stdout()
assert CODE_ROOT == ROOT, (CODE_ROOT, ROOT)

raw_path = ROOT / yaml.safe_load((ROOT / "configs/data.yml").read_text(encoding="utf-8"))["data"]["raw_path"]
adata = ad.read_h5ad(raw_path)
print("adata:", adata.shape)
```

**Cell 4**

```python
P = set_params(
    protocols=["random"],
    representations=["raw"],
    representations_by_protocol={"random": ["raw"]},
    models=["linear_svc"],
    random_ratios=["RATIO_6_4"],
    random_seeds=[52],
)
```

**Cell 5**

```python
ctx, res = run_classification_set("nb12_raw_RATIO_6_4_s52", P, adata=adata)
```

**Cell 6**

```python
print("Kiểm chứng KHÔNG ĐẠT:", sum(not c.passed for c in res.checks))
display(res.tables["summary"][["split_name", "representation", "model", "params", "val_macro_f1"]])
print("Thư mục kết quả:", ROOT / "results" / "sets" / "nb12_raw_RATIO_6_4_s52" / "classification")
```

**Cell 7**

```python
import zipfile
dirs = [
    ROOT / "results" / "sets" / "nb12_raw_RATIO_6_4_s52" / "classification",
]
z = Path("/kaggle/working") / "nb12_raw_RATIO_6_4_s52.zip"
with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as f:
    for d in dirs:
        for p in d.rglob("*"):
            if p.is_file():
                f.write(p, p.relative_to(ROOT))
print("Đã lưu:", z, f"{z.stat().st_size / 2**20:.1f} MB")
```
