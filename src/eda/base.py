"""
Interface chung cho mọi bước EDA.

Một bước EDA = một lớp con của `EDAStep`, đăng ký bằng `@register`, có:
  - `name`    : khóa duy nhất, cũng là tên bước trong `configs/eda.yaml` (eda.steps) và thư mục đầu ra;
  - `title`   : tiêu đề tiếng Việt cho báo cáo;
  - `default_params` : tham số mặc định; ghi đè bằng `configs/eda.yaml` (eda.params.<name>);
  - `run(ctx) -> EDAResult` : chỉ tính toán và trả kết quả, KHÔNG tự ghi file.

Lý thuyết KHÔNG nằm trong code: mỗi bước có `docs/eda/<name>.md` (mục đích, lý thuyết/công thức,
cách thực hiện, cách kiểm chứng, cách đọc hình, hạn chế); `save_result` nhúng file đó vào report.md.

Phép tính chuẩn dùng thư viện (scanpy, scipy.stats, sklearn, numpy), không tự viết lại.
Biến đổi dùng chung (lognorm, clr) đặt ở đây để mọi bước dùng cùng một cài đặt.
Dữ liệu dùng chung (split theo donor, chỉ số QC) cache trên `EDAContext`; thành phần vẽ dùng chung ở `plots.py`.

Đổi phương pháp = đổi danh sách bước/tham số trong configs/eda.yaml: runner chỉ gọi `REGISTRY[name](**params).run(ctx)`
rồi `save_result(...)`, nên mọi bước (cũ hay mới) đều đi qua cùng một đường ống.
Thêm phương pháp mới = thêm một file trong `src/eda/` có lớp `@register`; không sửa runner.
"""

from __future__ import annotations

import hashlib
import inspect
import json
from dataclasses import asdict, dataclass, field
from functools import cached_property
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import scipy.sparse as sp
import yaml

ROOT = Path(__file__).resolve().parents[2]
DOCS_DIR = ROOT / "docs" / "eda"

# Donor split đã khóa trong project_protocol.md §2 — nguồn duy nhất: configs/splits.yaml.
_DONORS = yaml.safe_load((ROOT / "configs" / "splits.yaml").read_text(encoding="utf-8"))["splits"]["donors"]
TRAIN_DONORS = tuple(map(str, _DONORS["train"]))
VAL_DONOR = str(_DONORS["val"])
TEST_DONOR = str(_DONORS["test"])
DONOR_ORDER = (*TRAIN_DONORS, VAL_DONOR, TEST_DONOR)  # thứ tự hiển thị: train | validation | test
DONOR_SPLIT = {**dict.fromkeys(TRAIN_DONORS, "train"), VAL_DONOR: "val", TEST_DONOR: "test"}
SPLIT_VI = {"train": "train", "val": "validation", "test": "test"}  # nhãn vai trò trong báo cáo


@dataclass
class EDAContext:
    """Dữ liệu dùng chung cho mọi bước; các ma trận con được cache, chỉ cắt một lần."""

    adata: Any  # anndata.AnnData
    out_dir: Path
    seed: int = 30

    @property
    def obs(self) -> pd.DataFrame:
        return self.adata.obs

    @cached_property
    def donor(self) -> pd.Series:
        """DonorID dạng chuỗi (để so khớp với TRAIN_DONORS)."""
        return self.adata.obs["DonorID"].astype(str)

    @cached_property
    def split(self) -> pd.Series:
        """Vai trò của từng tế bào theo donor: 'train' | 'val' | 'test' ('none' nếu donor ngoài protocol)."""
        return self.donor.map(DONOR_SPLIT).fillna("none")

    @cached_property
    def qc_metrics(self) -> pd.DataFrame:
        """Chỉ số QC mỗi tế bào từ counts bằng `scanpy.pp.calculate_qc_metrics`, chạy riêng GEX và ADT.

        Cột: rna_total, rna_n_genes, rna_mt_total, rna_pct_mt (gene tiền tố `MT-`), adt_total, adt_n (134 ADT).
        """
        import anndata as ad
        import scanpy as sc

        kw = dict(percent_top=None, log1p=False, inplace=False)
        mt = pd.DataFrame({"mt": self.gex_names.str.upper().str.startswith("MT-")}, index=self.gex_names)
        g = sc.pp.calculate_qc_metrics(ad.AnnData(self.counts_gex, var=mt), qc_vars=["mt"], **kw)[0]
        a = sc.pp.calculate_qc_metrics(ad.AnnData(self.counts_adt, var=pd.DataFrame(index=self.adt_names)), **kw)[0]
        return pd.DataFrame({
            "rna_total": g["total_counts"].to_numpy(float), "rna_n_genes": g["n_genes_by_counts"].to_numpy(),
            "rna_mt_total": g["total_counts_mt"].to_numpy(float), "rna_pct_mt": g["pct_counts_mt"].to_numpy(float),
            "adt_total": a["total_counts"].to_numpy(float), "adt_n": a["n_genes_by_counts"].to_numpy()})

    @cached_property
    def gex_mask(self) -> np.ndarray:
        return (self.adata.var["feature_types"].astype(str) == "GEX").to_numpy()

    @cached_property
    def adt_mask(self) -> np.ndarray:
        return (self.adata.var["feature_types"].astype(str) == "ADT").to_numpy()

    @cached_property
    def counts(self) -> sp.csr_matrix:
        """UMI counts thô (layers['counts']), mọi modality."""
        return sp.csr_matrix(self.adata.layers["counts"])

    @cached_property
    def X(self) -> sp.csr_matrix:
        """Ma trận `X` do nhà cung cấp dữ liệu xử lý sẵn (KHÔNG dùng làm đầu vào mô hình)."""
        return sp.csr_matrix(self.adata.X)

    @cached_property
    def counts_gex(self) -> sp.csr_matrix:
        return self.counts[:, self.gex_mask]

    @cached_property
    def counts_adt(self) -> sp.csr_matrix:
        return self.counts[:, self.adt_mask]

    @cached_property
    def X_adt(self) -> sp.csr_matrix:
        return self.X[:, self.adt_mask]

    @cached_property
    def gex_names(self) -> pd.Index:
        return self.adata.var_names[self.gex_mask]

    @cached_property
    def adt_names(self) -> pd.Index:
        return self.adata.var_names[self.adt_mask]

    def scope_mask(self, scope: str) -> np.ndarray:
        """Mặt nạ tế bào theo phạm vi: 'all' | 'train' (7 donor train) | 'val' | 'test'.

        Thống kê nào có thể ảnh hưởng quyết định tiền xử lý (HVG, ngưỡng, lớp) phải dùng 'train'
        để donor 13272/28045 không tham gia quyết định (protocol §3.2, §8.3).
        """
        if scope == "all":
            return np.ones(self.adata.n_obs, dtype=bool)
        if scope not in SPLIT_VI:
            raise ValueError(f"scope không hợp lệ: {scope!r}")
        return (self.split == scope).to_numpy()


@dataclass
class Check:
    name: str
    passed: bool
    detail: str


@dataclass
class EDAResult:
    """Đầu ra chuẩn của một bước. Dùng các hàm add_* thay vì sửa dict trực tiếp."""

    tables: dict[str, pd.DataFrame] = field(default_factory=dict)
    figures: dict[str, Any] = field(default_factory=dict)  # name -> matplotlib Figure
    captions: dict[str, str] = field(default_factory=dict)
    checks: list[Check] = field(default_factory=list)
    findings: list[str] = field(default_factory=list)

    def add_table(self, name: str, df: pd.DataFrame) -> None:
        self.tables[name] = df

    def add_figure(self, name: str, fig, caption: str) -> None:
        """caption: chú thích tiếng Việt — hình cho thấy gì, đọc thế nào, kỳ vọng nếu dữ liệu hợp lệ."""
        self.figures[name] = fig
        self.captions[name] = caption

    def add_check(self, name: str, passed: bool, detail: str) -> None:
        """Kiểm chứng tự động: điều kiện PHẢI đúng nếu dữ liệu/phép tính hợp lệ."""
        self.checks.append(Check(name, bool(passed), detail))

    def add_finding(self, text: str) -> None:
        """Nhận xét có số liệu cụ thể, sinh tự động từ kết quả (không viết cứng con số)."""
        self.findings.append(text)


class EDAStep:
    name: str = ""
    title: str = ""
    default_params: dict = {}

    def __init__(self, **params):
        unknown = set(params) - set(self.default_params)
        if unknown:
            raise ValueError(f"[{self.name}] tham số không hợp lệ: {sorted(unknown)}")
        self.params = {**self.default_params, **params}

    def run(self, ctx: EDAContext) -> EDAResult:  # pragma: no cover - interface
        raise NotImplementedError


def lognorm(counts, target_sum: float = 1e4):
    """RNA: normalize_total (tổng mỗi tế bào = target_sum, tính trên mọi gene được truyền vào) rồi log1p.

    Dùng scanpy; trả CSR mới, không sửa đầu vào. Proposal §5.1.
    """
    import anndata as ad
    import scanpy as sc

    x = sc.pp.normalize_total(ad.AnnData(sp.csr_matrix(counts, dtype=np.float32)), target_sum=target_sum, inplace=False)["X"]
    return sc.pp.log1p(sp.csr_matrix(x))


def clr(adt_counts) -> np.ndarray:
    """ADT CLR theo proposal §5.1: log(x+1) trừ trung bình log(x+1) của tế bào đó trên mọi protein. Trả dense."""
    x = np.log1p(np.asarray(adt_counts.toarray() if sp.issparse(adt_counts) else adt_counts, dtype=np.float64))
    return x - x.mean(axis=1, keepdims=True)


REGISTRY: dict[str, type[EDAStep]] = {}


def register(cls: type[EDAStep]) -> type[EDAStep]:
    if not cls.name or cls.name in REGISTRY:
        raise ValueError(f"tên bước EDA rỗng hoặc trùng: {cls.name!r}")
    REGISTRY[cls.name] = cls
    return cls


def save_result(step: EDAStep, result: EDAResult, ctx: EDAContext, docs_dir: Path = DOCS_DIR) -> Path:
    """Ghi tables/*.csv, figures/*.png và report.md vào <out_dir>/<step.name>/."""
    import matplotlib.pyplot as plt

    d = ctx.out_dir / step.name
    (d / "tables").mkdir(parents=True, exist_ok=True)
    (d / "figures").mkdir(parents=True, exist_ok=True)

    for name, df in result.tables.items():
        df.to_csv(d / "tables" / f"{name}.csv", index=False, encoding="utf-8-sig")
    for name, fig in result.figures.items():
        fig.savefig(d / "figures" / f"{name}.png", dpi=150, bbox_inches="tight")
        plt.close(fig)

    doc = docs_dir / f"{step.name}.md"
    theory = doc.read_text(encoding="utf-8").strip() if doc.exists() else f"> THIẾU `{doc.relative_to(ROOT)}`."
    n_pass = sum(c.passed for c in result.checks)
    lines = [
        f"# {step.title}",
        "",
        f"Bước `{step.name}` · {ctx.adata.n_obs:,} tế bào × {ctx.adata.n_vars:,} đặc trưng · seed {ctx.seed}",
        f"· tham số: `{step.params}`",
        "",
        "## Lý thuyết và phương pháp",
        "",
        theory,
        "",
        f"## Kiểm chứng tự động ({n_pass}/{len(result.checks)} đạt)",
        "",
        "| Kiểm tra | Kết quả | Chi tiết |",
        "|---|---|---|",
        *[f"| {c.name} | {'ĐẠT' if c.passed else 'KHÔNG ĐẠT'} | {c.detail} |" for c in result.checks],
        "",
        "## Phát hiện",
        "",
        *[f"- {f}" for f in result.findings],
        "",
        "## Hình",
        "",
    ]
    for name in result.figures:
        lines += [f"### {name}", "", f"![{name}](figures/{name}.png)", "", result.captions[name], ""]
    lines += ["## Bảng", "", *[f"- [`{n}.csv`](tables/{n}.csv)" for n in result.tables], ""]
    (d / "report.md").write_text("\n".join(lines), encoding="utf-8")
    return d


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 23), b""):
            h.update(block)
    return h.hexdigest()


def run_step(step: EDAStep, get_ctx, out_dir: Path, data_key: str, docs_dir: Path = DOCS_DIR):
    """Chạy một bước có checkpoint; trả (checks, [png], cached).

    Khóa = sha256(dữ liệu, tên bước, tham số, mã nguồn bước + base.py + plots.py, docs). Trùng khóa với
    <out_dir>/<step>/checkpoint.json và đủ file hình thì bỏ qua, dùng lại kết quả đã lưu; `get_ctx()` chỉ
    được gọi khi phải chạy (nạp dữ liệu lười).
    """
    d = out_dir / step.name
    ck = d / "checkpoint.json"
    sources = [Path(inspect.getsourcefile(type(step))), Path(__file__), Path(__file__).with_name("plots.py"),
               docs_dir / f"{step.name}.md"]
    payload = [data_key, step.name, step.params, [p.read_text(encoding="utf-8") if p.exists() else "" for p in sources]]
    key = hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()
    if ck.exists():
        saved = json.loads(ck.read_text(encoding="utf-8"))
        figs = [ROOT / f for f in saved["figures"]]
        if saved["key"] == key and all(f.exists() for f in figs):
            return [Check(**c) for c in saved["checks"]], figs, True

    ctx = get_ctx()
    res = step.run(ctx)
    save_result(step, res, ctx, docs_dir)
    figs = sorted(d.glob("figures/*.png"))
    ck.write_text(json.dumps({"key": key, "checks": [asdict(c) for c in res.checks],
                              "figures": [str(f.relative_to(ROOT)) for f in figs]}, ensure_ascii=False, indent=1),
                  encoding="utf-8")
    return res.checks, figs, False
