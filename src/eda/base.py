"""
Interface chung cho mọi bước EDA.

Một bước EDA = một lớp con của `EDAStep`, đăng ký bằng `@register`, có:
  - `name`    : khóa duy nhất, cũng là cờ chọn bước (`--steps name`) và tên thư mục đầu ra;
  - `title`   : tiêu đề tiếng Việt cho báo cáo;
  - `default_params` : tham số mặc định; ghi đè bằng `configs/eda.yaml` (eda.params.<name>);
  - `run(ctx) -> EDAResult` : chỉ tính toán và trả kết quả, KHÔNG tự ghi file.

Lý thuyết KHÔNG nằm trong code: mỗi bước có `docs/eda/<name>.md` (mục đích, lý thuyết/công thức,
cách thực hiện, cách kiểm chứng, cách đọc hình, hạn chế); `save_result` nhúng file đó vào report.md.

Phép tính chuẩn dùng thư viện (scanpy, scipy.stats, sklearn, numpy), không tự viết lại.
Biến đổi dùng chung (lognorm, clr) đặt ở đây để mọi bước dùng cùng một cài đặt.

Đổi phương pháp = đổi cờ/tham số: runner chỉ gọi `REGISTRY[name](**params).run(ctx)`
rồi `save_result(...)`, nên mọi bước (cũ hay mới) đều đi qua cùng một đường ống.
Thêm phương pháp mới = thêm một file trong `src/eda/` có lớp `@register`; không sửa runner.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import scipy.sparse as sp

ROOT = Path(__file__).resolve().parents[2]
DOCS_DIR = ROOT / "docs" / "eda"

# Donor split đã khóa trong project_protocol.md §2.
TRAIN_DONORS = ("10886", "11466", "12710", "15078", "16710", "18303", "19593")
VAL_DONOR = "13272"
TEST_DONOR = "28045"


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
    def X_gex(self) -> sp.csr_matrix:
        return self.X[:, self.gex_mask]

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
        if scope == "train":
            return self.donor.isin(TRAIN_DONORS).to_numpy()
        if scope == "val":
            return (self.donor == VAL_DONOR).to_numpy()
        if scope == "test":
            return (self.donor == TEST_DONOR).to_numpy()
        raise ValueError(f"scope không hợp lệ: {scope!r}")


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


def save_result(step: EDAStep, result: EDAResult, ctx: EDAContext) -> Path:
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

    doc = DOCS_DIR / f"{step.name}.md"
    theory = doc.read_text(encoding="utf-8").strip() if doc.exists() else f"> THIẾU `docs/eda/{step.name}.md`."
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
