"""Chạy một tập phân loại (một notebook Kaggle) với cấu hình đặt ngay trong notebook.

`run_classification_set` nhận ghi đè tham số của `configs/classification.yaml`, chạy
`ClassificationStep` rồi gọi `save_result` ngay để bảng/hình/báo cáo được lưu trước khi
sang tập kế tiếp; mỗi tập ghi vào một thư mục riêng `<out_dir>/<name>/classification/`
(nên không ghi đè hay xoá kết quả của notebook khác). Artefact từng seed/lưới cũng được
`ClassificationStep` ghi ngay trong lúc chạy (`seeds/<split_name>/`).

Chỉ dùng numpy/scipy/pandas/scikit-learn/joblib/anndata/scanpy/matplotlib/pyyaml:
không nạp `src.main` hay torch/scvi (embedding totalVI đã có sẵn dạng .npz).
"""

from __future__ import annotations

import copy
import time
from pathlib import Path

import anndata as ad
import matplotlib
import yaml

matplotlib.use("Agg")
from src.classification.step import CONFIG, ClassificationStep
from src.eda.base import ROOT, EDAContext, save_result
from src.system import utf8_stdout

DATA_CONFIG = ROOT / "configs" / "data.yml"


def default_params() -> dict:
    """Bản sao sâu của `configs/classification.yaml` (section `classification`)."""
    return copy.deepcopy(yaml.safe_load(CONFIG.read_text(encoding="utf-8"))["classification"])


def set_params(*, protocols, representations, models, representations_by_protocol=None,
               random_ratios=None, random_seeds=None, extra=None) -> dict:
    """Tạo tham số cho `ClassificationStep`: chọn protocol/biểu diễn/mô hình/split, giữ phần còn lại."""
    p = default_params()
    p["protocols"] = list(protocols)
    p["representations"] = list(representations)
    p["representations_by_protocol"] = (
        {k: list(v) for k, v in representations_by_protocol.items()}
        if representations_by_protocol is not None
        else {pr: list(representations) for pr in protocols}
    )
    if random_ratios is not None:
        p["random_ratios"] = list(random_ratios)
    if random_seeds is not None:
        p["random_seeds"] = [int(s) for s in random_seeds]
    enabled = set(models)
    for m, c in p["models"].items():
        c["enabled"] = m in enabled
    for k, v in (extra or {}).items():
        if isinstance(v, dict) and isinstance(p.get(k), dict):
            for kk, vv in v.items():
                if isinstance(vv, dict) and isinstance(p[k].get(kk), dict):
                    p[k][kk].update(vv)
                else:
                    p[k][kk] = vv
        else:
            p[k] = v
    return p


def run_classification_set(name: str, params: dict, *, adata=None, out_dir=None):
    """Chạy một tập, lưu kết quả ngay; trả (ctx, EDAResult)."""
    utf8_stdout()
    t0 = time.perf_counter()
    if adata is None:
        raw_path = ROOT / yaml.safe_load(DATA_CONFIG.read_text(encoding="utf-8"))["data"]["raw_path"]
        print(f"Đọc {raw_path} ...", flush=True)
        adata = ad.read_h5ad(raw_path)
    out = Path(out_dir) if out_dir is not None else ROOT / "results" / "sets" / name
    ctx = EDAContext(adata=adata, out_dir=out, seed=int(params["seed"]))
    step = ClassificationStep(**params)
    res = step.run(ctx)
    d = save_result(step, res, ctx)
    print(f"[xong] {name}: {time.perf_counter() - t0:.0f}s -> {d}", flush=True)
    return ctx, res
