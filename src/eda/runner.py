"""Chạy các bước EDA đã đăng ký qua interface chung; dùng bởi scripts/run_eda.py và src/main.py."""

import time
from pathlib import Path

import yaml

from .base import REGISTRY, EDAContext, save_result

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "configs" / "eda.yaml"


def run_eda(config=DEFAULT_CONFIG, steps=None, data=None, out=None) -> int:
    """Chạy `steps` (mặc định: eda.steps trong config). Trả số kiểm chứng KHÔNG ĐẠT."""
    import anndata as ad
    import matplotlib

    matplotlib.use("Agg")

    cfg = yaml.safe_load(open(config, encoding="utf-8"))["eda"]
    steps = steps or cfg["steps"]
    missing = [s for s in steps if s not in REGISTRY]
    if missing:
        raise SystemExit(f"Bước chưa đăng ký: {missing}. Có: {sorted(REGISTRY)}")

    data_path = Path(data or ROOT / cfg["data_path"])
    out_dir = Path(out or ROOT / cfg["out_dir"])
    print(f"Đọc {data_path} ...")
    ctx = EDAContext(adata=ad.read_h5ad(data_path), out_dir=out_dir, seed=cfg["seed"])
    print(f"  {ctx.adata.n_obs:,} tế bào × {ctx.adata.n_vars:,} đặc trưng")

    summary = ["# Tóm tắt EDA", "", "| Bước | Kiểm chứng đạt | Thời gian (s) | Báo cáo |", "|---|---|---|---|"]
    n_fail = 0
    for name in steps:
        step = REGISTRY[name](**(cfg.get("params") or {}).get(name, {}))
        t0 = time.time()
        res = step.run(ctx)
        d = save_result(step, res, ctx)
        dt = time.time() - t0
        fails = [c for c in res.checks if not c.passed]
        n_fail += len(fails)
        n_ok = len(res.checks) - len(fails)
        print(f"[{name}] {n_ok}/{len(res.checks)} kiểm chứng đạt, {dt:.1f}s -> {d}")
        for c in fails:
            print(f"   KHÔNG ĐẠT: {c.name}: {c.detail}")
        summary.append(f"| `{name}` | {n_ok}/{len(res.checks)} | {dt:.1f} | [{name}/report.md]({name}/report.md) |")

    (out_dir / "SUMMARY.md").write_text("\n".join(summary) + "\n", encoding="utf-8")
    return n_fail
