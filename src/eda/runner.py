"""Giai đoạn EDA: chạy các bước trong configs/eda.yaml qua interface chung; gọi từ src/main.py."""

import time

import yaml

from .base import REGISTRY, ROOT, EDAContext, save_result

CONFIG = ROOT / "configs" / "eda.yaml"


def run_eda(adata) -> tuple[int, list]:
    """Chạy eda.steps trên `adata`; trả (số kiểm chứng KHÔNG ĐẠT, danh sách hình .png)."""
    import matplotlib

    matplotlib.use("Agg")
    cfg = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))["eda"]
    missing = [s for s in cfg["steps"] if s not in REGISTRY]
    if missing:
        raise SystemExit(f"Bước chưa đăng ký: {missing}. Có: {sorted(REGISTRY)}")

    out_dir = ROOT / cfg["out_dir"]
    ctx = EDAContext(adata=adata, out_dir=out_dir, seed=cfg["seed"])
    summary = ["# Tóm tắt EDA", "", "| Bước | Kiểm chứng đạt | Thời gian (s) | Báo cáo |", "|---|---|---|---|"]
    n_fail, pngs = 0, []
    for name in cfg["steps"]:
        step = REGISTRY[name](**(cfg.get("params") or {}).get(name, {}))
        t0 = time.time()
        res = step.run(ctx)
        d = save_result(step, res, ctx)
        dt = time.time() - t0
        fails = [c for c in res.checks if not c.passed]
        n_fail += len(fails)
        pngs += sorted(d.glob("figures/*.png"))
        n_ok = len(res.checks) - len(fails)
        print(f"[{name}] {n_ok}/{len(res.checks)} kiểm chứng đạt, {dt:.1f}s -> {d.relative_to(ROOT)}")
        for c in fails:
            print(f"   KHÔNG ĐẠT: {c.name}: {c.detail}")
        summary.append(f"| `{name}` | {n_ok}/{len(res.checks)} | {dt:.1f} | [{name}/report.md]({name}/report.md) |")

    (out_dir / "SUMMARY.md").write_text("\n".join(summary) + "\n", encoding="utf-8")
    return n_fail, pngs
