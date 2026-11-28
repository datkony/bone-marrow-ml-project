"""Giai đoạn EDA: chạy các bước trong configs/eda.yaml qua interface chung, có checkpoint; gọi từ src/main.py."""

import time

import yaml

from .base import REGISTRY, ROOT, EDAContext, run_step

CONFIG = ROOT / "configs" / "eda.yaml"


def run_eda(get_adata, data_key: str) -> dict:
    """Chạy eda.steps; trả {bước: {checks_failed, cached, seconds, figures}}. Dữ liệu chỉ nạp khi có bước phải chạy."""
    import matplotlib

    matplotlib.use("Agg")
    cfg = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))["eda"]
    missing = [s for s in cfg["steps"] if s not in REGISTRY]
    if missing:
        raise SystemExit(f"Bước chưa đăng ký: {missing}. Có: {sorted(REGISTRY)}")

    out_dir, ctx = ROOT / cfg["out_dir"], {}

    def get_ctx():  # một EDAContext dùng chung để cache ma trận giữa các bước
        if not ctx:
            ctx["c"] = EDAContext(adata=get_adata(), out_dir=out_dir, seed=cfg["seed"])
        return ctx["c"]

    summary = ["# Tóm tắt EDA", "", "| Bước | Kiểm chứng đạt | Checkpoint | Báo cáo |", "|---|---|---|---|"]
    results = {}
    for name in cfg["steps"]:
        step = REGISTRY[name](**(cfg.get("params") or {}).get(name, {}))
        t0 = time.time()
        checks, figs, cached = run_step(step, get_ctx, out_dir, data_key)
        fails = [c for c in checks if not c.passed]
        n_ok = len(checks) - len(fails)
        print(f"[{name}] {n_ok}/{len(checks)} kiểm chứng đạt, "
              f"{'checkpoint, bỏ qua' if cached else f'{time.time() - t0:.1f}s'} -> {(out_dir / name).relative_to(ROOT)}")
        for c in fails:
            print(f"   KHÔNG ĐẠT: {c.name}: {c.detail}")
        summary.append(f"| `{name}` | {n_ok}/{len(checks)} | {'có' if cached else 'mới chạy'} | [{name}/report.md]({name}/report.md) |")
        results[name] = {"checks_failed": len(fails), "cached": cached, "seconds": round(time.time() - t0, 1),
                         "figures": [str(f.relative_to(ROOT)) for f in figs]}

    (out_dir / "SUMMARY.md").write_text("\n".join(summary) + "\n", encoding="utf-8")
    return results
