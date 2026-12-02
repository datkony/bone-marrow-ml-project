"""Runner chung cho mọi giai đoạn: chạy danh sách bước qua `run_step` (có checkpoint), in kết quả, ghi SUMMARY.md."""

import time
from pathlib import Path

import yaml

from .base import DOCS_DIR, REGISTRY, ROOT, EDAContext, EDAStep, run_step


def run_steps(stage: str, steps: list[EDAStep], out_dir: Path, get_adata, data_key: str,
              docs_dir: Path = DOCS_DIR, seed: int = 30) -> dict:
    """Trả {bước: {checks_failed, cached, seconds, figures}}. Dữ liệu chỉ nạp khi có bước phải chạy."""
    import matplotlib

    matplotlib.use("Agg")
    ctx = {}

    def get_ctx():  # một EDAContext dùng chung trong giai đoạn (cache ma trận/kết quả trung gian giữa các bước)
        if not ctx:
            ctx["c"] = EDAContext(adata=get_adata(), out_dir=out_dir, seed=seed)
        return ctx["c"]

    summary = [f"# Tóm tắt giai đoạn {stage}", "", "| Bước | Kiểm chứng đạt | Checkpoint | Báo cáo |", "|---|---|---|---|"]
    results = {}
    for step in steps:
        t0 = time.time()
        checks, figs, cached = run_step(step, get_ctx, out_dir, data_key, docs_dir)
        fails = [c for c in checks if not c.passed]
        n_ok = len(checks) - len(fails)
        print(f"[{step.name}] {n_ok}/{len(checks)} kiểm chứng đạt, "
              f"{'checkpoint, bỏ qua' if cached else f'{time.time() - t0:.1f}s'} -> {(out_dir / step.name).relative_to(ROOT).as_posix()}")
        for c in fails:
            print(f"   KHÔNG ĐẠT: {c.name}: {c.detail}")
        summary.append(f"| `{step.name}` | {n_ok}/{len(checks)} | {'có' if cached else 'mới chạy'} | "
                       f"[{step.name}/report.md]({step.name}/report.md) |")
        results[step.name] = {"checks_failed": len(fails), "cached": cached, "seconds": round(time.time() - t0, 1),
                              "figures": [f.relative_to(ROOT).as_posix() for f in figs]}
    (out_dir / f"SUMMARY_{stage}.md").write_text("\n".join(summary) + "\n", encoding="utf-8")
    return results


def run_eda(get_adata, data_key: str) -> dict:
    """Giai đoạn EDA: các bước trong configs/eda.yaml (eda.steps, eda.params)."""
    cfg = yaml.safe_load((ROOT / "configs" / "eda.yaml").read_text(encoding="utf-8"))["eda"]
    missing = [s for s in cfg["steps"] if s not in REGISTRY]
    if missing:
        raise SystemExit(f"Bước chưa đăng ký: {missing}. Có: {sorted(REGISTRY)}")
    steps = [REGISTRY[s](**(cfg.get("params") or {}).get(s, {})) for s in cfg["steps"]]
    return run_steps("eda", steps, ROOT / cfg["out_dir"], get_adata, data_key, seed=cfg["seed"])
