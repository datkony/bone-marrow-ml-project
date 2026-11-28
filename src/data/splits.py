"""
Chia dữ liệu theo project_protocol.md (§2–6, §9.2); cấu hình: configs/splits.yaml; lý thuyết: docs/splits.md.

Kịch bản: (1) donor-held-out 7/1/1; (2) donor CV trong 7 donor train (StratifiedGroupKFold, fallback GroupKFold);
(3) tập lớp C_train^(f) theo fold (m_f) và C_train cuối (m = q_max + 2); (4) random split 3 tỷ lệ × 3 seed trên
7 donor train ∩ C_train, kèm StratifiedKFold bên trong random train.

Đầu ra (results/splits/): tables/assignments.csv — mỗi tế bào một dòng (cell_id, donor_part); cột `donor_cv_fold` và mỗi cột random
`<RATIO>_s<seed>`: "" = ngoài pool, "V" = validation, "0/1/2" = fold CV (trong random train) chứa tế bào đó.
Manifest bất biến: chạy lại cho hash khác manifest đã lưu thì dừng, không ghi đè (§9.2).
"""

from __future__ import annotations

import hashlib

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold, StratifiedKFold, train_test_split

from src.eda.base import ROOT, EDAContext, EDAResult, EDAStep, run_step
from src.eda.plots import BLUE, LINE_C, OKABE, heatmap_text, suptitle

CONFIG = ROOT / "configs" / "splits.yaml"
OUT_DIR = ROOT / "results"


def _sha(df: pd.DataFrame) -> str:
    return hashlib.sha256(df.to_csv(index=False).encode()).hexdigest()


def _support(y: np.ndarray, donor: np.ndarray) -> pd.Series:
    """N_d,c: số donor có ≥ 1 tế bào của lớp c (chỉ trên các tế bào truyền vào)."""
    return pd.crosstab(y, donor).gt(0).sum(axis=1)


class SplitStep(EDAStep):
    name = "splits"
    title = "Chia dữ liệu train / validation / test theo protocol"
    default_params = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))["splits"]

    def run(self, ctx: EDAContext) -> EDAResult:
        res, p = EDAResult(), self.params
        y = ctx.obs["cell_type"].astype(str).to_numpy()
        donor, part = ctx.donor.to_numpy(), ctx.split.to_numpy()
        a = pd.DataFrame({"cell_id": ctx.adata.obs_names.astype(str), "donor": donor, "cell_type": y, "donor_part": part})

        self._donor_partition(res, a)
        tr = part == "train"
        fold, q_max, splitter = self._donor_cv(y[tr], donor[tr])
        a["donor_cv_fold"] = ""
        a.loc[tr, "donor_cv_fold"] = fold.astype(str)
        self._fold_classes(res, y[tr], donor[tr], fold)
        c_train = self._lock_classes(res, a, q_max)

        pool = tr & np.isin(y, c_train)
        rows = [self._random(res, a, y, pool, name, ts, seed)
                for name, ts in p["random_ratios"].items() for seed in p["random_seeds"]]
        res.add_table("random_split_summary", pd.DataFrame(rows))

        self._manifest(res, a, splitter, q_max, c_train)
        self._fig_donor_cv(res, a[tr])
        self._fig_strat(res, a, y)
        return res

    # ---------- kịch bản 1: donor 7/1/1 ----------
    def _donor_partition(self, res, a):
        sets = a.groupby("donor_part")["donor"].agg(lambda s: set(s.unique()))
        disjoint = all(not (sets[i] & sets[j]) for i in sets.index for j in sets.index if i < j)
        res.add_check("Donor không lặp giữa train/val/test", disjoint, str({k: sorted(v) for k, v in sets.items()}))
        res.add_check("Mọi tế bào thuộc đúng một phần donor", (a.donor_part != "none").all(),
                      f"{(a.donor_part == 'none').sum()} tế bào ngoài protocol")
        tab = a.groupby("donor_part").agg(n_cells=("cell_id", "size"), n_donors=("donor", "nunique"),
                                          n_classes=("cell_type", "nunique")).reset_index()
        res.add_table("donor_partition", tab)
        res.add_finding("Donor 7/1/1: " + ", ".join(f"{r.donor_part} {r.n_cells:,} tế bào" for r in tab.itertuples()) + ".")

    # ---------- kịch bản 2: donor CV ----------
    def _donor_cv(self, y, g):
        k, seed, X = self.params["cv_folds"], self.params["donor_cv_seed"], np.zeros(len(y))
        try:
            splits, splitter = list(StratifiedGroupKFold(k, shuffle=True, random_state=seed).split(X, y, g)), "StratifiedGroupKFold"
        except ValueError:
            splits, splitter = list(GroupKFold(k).split(X, y, g)), "GroupKFold"
        fold = np.empty(len(y), int)
        for f, (_, va) in enumerate(splits):
            fold[va] = f
        q_max = max(len(set(g[va])) for _, va in splits)
        return fold, q_max, splitter

    def _fold_classes(self, res, y, g, fold):
        rows = []
        for f in np.unique(fold):
            fit, val = fold != f, fold == f
            n_dc = _support(y[fit], g[fit])  # chỉ nhãn fold-train
            for m in self.params["m_f"]:
                c_f = n_dc.index[n_dc >= m]
                rows.append({"fold": f, "m_f": m, "val_donors": ",".join(sorted(set(g[val]))),
                             "n_classes": len(c_f), "n_fit_cells_in_C": int(np.isin(y[fit], c_f).sum()),
                             "coverage_val_cells": np.isin(y[val], c_f).mean(),
                             "classes_excluded": "; ".join(sorted(set(y) - set(c_f)))})
        t = pd.DataFrame(rows)
        res.add_table("donor_cv_class_sets", t)
        groups_ok = t.groupby("fold").val_donors.first().str.split(",").explode().is_unique
        res.add_check("Mỗi donor train nằm trong fold-validation của đúng một fold", groups_ok, "nhóm theo DonorID")
        main = t[t.m_f == self.params["m_f"][0]]
        res.add_finding(f"Donor CV (m_f={self.params['m_f'][0]}): coverage tế bào fold-val "
                        f"{main.coverage_val_cells.min():.1%}–{main.coverage_val_cells.max():.1%}.")

    # ---------- kịch bản 3: khóa C_train ----------
    def _lock_classes(self, res, a, q_max) -> list[str]:
        tr = a[a.donor_part == "train"]
        n_dc, m = _support(tr.cell_type.to_numpy(), tr.donor.to_numpy()), q_max + 2
        cells = pd.crosstab(a.cell_type, a.donor_part)
        t = pd.DataFrame({"cell_type": cells.index, "N_dc_train": n_dc.reindex(cells.index, fill_value=0).to_numpy()})
        t["in_C_train"] = t.N_dc_train >= m
        t = t.join(cells.reset_index(drop=True)).sort_values(["in_C_train", "N_dc_train"], ascending=False)
        res.add_table("class_benchmark", t)
        c_train = sorted(t.cell_type[t.in_C_train])
        kept = cells.loc[c_train].sum()
        res.add_finding(f"q_max = {q_max} ⇒ m = {m}: C_train có {len(c_train)}/{len(t)} lớp; tế bào giữ lại "
                        + ", ".join(f"{k} {v:,}" for k, v in kept.items()) + ".")
        return c_train

    # ---------- kịch bản 4: random split ----------
    def _random(self, res, a, y, pool, name, ts, seed) -> dict:
        col, idx = f"{name}_s{seed}", np.flatnonzero(pool)
        a[col] = ""
        row = {"config": col, "test_size": ts, "seed": seed, "status": "ok"}
        try:
            fit, val = train_test_split(idx, test_size=ts, stratify=y[idx], random_state=seed)
        except ValueError as e:  # protocol §4.3: dừng cấu hình, ghi lỗi, không tự bỏ lớp
            row["status"] = f"stratify lỗi: {e}"
            res.add_check(f"{col}: chia phân tầng khả thi", False, row["status"])
            return row
        a.loc[val, col] = "V"
        k = self.params["cv_folds"]
        for f, (_, v) in enumerate(StratifiedKFold(k, shuffle=True, random_state=seed).split(fit, y[fit])):
            a.loc[fit[v], col] = str(f)
        pt, pv = pd.Series(y[fit]).value_counts(normalize=True), pd.Series(y[val]).value_counts(normalize=True)
        diff = pt.sub(pv, fill_value=0).abs().max()
        min_fit = pd.Series(y[fit]).value_counts().min()
        row |= {"n_train": len(fit), "n_val": len(val), "n_classes_train": pt.size, "n_classes_val": pv.size,
                "min_class_train": int(min_fit), "max_prop_diff": diff,
                "heldout_donor_cells": int((a.donor_part.to_numpy()[np.r_[fit, val]] != "train").sum())}
        res.add_check(f"{col}: không có tế bào donor val/test", row["heldout_donor_cells"] == 0, "pool = 7 donor train")
        res.add_check(f"{col}: phân tầng giữ tỷ lệ lớp", diff <= self.params["max_prop_diff"] and pt.size == pv.size,
                      f"max|Δp| = {diff:.4f}; lớp train/val = {pt.size}/{pv.size}; lớp nhỏ nhất train = {min_fit}")
        return row

    # ---------- manifest (§9.2) ----------
    def _manifest(self, res, a, splitter, q_max, c_train):
        import sklearn

        out = a.drop(columns=["donor", "cell_type"])  # tra lại được từ dữ liệu gốc theo cell_id

        info = {"protocol_version": self.params["protocol_version"], "donor_cv_splitter": splitter,
                "random_splitter": "train_test_split(stratify=cell_type) + StratifiedKFold",
                "q_max": q_max, "m": q_max + 2, "n_C_train": len(c_train), "sklearn": sklearn.__version__,
                "input_obs_sha256": _sha(a[["cell_id", "donor", "cell_type"]]), "assignments_sha256": _sha(out)}
        old = OUT_DIR / self.name / "tables" / "manifest.csv"
        if old.exists():
            prev = pd.read_csv(old, dtype=str).set_index("key")["value"]
            if prev.get("assignments_sha256") != info["assignments_sha256"]:
                raise RuntimeError(f"Split mới khác manifest đã khóa ({old}); không ghi đè. "
                                   "Lưu phiên bản mới và ghi decision register (protocol §9.2).")
            res.add_check("Tái lập: trùng hash manifest đã lưu", True, info["assignments_sha256"][:16])
        res.add_table("assignments", out)
        res.add_table("manifest", pd.DataFrame({"key": list(info), "value": [str(v) for v in info.values()]}))

    # ---------- hình ----------
    def _fig_donor_cv(self, res, tr):
        t = pd.crosstab(tr.donor_cv_fold, tr.donor)
        fig, ax = plt.subplots(figsize=(8, 2.6))
        im = ax.imshow(t.to_numpy(), cmap="Blues", aspect="auto")
        heatmap_text(ax, im, t.to_numpy())
        ax.set(xticks=range(t.shape[1]), xticklabels=t.columns, yticks=range(t.shape[0]),
               yticklabels=[f"fold {f}" for f in t.index], xlabel="Donor train", ylabel="Fold-validation")
        suptitle(fig, "Donor CV: số tế bào mỗi donor theo fold", len(tr), "train")
        res.add_figure("donor_cv_folds", fig, f"Số tế bào donor train theo fold-validation, n = {len(tr):,}.")

    def _fig_strat(self, res, a, y):
        ratios, seeds = self.params["random_ratios"], self.params["random_seeds"]
        fig, axes = plt.subplots(1, len(ratios), figsize=(4.2 * len(ratios), 4), sharex=True, sharey=True)
        for ax, name in zip(np.atleast_1d(axes), ratios):
            for color, seed in zip(OKABE, seeds):
                col = a[f"{name}_s{seed}"]
                if not col.ne("").any():
                    continue
                pt = pd.Series(y[(~col.isin(["", "V"])).to_numpy()]).value_counts(normalize=True)
                pv = pd.Series(y[(col == "V").to_numpy()]).value_counts(normalize=True).reindex(pt.index, fill_value=0)
                ax.scatter(pt, pv, s=12, color=color, alpha=0.7, label=f"seed {seed}")
            ax.axline((1e-4, 1e-4), (1, 1), color=LINE_C, ls="--", lw=1)
            ax.set(xscale="log", yscale="log", title=name, xlabel="Tỷ lệ lớp ở train")
        np.atleast_1d(axes)[0].set_ylabel("Tỷ lệ lớp ở validation")
        np.atleast_1d(axes)[0].legend(fontsize=8)
        n = int(a[f"{next(iter(ratios))}_s{seeds[0]}"].ne("").sum())
        suptitle(fig, "Random split: tỷ lệ lớp train so với validation", n, "train ∩ C_train")
        res.add_figure("random_stratification", fig, f"Tỷ lệ từng lớp train vs validation, 3 tỷ lệ × 3 seed, pool n = {n:,}.")


def run_splits(get_adata, data_key: str) -> dict:
    """Giai đoạn chia dữ liệu (có checkpoint); trả {"splits": {checks_failed, cached, seconds, figures}}."""
    import time

    step, t0 = SplitStep(), time.time()
    get_ctx = lambda: EDAContext(adata=get_adata(), out_dir=OUT_DIR, seed=step.params["donor_cv_seed"])  # noqa: E731
    checks, figs, cached = run_step(step, get_ctx, OUT_DIR, data_key, docs_dir=ROOT / "docs")
    fails = [c for c in checks if not c.passed]
    print(f"[splits] {len(checks) - len(fails)}/{len(checks)} kiểm chứng đạt"
          f"{', checkpoint, bỏ qua' if cached else ''} -> {(OUT_DIR / step.name).relative_to(ROOT)}")
    for c in fails:
        print(f"   KHÔNG ĐẠT: {c.name}: {c.detail}")
    return {"splits": {"checks_failed": len(fails), "cached": cached, "seconds": round(time.time() - t0, 1),
                       "figures": [str(f.relative_to(ROOT)) for f in figs]}}
