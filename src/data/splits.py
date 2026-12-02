"""
Chia dữ liệu theo Proposal_hoan_thien_ke_hoach_va_phan_cong3.md; cấu hình: configs/splits.yaml; lý thuyết: docs/splits.md.

Kịch bản: (§4) phạm vi 33 lớp có mặt ở ≥ 7/9 donor; (§6 Bảng 2) donor 7/1/1; (§6) GroupKFold 3 fold trên 7 donor
train; (§6) random split phân tầng theo cell_type, 4:1 / 7:3 / 6:4 × 3 seed, kèm CV trong train.

Đầu ra (results/splits/tables/assignments.csv), mỗi tế bào một dòng: `in_scope`, `donor_part`, `donor_cv_fold`,
và mỗi cột random `<RATIO>_s<seed>`: "" = ngoài phạm vi lớp, "V" = validation, "0/1/2" = fold CV trong train.
"""

from __future__ import annotations

import hashlib

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from sklearn.model_selection import GroupKFold, StratifiedKFold, train_test_split

from src.eda.base import ROOT, EDAContext, EDAResult, EDAStep
from src.eda.plots import LINE_C, OKABE, heatmap_text, suptitle

CONFIG = ROOT / "configs" / "splits.yaml"


def _sha(df: pd.DataFrame) -> str:
    return hashlib.sha256(df.to_csv(index=False).encode()).hexdigest()


class SplitStep(EDAStep):
    name = "splits"
    title = "Chia dữ liệu train / validation / test"
    default_params = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))["splits"]

    def run(self, ctx: EDAContext) -> EDAResult:
        res = EDAResult()
        y = ctx.obs["cell_type"].astype(str).to_numpy()
        donor, part = ctx.donor.to_numpy(), ctx.split.to_numpy()
        scope = self._class_scope(res, y, donor)
        a = pd.DataFrame({"cell_id": ctx.adata.obs_names.astype(str), "in_scope": np.isin(y, scope),
                          "donor_part": part, "donor_cv_fold": ""})

        self._donor_partition(res, a, y, donor, scope)
        self._donor_cv(res, a, y, donor, scope)
        rows = [self._random(res, a, y, name, ts, seed)
                for name, ts in self.params["random_ratios"].items() for seed in self.params["random_seeds"]]
        res.add_table("random_split_summary", pd.DataFrame(rows))
        self._manifest(res, a, y, donor, scope)
        self._fig_donor_cv(res, a, donor)
        self._fig_strat(res, a, y)
        self._interpret(res)
        return res

    # §4: phạm vi lớp
    def _class_scope(self, res, y, donor) -> list[str]:
        n_donors = pd.crosstab(y, donor).gt(0).sum(axis=1)
        k = self.params["class_scope_min_donors"]
        scope = sorted(n_donors.index[n_donors >= k])
        t = pd.DataFrame({"cell_type": n_donors.index, "n_donors": n_donors.to_numpy(),
                          "n_cells": pd.Series(y).value_counts().reindex(n_donors.index).to_numpy()})
        t["in_scope"] = t.n_donors >= k
        res.add_table("class_scope", t.sort_values(["in_scope", "n_cells"], ascending=False))
        kept = np.isin(y, scope).sum()
        res.add_finding(f"Phạm vi lớp (≥ {k}/{len(set(donor))} donor): {len(scope)}/{len(t)} lớp, "
                        f"{kept:,} tế bào ({kept / len(y):.1%}).")
        return scope

    # §6 Bảng 2: donor 7/1/1
    def _donor_partition(self, res, a, y, donor, scope):
        parts = sorted(set(a.donor_part))
        by_part = {p: set(donor[a.donor_part == p]) for p in parts}
        disjoint = all(not (by_part[i] & by_part[j]) for i in parts for j in parts if i < j)
        res.add_check("Donor không lặp giữa train/val/test", disjoint, str({k: sorted(v) for k, v in by_part.items()}))
        tab = a[a.in_scope].groupby("donor_part").agg(n_cells=("cell_id", "size")).reset_index()
        tab["n_classes"] = [len(set(y[a.in_scope & (a.donor_part == p)])) for p in tab.donor_part]
        res.add_table("donor_partition", tab)
        for r in tab.itertuples():
            res.add_check(f"Tập {r.donor_part} có đủ {len(scope)} lớp (§6 Bảng 2)", r.n_classes == len(scope),
                          f"{r.n_classes} lớp, {r.n_cells:,} tế bào")
        res.add_finding("Donor 7/1/1 trong phạm vi lớp: " + ", ".join(f"{r.donor_part} {r.n_cells:,}" for r in tab.itertuples()) + ".")

    # §6: GroupKFold 3 fold trên 7 donor train
    def _donor_cv(self, res, a, y, donor, scope):
        idx = np.flatnonzero(a.in_scope & (a.donor_part == "train"))
        rows = []
        for f, (fit, val) in enumerate(GroupKFold(self.params["donor_cv_folds"]).split(idx, groups=donor[idx])):
            a.loc[idx[val], "donor_cv_fold"] = str(f)
            rows.append({"fold": f, "val_donors": ",".join(sorted(set(donor[idx[val]]))), "n_fit": len(fit),
                         "n_val": len(val), "classes_fit": len(set(y[idx[fit]])), "classes_val": len(set(y[idx[val]]))})
        t = pd.DataFrame(rows)
        res.add_table("donor_cv_folds", t)
        res.add_check("Mỗi donor train nằm ở fold-validation của đúng một fold",
                      t.val_donors.str.split(",").explode().is_unique, "GroupKFold theo DonorID")
        res.add_finding(f"Độ phủ lớp mỗi fold (§6): fold-val có {t.classes_val.min()}–{t.classes_val.max()}/{len(scope)} lớp.")

    # §6: random split phân tầng + CV trong train
    def _random(self, res, a, y, name, ts, seed) -> dict:
        col, idx = f"{name}_s{seed}", np.flatnonzero(a.in_scope)
        a[col] = ""
        row = {"config": col, "test_size": ts, "seed": seed}
        try:
            fit, val = train_test_split(idx, test_size=ts, stratify=y[idx], random_state=seed)
        except ValueError as e:
            res.add_check(f"{col}: chia phân tầng khả thi", False, str(e))
            return row | {"status": f"lỗi: {e}"}
        a.loc[val, col] = "V"
        cv = StratifiedKFold(self.params["random_cv_folds"], shuffle=True, random_state=seed)
        for f, (_, v) in enumerate(cv.split(fit, y[fit])):
            a.loc[fit[v], col] = str(f)
        pt, pv = (pd.Series(y[i]).value_counts(normalize=True) for i in (fit, val))
        diff = pt.sub(pv, fill_value=0).abs().max()
        res.add_check(f"{col}: phân tầng giữ tỷ lệ lớp", diff <= self.params["max_prop_diff"] and pt.size == pv.size,
                      f"max|Δp| = {diff:.4f}; lớp train/val = {pt.size}/{pv.size}")
        return row | {"status": "ok", "n_train": len(fit), "n_val": len(val), "max_prop_diff": diff}

    # §6: lưu seed, checksum, danh sách lớp, mã tế bào từng split
    def _manifest(self, res, a, y, donor, scope):
        import sklearn

        obs = pd.DataFrame({"cell_id": a.cell_id, "donor": donor, "cell_type": y})
        info = {"donor_cv_splitter": "GroupKFold", "random_splitter": "train_test_split(stratify) + StratifiedKFold",
                "n_classes_scope": len(scope), "sklearn": sklearn.__version__,
                "input_obs_sha256": _sha(obs), "assignments_sha256": _sha(a)}
        res.add_table("assignments", a)
        res.add_table("manifest", pd.DataFrame({"key": list(info), "value": [str(v) for v in info.values()]}))

    def _interpret(self, res):
        """Ý nghĩa kết quả, sinh từ các bảng đã tính."""
        sc = res.tables["class_scope"]
        out = sc[~sc.in_scope]
        res.add_interpretation(f"Loại {len(out)} lớp hiếm phủ ít donor chỉ mất {out.n_cells.sum() / sc.n_cells.sum():.1%} tế bào: "
                               "kết quả chỉ có giá trị cho 33 lớp này và là benchmark khám phá vì dùng nhãn cả 9 donor (§4).")
        dp = res.tables["donor_partition"].set_index("donor_part").n_cells
        res.add_interpretation(f"Validation ({dp['val']:,}) và test ({dp['test']:,}) mỗi tập chỉ một donor: điểm donor split là điểm trên "
                               "đúng donor đó, không đại diện cho mọi donor mới (§6).")
        cv = res.tables["donor_cv_folds"]
        res.add_interpretation(f"Fold-validation lớn nhất gấp {cv.n_val.max() / cv.n_val.min():.1f} lần fold nhỏ nhất (GroupKFold giữ nguyên "
                               "donor): độ tin cậy điểm từng fold khác nhau, nên báo cáo cả điểm từng fold và độ phân tán (§6).")
        rs = res.tables["random_split_summary"]
        res.add_interpretation(f"Phân tầng giữ tỷ lệ lớp gần như tuyệt đối (max|Δp| ≤ {rs.max_prop_diff.max():.4f}): khác biệt giữa 4:1, 7:3, 6:4 "
                               "chủ yếu do lượng dữ liệu train, không do thành phần lớp.")
        res.add_interpretation("Random split để tế bào cùng donor ở cả train và validation: dự kiến điểm lạc quan hơn donor split; "
                                   "chênh lệch giữa hai chiến lược phản ánh ảnh hưởng của donor (§6).")

    def _fig_donor_cv(self, res, a, donor):
        m = (a.donor_cv_fold != "").to_numpy()
        t = pd.crosstab(a.donor_cv_fold[m], donor[m])
        fig, ax = plt.subplots(figsize=(8, 2.6))
        im = ax.imshow(t.to_numpy(), cmap="Blues", aspect="auto")
        heatmap_text(ax, im, t.to_numpy())
        ax.set(xticks=range(t.shape[1]), xticklabels=t.columns, yticks=range(t.shape[0]),
               yticklabels=[f"fold {f}" for f in t.index], xlabel="Donor train", ylabel="Fold-validation")
        suptitle(fig, "GroupKFold: số tế bào mỗi donor theo fold", int(m.sum()), "train ∩ phạm vi lớp")
        res.add_figure("donor_cv_folds", fig, f"Số tế bào donor train theo fold-validation, n = {m.sum():,}.")

    def _fig_strat(self, res, a, y):
        ratios, seeds = self.params["random_ratios"], self.params["random_seeds"]
        fig, axes = plt.subplots(1, len(ratios), figsize=(4.2 * len(ratios), 4), sharex=True, sharey=True)
        axes = np.atleast_1d(axes)
        for ax, name in zip(axes, ratios):
            for color, seed in zip(OKABE, seeds):
                col = a[f"{name}_s{seed}"]
                pt = pd.Series(y[(~col.isin(["", "V"])).to_numpy()]).value_counts(normalize=True)
                pv = pd.Series(y[(col == "V").to_numpy()]).value_counts(normalize=True).reindex(pt.index, fill_value=0)
                ax.scatter(pt, pv, s=12, color=color, alpha=0.7, label=f"seed {seed}")
            ax.axline((1e-4, 1e-4), (1, 1), color=LINE_C, ls="--", lw=1)
            ax.set(xscale="log", yscale="log", title=name, xlabel="Tỷ lệ lớp ở train")
        axes[0].set(ylabel="Tỷ lệ lớp ở validation")
        axes[0].legend(fontsize=8)
        n = int(a.in_scope.sum())
        suptitle(fig, "Random split: tỷ lệ lớp train so với validation", n, "phạm vi lớp")
        res.add_figure("random_stratification", fig, f"Tỷ lệ từng lớp train vs validation, 3 tỷ lệ × 3 seed, n = {n:,}.")

