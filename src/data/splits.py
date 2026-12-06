"""
Chia dữ liệu theo Proposal_do_an_hoc_may_ban_cuoi_cung.md; cấu hình: configs/splits.yaml; lý thuyết: docs/splits.md.

Thứ tự (§4, §6): donor 7/1/1 (Bảng 2) → donor CV 3 fold trên 7 donor train (StratifiedGroupKFold, GroupKFold nếu
không khả thi) → q_max, m = q_max + 2, C_train chỉ từ nhãn 7 donor train → random split trong C_train ∩ 7 donor train.

Đầu ra (results/splits/tables/assignments.csv), mỗi tế bào một dòng: `in_scope` (nhãn ∈ C_train), `donor_part`,
`donor_cv_fold` (mọi tế bào donor train), mỗi cột random `<RATIO>_s<seed>`: "" = không thuộc random split,
"V" = validation, "0/1/2" = fold CV trong train.
"""

from __future__ import annotations

import hashlib

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold, StratifiedKFold, train_test_split

from src.eda.base import ROOT, EDAContext, EDAResult, EDAStep
from src.eda.plots import LINE_C, OKABE, heatmap_text, suptitle

CONFIG = ROOT / "configs" / "splits.yaml"


def _sha(df: pd.DataFrame) -> str:
    return hashlib.sha256(df.to_csv(index=False).encode()).hexdigest()


def donors_per_class(y: np.ndarray, donor: np.ndarray, min_cells: int = 1) -> pd.Series:
    """N_d,c: số donor có ≥ min_cells tế bào lớp c (§4)."""
    return pd.crosstab(y, donor).ge(min_cells).sum(axis=1)


def classes_in_donors(y: np.ndarray, donor: np.ndarray, m: int) -> np.ndarray:
    """Tập lớp có mặt ở ≥ m donor trong (y, donor) đã cho — C_train hoặc C^(f)_train (§4)."""
    n = donors_per_class(y, donor)
    return np.sort(n.index[n >= m].to_numpy())


class SplitStep(EDAStep):
    name = "splits"
    title = "Chia dữ liệu train / validation / test và benchmark lớp C_train"
    default_params = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))["splits"]

    def run(self, ctx: EDAContext) -> EDAResult:
        res = EDAResult()
        y = ctx.obs["cell_type"].astype(str).to_numpy()
        donor, part = ctx.donor.to_numpy(), ctx.split.to_numpy()
        a = pd.DataFrame({"cell_id": ctx.adata.obs_names.astype(str), "in_scope": False,
                          "donor_part": part, "donor_cv_fold": ""})
        tr = np.flatnonzero(part == "train")

        splitter, q_max = self._donor_cv(res, a, y, donor, tr)
        scope = self._class_scope(res, y[tr], donor[tr], q_max)
        a["in_scope"] = np.isin(y, scope)
        self._donor_partition(res, a, y, donor, scope)
        rows = [self._random(res, a, y, name, ts, seed)
                for name, ts in self.params["random_ratios"].items() for seed in self.params["random_seeds"]]
        res.add_table("random_split_summary", pd.DataFrame(rows))
        self._manifest(res, a, y, donor, scope, splitter, q_max)
        self._fig_donor_cv(res, a, donor)
        self._fig_strat(res, a, y)
        self._interpret(res)
        return res

    # §6: donor CV trên 7 donor train; §4: tập lớp mỗi fold chỉ từ donor fold-train (m_f)
    def _fold_table(self, y, donor, tr, folds) -> pd.DataFrame:
        rows = []
        for f, (fit, val) in enumerate(folds):
            r = {"fold": f, "val_donors": ",".join(sorted(set(donor[tr[val]]))), "n_val_donors": len(set(donor[tr[val]])),
                 "n_fit": len(fit), "n_val": len(val)}
            for mf in (self.params["fold_min_donors"], self.params["fold_min_donors_sensitivity"]):
                c = classes_in_donors(y[tr[fit]], donor[tr[fit]], mf)
                obs, inval = set(y[tr[val]]) & set(c), np.isin(y[tr[val]], c)
                r |= {f"classes_mf{mf}": len(c), f"coverage_val_mf{mf}": len(obs) / len(c),
                      f"n_val_in_classes_mf{mf}": int(inval.sum()), f"n_val_outside_mf{mf}": int((~inval).sum()),
                      f"missing_in_val_mf{mf}": ";".join(sorted(set(c) - obs))}
            rows.append(r)
        return pd.DataFrame(rows)

    def _donor_cv(self, res, a, y, donor, tr) -> tuple[str, int]:
        k, mf = self.params["donor_cv_folds"], self.params["fold_min_donors"]
        cands = {"StratifiedGroupKFold": list(StratifiedGroupKFold(k).split(tr, y[tr], groups=donor[tr])),
                 "GroupKFold": list(GroupKFold(k).split(tr, groups=donor[tr]))}
        tabs = {n: self._fold_table(y, donor, tr, f).assign(splitter=n) for n, f in cands.items()}
        sg = tabs["StratifiedGroupKFold"]
        # Lựa chọn của nhóm cho "khả thi, độ phủ hợp lý" (§6): đủ k fold khác rỗng và độ phủ fold-val thấp nhất
        # không kém GroupKFold.
        ok = len(sg) == k and (sg.n_val > 0).all() and \
            sg[f"coverage_val_mf{mf}"].min() >= tabs["GroupKFold"][f"coverage_val_mf{mf}"].min()
        name = "StratifiedGroupKFold" if ok else "GroupKFold"
        t = tabs[name]
        for f, (_, val) in enumerate(cands[name]):
            a.loc[tr[val], "donor_cv_fold"] = str(f)
        res.add_table("donor_cv_folds", t)
        res.add_table("donor_cv_candidates", pd.concat(tabs.values(), ignore_index=True))
        res.add_check("Mỗi donor train nằm ở fold-validation của đúng một fold (donor không giao nhau)",
                      t.val_donors.str.split(",").explode().is_unique and t.n_val_donors.sum() == len(set(donor[tr])),
                      f"{name}: " + " | ".join(t.val_donors))
        q_max = int(t.n_val_donors.max())
        res.add_finding(f"Donor CV dùng {name} (độ phủ fold-val thấp nhất, m_f={mf}: StratifiedGroupKFold "
                        f"{sg[f'coverage_val_mf{mf}'].min():.1%}, GroupKFold {tabs['GroupKFold'][f'coverage_val_mf{mf}'].min():.1%}); "
                        f"q_max = {q_max} donor validation/fold.")
        res.add_finding(f"C^(f)_train (m_f={mf}): " + ", ".join(
            f"fold {r.fold} {getattr(r, f'classes_mf{mf}')} lớp, coverage {getattr(r, f'coverage_val_mf{mf}'):.1%}, "
            f"{getattr(r, f'n_val_outside_mf{mf}'):,} tế bào fold-val ngoài tập lớp" for r in t.itertuples()) + ".")
        return name, q_max

    # §4: C_train chỉ từ nhãn 7 donor train, m = q_max + 2
    def _class_scope(self, res, y_tr, d_tr, q_max) -> np.ndarray:
        m = q_max + self.params["m_offset"]
        scope = classes_in_donors(y_tr, d_tr, m)
        t = pd.DataFrame({"n_donors_train": donors_per_class(y_tr, d_tr)})
        for c in self.params["min_cells_sensitivity"]:
            t[f"n_donors_ge{c}_cells"] = donors_per_class(y_tr, d_tr, c).reindex(t.index, fill_value=0)
        t["n_cells_train"] = pd.Series(y_tr).value_counts().reindex(t.index).to_numpy()
        t["in_C_train"] = t.index.isin(scope)
        res.add_table("class_scope", t.rename_axis("cell_type").reset_index().sort_values(["in_C_train", "n_cells_train"],
                                                                                      ascending=False))
        res.add_check("C_train khác rỗng và m ≤ số donor train", len(scope) > 0 and m <= len(set(d_tr)),
                      f"m = {q_max} + {self.params['m_offset']} = {m}; |C_train| = {len(scope)}")
        sens = ", ".join(f"≥{c} tế bào/donor: {(t[f'n_donors_ge{c}_cells'] >= m).sum()} lớp"
                         for c in self.params["min_cells_sensitivity"])
        res.add_finding(f"C_train (m = q_max + {self.params['m_offset']} = {m}, chỉ nhãn 7 donor train): {len(scope)} lớp, "
                        f"{t.n_cells_train[t.in_C_train].sum():,}/{len(y_tr):,} tế bào train. Độ nhạy ngưỡng tế bào: {sens}.")
        return scope

    # §4 "Quy mô sau tuyển chọn", §6 Bảng 2, "lớp vắng mặt"
    def _donor_partition(self, res, a, y, donor, scope):
        parts = ["train", "val", "test"]
        by_part = {p: set(donor[a.donor_part == p]) for p in parts}
        disjoint = all(not (by_part[i] & by_part[j]) for i in parts for j in parts if i < j)
        res.add_check("Donor không lặp giữa train/val/test", disjoint, str({k: sorted(v) for k, v in by_part.items()}))
        rows = []
        for p in parts:
            m = (a.donor_part == p).to_numpy()
            obs = set(y[m & a.in_scope])
            rows.append({"donor_part": p, "n_cells": int(m.sum()), "n_in_C_train": int((m & a.in_scope).sum()),
                         "n_outside_C_train": int((m & ~a.in_scope).sum()), "n_classes_observed": len(obs),
                         "coverage": len(obs) / len(scope), "absent_classes": ";".join(sorted(set(scope) - obs))})
        tab = pd.DataFrame(rows)
        res.add_table("donor_partition", tab)
        res.add_table("class_counts_by_part", pd.crosstab(y[a.in_scope], a.donor_part[a.in_scope])
                      .reindex(index=scope, columns=parts, fill_value=0).rename_axis("cell_type").reset_index())
        res.add_finding("Sau lọc C_train: " + "; ".join(
            f"{r.donor_part} {r.n_in_C_train:,} tế bào (ngoài C_train {r.n_outside_C_train:,}), coverage {r.coverage:.1%}"
            + (f", vắng: {r.absent_classes.replace(';', ', ')}" if r.absent_classes else "") for r in tab.itertuples()) + ".")

    # §6: random split chỉ trong C_train ∩ 7 donor train, phân tầng + CV trong train
    def _random(self, res, a, y, name, ts, seed) -> dict:
        col = f"{name}_s{seed}"
        idx = np.flatnonzero(a.in_scope & (a.donor_part == "train"))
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
        held = set(a.donor_part[a[col] != ""])
        res.add_check(f"{col}: chỉ chứa tế bào 7 donor train (không 13272/28045)", held == {"train"}, f"donor_part = {sorted(held)}")
        return row | {"status": "ok", "n_train": len(fit), "n_val": len(val), "max_prop_diff": diff}

    # §6: lưu seed, checksum, danh sách lớp, mã tế bào từng split
    def _manifest(self, res, a, y, donor, scope, splitter, q_max):
        import sklearn

        obs = pd.DataFrame({"cell_id": a.cell_id, "donor": donor, "cell_type": y})
        info = {"donor_cv_splitter": splitter, "q_max": q_max, "m": q_max + self.params["m_offset"],
                "m_f": self.params["fold_min_donors"], "random_splitter": "train_test_split(stratify) + StratifiedKFold",
                "random_seeds": self.params["random_seeds"], "n_classes_C_train": len(scope), "C_train": ";".join(scope),
                "sklearn": sklearn.__version__, "input_obs_sha256": _sha(obs), "assignments_sha256": _sha(a)}
        res.add_table("assignments", a)
        res.add_table("manifest", pd.DataFrame({"key": list(info), "value": [str(v) for v in info.values()]}))

    def _interpret(self, res):
        """Ý nghĩa kết quả, sinh từ các bảng đã tính."""
        sc = res.tables["class_scope"]
        out = sc[~sc.in_C_train]
        res.add_interpretation(f"Loại {len(out)} lớp ({out.n_cells_train.sum() / sc.n_cells_train.sum():.1%} tế bào train) khỏi benchmark: "
                               "kết quả chỉ đại diện các lớp đủ độ phủ ở donor train, không đại diện toàn bộ 45 lớp (§4).")
        dp = res.tables["donor_partition"].set_index("donor_part")
        res.add_interpretation(f"Validation ({dp.n_in_C_train['val']:,}) và test ({dp.n_in_C_train['test']:,}) mỗi tập chỉ một donor; coverage "
                               f"{dp.coverage['val']:.0%} / {dp.coverage['test']:.0%}: đọc Macro-F1 trên C_train cùng coverage và "
                               "Macro-F1_observed, không xem là ước lượng cho mọi donor mới (§6).")
        cv = res.tables["donor_cv_folds"]
        res.add_interpretation(f"Fold-validation lớn nhất gấp {cv.n_val.max() / cv.n_val.min():.1f} lần fold nhỏ nhất (giữ nguyên donor): độ tin cậy "
                               "điểm từng fold khác nhau, nên báo cáo điểm và tập lớp từng fold (§6).")
        res.add_interpretation("Random split để tế bào cùng donor ở cả train và validation: dự kiến điểm lạc quan hơn donor split; "
                               "không gộp hai giao thức vào một bảng so sánh tương đương (§6).")

    def _fig_donor_cv(self, res, a, donor):
        m = (a.donor_cv_fold != "").to_numpy()
        t = pd.crosstab(a.donor_cv_fold[m], donor[m])
        fig, ax = plt.subplots(figsize=(8, 2.6))
        im = ax.imshow(t.to_numpy(), cmap="Blues", aspect="auto")
        heatmap_text(ax, im, t.to_numpy())
        ax.set(xticks=range(t.shape[1]), xticklabels=t.columns, yticks=range(t.shape[0]),
               yticklabels=[f"fold {f}" for f in t.index], xlabel="Donor train", ylabel="Fold-validation")
        suptitle(fig, "Donor CV: số tế bào mỗi donor theo fold", int(m.sum()), "7 donor train, mọi nhãn")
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
        n = int((a.in_scope & (a.donor_part == "train")).sum())
        suptitle(fig, "Random split: tỷ lệ lớp train so với validation", n, "C_train ∩ 7 donor train")
        res.add_figure("random_stratification", fig, f"Tỷ lệ từng lớp train vs validation, {len(ratios)} tỷ lệ × "
                                                     f"{len(seeds)} seed, n = {n:,}.")
