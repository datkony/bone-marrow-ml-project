"""
Chia dữ liệu theo Proposal_do_an_hoc_may_ban_cuoi_cung.md; cấu hình: configs/splits.yaml; lý thuyết: docs/splits.md.

Thứ tự (§4, §6): donor 7/1/1 (Bảng 2) → donor CV 3 fold trên 7 donor train (StratifiedGroupKFold, GroupKFold nếu
không khả thi; CV duy nhất của đề tài, dùng cho totalVI) → bảng thống kê ngưỡng m = 1..7 trên 7 donor train và
trong từng fold chỉ từ fold-train → khóa m_final/C_train → random split 4:1, 7:3, 6:4 × 3 seed (30, 42, 52)
trên TOÀN BỘ 9 donor (in_scope), KHÔNG CV trong nhánh random.

Đầu ra (results/splits/tables/assignments.csv), mỗi tế bào một dòng: `in_scope` (nhãn ∈ C_train), `donor_part`,
`donor_cv_fold` (mọi tế bào donor train), mỗi cột random `<RATIO>_s<seed>`: "" = ngoài random split,
"T" = random train, "V" = random validation.
"""

from __future__ import annotations

import hashlib

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold, train_test_split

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


def threshold_table(y: np.ndarray, donor: np.ndarray, max_m: int = 7) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Bảng bắt buộc §4 cho m = 1..max_m: số lớp, số tế bào, tỷ lệ, danh sách lớp giữ/bị loại
    và bảng chi tiết số donor/số tế bào của từng lớp theo từng ngưỡng."""
    nd = donors_per_class(y, donor)
    nc = pd.Series(y).value_counts().reindex(nd.index, fill_value=0)
    rows, detail = [], []
    for m in range(1, max_m + 1):
        keep = np.sort(nd.index[nd >= m].to_numpy())
        drop = np.sort(nd.index[nd < m].to_numpy())
        rows.append({"m": m, "n_classes_kept": len(keep), "n_cells_kept": int(nc[keep].sum()),
                     "cell_fraction_kept": float(nc[keep].sum() / len(y)),
                     "min_cells_per_kept_class": int(nc[keep].min()) if len(keep) else 0,
                     "kept_classes": ";".join(keep), "dropped_classes": ";".join(drop)})
        detail.append(pd.DataFrame({"m": m, "cell_type": nd.index, "n_donors": nd.to_numpy(),
                                    "n_cells": nc.to_numpy(), "in_scope": nd.to_numpy() >= m}))
    return pd.DataFrame(rows), pd.concat(detail, ignore_index=True)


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
        m_final, scope = self._class_scope(res, y[tr], donor[tr], q_max)
        a["in_scope"] = np.isin(y, scope)
        self._donor_partition(res, a, y, donor, scope)
        rows = [self._random(res, a, y, donor, name, ts, seed)
                for name, ts in self.params["random_ratios"].items() for seed in self.params["random_seeds"]]
        res.add_table("random_split_summary", pd.DataFrame(rows))
        self._manifest(res, a, y, donor, scope, splitter, q_max, m_final)
        self._fig_donor_cv(res, a, donor)
        self._fig_strat(res, a, y)
        self._interpret(res)
        return res

    # §6: donor CV trên 7 donor train (chỉ totalVI); §4: tập lớp mỗi fold chỉ từ donor fold-train (m_f)
    def _fold_table(self, y, donor, tr, folds) -> tuple[pd.DataFrame, pd.DataFrame]:
        rows, long = [], []
        mfs = [self.params["fold_min_donors"], self.params["fold_min_donors_sensitivity"], 4, 5, 6, 7]
        for f, (fit, val) in enumerate(folds):
            nf = len(set(donor[tr[fit]]))
            allowed = sorted({1, *[m for m in mfs if m <= nf]})
            r = {"fold": f, "val_donors": ",".join(sorted(set(donor[tr[val]]))), "n_val_donors": len(set(donor[tr[val]])),
                 "n_fit": len(fit), "n_val": len(val)}
            for mf in allowed:
                c = classes_in_donors(y[tr[fit]], donor[tr[fit]], mf)
                obs, inval = set(y[tr[val]]) & set(c), np.isin(y[tr[val]], c)
                r |= {f"classes_mf{mf}": len(c), f"coverage_val_mf{mf}": len(obs) / len(c),
                      f"n_val_in_classes_mf{mf}": int(inval.sum()), f"n_val_outside_mf{mf}": int((~inval).sum()),
                      f"missing_in_val_mf{mf}": ";".join(sorted(set(c) - obs))}
                long.append({"fold": f, "m_f": mf, "n_classes": len(c), "n_cells_fit": int(np.isin(y[tr[fit]], c).sum()),
                             "n_cells_val_in_classes": int(inval.sum()), "coverage_val": len(obs) / len(c),
                             "missing_in_val": ";".join(sorted(set(c) - obs))})
            rows.append(r)
        return pd.DataFrame(rows), pd.DataFrame(long)

    def _donor_cv(self, res, a, y, donor, tr) -> tuple[str, int]:
        k, mf = self.params["donor_cv_folds"], self.params["fold_min_donors"]
        cands = {"StratifiedGroupKFold": list(StratifiedGroupKFold(k).split(tr, y[tr], groups=donor[tr])),
                 "GroupKFold": list(GroupKFold(k).split(tr, groups=donor[tr]))}
        tabs = {n: self._fold_table(y, donor, tr, f) for n, f in cands.items()}
        sg = tabs["StratifiedGroupKFold"][0]
        # Lựa chọn của nhóm cho "khả thi, độ phủ hợp lý" (§6): đủ k fold khác rỗng và độ phủ fold-val thấp nhất
        # không kém GroupKFold.
        ok = len(sg) == k and (sg.n_val > 0).all() and \
            sg[f"coverage_val_mf{mf}"].min() >= tabs["GroupKFold"][0][f"coverage_val_mf{mf}"].min()
        name = "StratifiedGroupKFold" if ok else "GroupKFold"
        t, long = tabs[name]
        for f, (_, val) in enumerate(cands[name]):
            a.loc[tr[val], "donor_cv_fold"] = str(f)
        res.add_table("donor_cv_folds", t)
        res.add_table("donor_cv_candidates", pd.concat([x[0].assign(splitter=n) for n, x in tabs.items()], ignore_index=True))
        res.add_table("fold_threshold_m", long.assign(splitter=name))
        res.add_check("Mỗi donor train nằm ở fold-validation của đúng một fold (donor không giao nhau)",
                      t.val_donors.str.split(",").explode().is_unique and t.n_val_donors.sum() == len(set(donor[tr])),
                      f"{name}: " + " | ".join(t.val_donors))
        q_max = int(t.n_val_donors.max())
        res.add_finding(f"Donor CV dùng {name} (độ phủ fold-val thấp nhất, m_f={mf}: StratifiedGroupKFold "
                        f"{sg[f'coverage_val_mf{mf}'].min():.1%}, GroupKFold {tabs['GroupKFold'][0][f'coverage_val_mf{mf}'].min():.1%}); "
                        f"q_max = {q_max} donor validation/fold.")
        res.add_finding(f"C^(f)_train (m_f={mf}): " + ", ".join(
            f"fold {r.fold} {getattr(r, f'classes_mf{mf}')} lớp, coverage {getattr(r, f'coverage_val_mf{mf}'):.1%}, "
            f"{getattr(r, f'n_val_outside_mf{mf}')} tế bào fold-val ngoài tập lớp" for r in t.itertuples()) + ".")
        return name, q_max

    # §4: bảng m = 1..7 từ 7 donor train (không dùng nhãn 13272/28045), khóa m_final theo tiêu chí train-only
    def _class_scope(self, res, y_tr, d_tr, q_max) -> tuple[int, np.ndarray]:
        tab, detail = threshold_table(y_tr, d_tr, 7)
        res.add_table("donor_threshold_m", tab)
        res.add_table("donor_threshold_m_detail", detail)
        m_ref = q_max + self.params["m_offset"]
        min_cells = self.params["m_select_min_class_cells"]
        min_frac = self.params["m_select_min_cell_fraction"]
        eligible = tab[(tab.min_cells_per_kept_class >= min_cells) & (tab.cell_fraction_kept >= min_frac)]
        m_final = int(eligible.m.min()) if not eligible.empty else m_ref
        if m_final != self.params["m_final"]:
            raise ValueError("Training statistics disagree with the locked donor threshold")
        scope = classes_in_donors(y_tr, d_tr, m_final)
        nd = donors_per_class(y_tr, d_tr)
        t = pd.DataFrame({"n_donors_train": nd})
        for c in self.params["min_cells_sensitivity"]:
            t[f"n_donors_ge{c}_cells"] = donors_per_class(y_tr, d_tr, c).reindex(t.index, fill_value=0)
        t["n_cells_train"] = pd.Series(y_tr).value_counts().reindex(t.index).to_numpy()
        t["in_C_train"] = t.index.isin(scope)
        res.add_table("class_scope", t.rename_axis("cell_type").reset_index().sort_values(["in_C_train", "n_cells_train"],
                                                                                      ascending=False))
        res.add_check("Bảng ngưỡng m = 1..7 đầy đủ (số lớp, tế bào, tỷ lệ, danh sách giữ/bị loại)",
                      len(tab) == 7 and tab[["n_classes_kept", "n_cells_kept", "cell_fraction_kept", "kept_classes", "dropped_classes"]].notna().all().all(),
                      "m = 1,...,7 từ nhãn 7 donor train")
        res.add_check("C_train khác rỗng, m_final ≤ 7 và tiêu chí train-only đạt",
                      len(scope) > 0 and m_final <= len(set(d_tr))
                      and bool(((tab.m == m_final) & (tab.min_cells_per_kept_class >= min_cells)
                                & (tab.cell_fraction_kept >= min_frac)).any()),
                      f"m_final = {m_final} (mốc q_max + {self.params['m_offset']} = {m_ref}); |C_train| = {len(scope)}; "
                      f"tiêu chí: mỗi lớp giữ ≥ {min_cells} tế bào, giữ ≥ {min_frac:.0%} tế bào train")
        row = tab[tab.m == m_final].iloc[0]
        sens = ", ".join(f"≥{c} tế bào/donor: {(t[f'n_donors_ge{c}_cells'] >= m_final).sum()} lớp"
                         for c in self.params["min_cells_sensitivity"])
        res.add_finding(f"Khóa m_final = {m_final} chỉ từ thống kê 7 donor train (mốc q_max + {self.params['m_offset']} = {m_ref}): "
                        f"{row.n_classes_kept} lớp, {row.n_cells_kept:,}/{len(y_tr):,} tế bào ({row.cell_fraction_kept:.2%}), "
                        f"lớp giữ ít nhất {row.min_cells_per_kept_class} tế bào; độ nhạy ngưỡng tế bào: {sens}.")
        res.add_finding("Bảng m = 1..7 (train-only): " + "; ".join(
            f"m={r.m}: {r.n_classes_kept} lớp / {r.n_cells_kept:,} tế bào ({r.cell_fraction_kept:.1%})" for r in tab.itertuples()) + ".")
        return m_final, scope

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

    # §6: random split trên TOÀN BỘ 9 donor, 4:1/7:3/6:4 × 3 seed, phân tầng, KHÔNG CV
    def _random(self, res, a, y, donor, name, ts, seed) -> dict:
        col = f"{name}_s{seed}"
        idx = np.flatnonzero(a.in_scope)
        a[col] = ""
        row = {"config": col, "test_size": ts, "seed": seed}
        try:
            fit, val = train_test_split(idx, test_size=ts, stratify=y[idx], random_state=seed)
        except ValueError as e:
            res.add_check(f"{col}: chia phân tầng khả thi", False, str(e))
            return row | {"status": f"lỗi: {e}"}
        a.loc[fit, col] = "T"
        a.loc[val, col] = "V"
        pt, pv = (pd.Series(y[i]).value_counts(normalize=True) for i in (fit, val))
        diff = pt.sub(pv, fill_value=0).abs().max()
        res.add_check(f"{col}: phân tầng giữ tỷ lệ lớp", diff <= self.params["max_prop_diff"] and pt.size == pv.size,
                      f"max|Δp| = {diff:.4f}; lớp train/val = {pt.size}/{pv.size}")
        held = set(a.donor_part[a[col] != ""])
        res.add_check(f"{col}: dùng toàn bộ 9 donor (không tách 13272/28045)", held == {"train", "val", "test"},
                      f"donor_part = {sorted(held)}; train/val donors = "
                      f"{len(set(donor[a[col] == 'T']))}/{len(set(donor[a[col] == 'V']))}")
        return row | {"status": "ok", "n_train": len(fit), "n_val": len(val), "max_prop_diff": diff}

    # §6: lưu seed, checksum, danh sách lớp, mã tế bào từng split
    def _manifest(self, res, a, y, donor, scope, splitter, q_max, m_final):
        import sklearn

        obs = pd.DataFrame({"cell_id": a.cell_id, "donor": donor, "cell_type": y})
        info = {"donor_cv_splitter": splitter, "q_max": q_max, "m_reference": q_max + self.params["m_offset"],
                "m_final": m_final, "m_f": self.params["fold_min_donors"],
                "m_selection_criterion": f"min m with min_cells_per_kept_class >= {self.params['m_select_min_class_cells']} "
                                         f"and cell_fraction_kept >= {self.params['m_select_min_cell_fraction']} (7 donor train only)",
                "random_splitter": "train_test_split(stratify), toàn bộ 9 donor, KHÔNG CV",
                "random_seeds": self.params["random_seeds"],
                "per_seed_save_rule": "mỗi seed chạy tuần tự và lưu kết quả ngay sau khi seed đó hoàn tất",
                "n_classes_C_train": len(scope), "C_train": ";".join(scope),
                "sklearn": sklearn.__version__, "input_obs_sha256": _sha(obs), "assignments_sha256": _sha(a)}
        res.add_table("assignments", a)
        res.add_table("manifest", pd.DataFrame({"key": list(info), "value": [str(v) for v in info.values()]}))

    def _interpret(self, res):
        """Ý nghĩa kết quả, sinh từ các bảng đã tính."""
        mtab = res.tables["donor_threshold_m"]
        elig = mtab[(mtab.min_cells_per_kept_class >= self.params["m_select_min_class_cells"])
                    & (mtab.cell_fraction_kept >= self.params["m_select_min_cell_fraction"])]
        mf = int(elig.m.min())
        row = mtab[mtab.m == mf].iloc[0]
        res.add_interpretation(f"Khóa m_final = {mf} từ bảng thống kê train-only ({row.n_classes_kept} lớp, "
                               f"{row.cell_fraction_kept:.1%} tế bào train, lớp nhỏ nhất {row.min_cells_per_kept_class} tế bào); "
                               "m = 6 trở lên làm mất thêm nhiều lớp/tế bào, m ≤ 4 để lại lớp có độ phủ thấp (§4).")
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
        res.add_interpretation("Random split chạy trên toàn bộ 9 donor với 3 tỷ lệ × 3 seed (30, 42, 52), không CV; "
                               "tế bào cùng donor có thể ở cả train và validation, nên báo cáo riêng với nhánh donor-held-out (§6).")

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
                pt = pd.Series(y[(col == "T").to_numpy()]).value_counts(normalize=True)
                pv = pd.Series(y[(col == "V").to_numpy()]).value_counts(normalize=True).reindex(pt.index, fill_value=0)
                ax.scatter(pt, pv, s=12, color=color, alpha=0.7, label=f"seed {seed}")
            ax.axline((1e-4, 1e-4), (1, 1), color=LINE_C, ls="--", lw=1)
            ax.set(xscale="log", yscale="log", title=name, xlabel="Tỷ lệ lớp ở train")
        axes[0].set(ylabel="Tỷ lệ lớp ở validation")
        axes[0].legend(fontsize=8)
        n = int(a.in_scope.sum())
        suptitle(fig, "Random split: tỷ lệ lớp train so với validation", n, "toàn bộ 9 donor, 3 seed")
        res.add_figure("random_stratification", fig, f"Tỷ lệ từng lớp train vs validation, {len(ratios)} tỷ lệ × "
                                                      f"{len(seeds)} seed, n = {n:,} (toàn bộ 9 donor).")
