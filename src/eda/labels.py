"""Bước EDA `labels`: phân bố cell_type/DonorID/Site, ba bảng chéo (Proposal_do_an_hoc_may_ban_cuoi_cung.md §5.1) và phạm vi
lớp theo số người hiến trên cả 9 donor — chỉ là đối chiếu "quy tắc tuyển chọn cũ" của §4 Bảng 1; benchmark chính thức
C_train (train-only) do bước `splits` tính.

Lý thuyết: docs/eda/labels.md."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LogNorm

from .base import TEST_DONOR, TRAIN_DONORS, VAL_DONOR, EDAContext, EDAResult, EDAStep, register
from .plots import BLUE, GREY, heatmap_text, tag

FIELDS = ["cell_type", "DonorID", "Site"]
IR_HIGH = 9  # tỷ số mất cân bằng > 9 = "cao" (Fernández et al., 2008); xem docs/eda/labels.md


def distribution(s: pd.Series) -> pd.DataFrame:
    """Số lượng và % mỗi giá trị, giảm dần."""
    vc = s.value_counts()
    return pd.DataFrame({s.name: vc.index, "n_cells": vc.values, "pct": 100 * vc.values / len(s)})


def class_scope(ct_cd: pd.DataFrame, min_donors: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Số donor có mặt mỗi lớp (trên mọi donor) và tóm tắt ba phạm vi lớp của §4."""
    n_c, n_don = ct_cd.sum(1), (ct_cd > 0).sum(1)
    n, D = n_c.sum(), ct_cd.shape[1]
    per = pd.DataFrame({"cell_type": ct_cd.index, "n_cells": n_c.values, "pct": 100 * n_c.values / n,
                        "n_donors": n_don.values, f"ge_{min_donors}_donors": (n_don >= min_donors).values})
    scopes = {"tất cả lớp": n_don >= 0, f"có mặt ở ≥{min_donors} donor": n_don >= min_donors,
              f"có mặt ở cả {D} donor": n_don == D}
    summ = pd.DataFrame([{"phạm_vi": k, "n_classes": int(m.sum()), "n_cells": int(n_c[m].sum()),
                          "pct_cells": 100 * n_c[m].sum() / n} for k, m in scopes.items()])
    return per, summ


@register
class LabelsStep(EDAStep):
    name = "labels"
    title = "Phân bố nhãn, donor, site và bảng chéo"
    default_params = {"min_donors": 7}  # §4 Bảng 1: quy tắc cũ ≥7/9 donor, chỉ để đối chiếu (không phải C_train)

    def run(self, ctx: EDAContext) -> EDAResult:
        res = EDAResult()
        obs = ctx.obs[FIELDS].astype(str)
        n = len(obs)
        dists = {f: distribution(obs[f]) for f in FIELDS}
        order = {f: sorted(d[f]) if f != "cell_type" else list(d[f]) for f, d in dists.items()}
        ct = {f"{a}_{b}": pd.crosstab(obs[a], obs[b]).reindex(index=order[a], columns=order[b], fill_value=0)
              for a, b in (("DonorID", "Site"), ("cell_type", "DonorID"), ("cell_type", "Site"))}
        per, summ = class_scope(ct["cell_type_DonorID"], self.params["min_donors"])
        self._tables(res, dists, ct, per, summ)
        self._findings(res, dists, summ)
        self._interpret(res, per, summ, ct)
        self._fig_class(res, per, n)
        self._fig_donor_site_counts(res, dists, n)
        for key, t in ct.items():
            self._fig_heat(res, key, t, n)
        return res

    def _tables(self, res, dists, ct, per, summ) -> None:
        res.add_table("summary_categorical", pd.DataFrame(
            [{"trường": f, "n_distinct": len(d), "n_cells": int(d.n_cells.sum())} for f, d in dists.items()]))
        for f, d in dists.items():
            res.add_table(f"counts_{f}", d)
        for key, t in ct.items():
            res.add_table(f"crosstab_{key}", t.rename_axis(columns=None).reset_index())
        res.add_table("class_n_donors", per)
        res.add_table("class_scope_summary", summ)

    def _findings(self, res, dists, summ) -> None:
        res.add_finding("Số giá trị phân biệt: " + ", ".join(f"{f} = {len(d)}" for f, d in dists.items()) + ".")
        res.add_finding("Phạm vi lớp: " + "; ".join(f"{r.phạm_vi}: {r.n_classes} lớp, {r.n_cells:,} tế bào "
                                                    f"({r.pct_cells:.1f}%)" for r in summ.itertuples()) + ".")

    def _interpret(self, res, per, summ, ct) -> None:
        """Ý nghĩa cho phạm vi lớp (§4), chỉ số (§6) và chia donor (§5.1, §6), sinh từ bảng đã tính."""
        k = self.params["min_donors"]
        sc = summ.iloc[1]  # dòng "có mặt ở ≥k donor"
        res.add_interpretation(f"Quy tắc cũ ≥{k}/9 donor (§4 Bảng 1, dùng nhãn cả donor validation/test) giữ {sc.n_classes}/{summ.n_classes.iloc[0]} lớp "
                               f"với {sc.pct_cells:.1f}% tế bào; chỉ là số đối chiếu, KHÔNG phải benchmark — C_train train-only ở bước splits (§4).")
        kept = per[per[f"ge_{k}_donors"]].set_index("cell_type").n_cells
        ir = kept.max() / kept.min()
        res.add_interpretation(f"Trong {len(kept)} lớp, lớn nhất/nhỏ nhất = {ir:,.0f} lần (lớp nhỏ nhất `{kept.idxmin()}`: "
                               f"{kept.min():,} tế bào) ⇒ " + (f"mất cân bằng cao (IR > {IR_HIGH}), Macro-F1 (trọng số lớp bằng nhau) "
                               "làm chỉ số chính là hợp lý, Accuracy sẽ bị lớp lớn chi phối (§6)." if ir > IR_HIGH else f"mất cân bằng thấp (IR ≤ {IR_HIGH}); Macro-F1 vẫn là chỉ số chính (§6)."))
        cd = ct["cell_type_DonorID"].reindex(index=kept.index)
        for role, d in (("validation", VAL_DONOR), ("test", TEST_DONOR)):
            if d in cd:
                c = cd[d]
                res.add_interpretation(f"Ở donor {role} {d}, lớp ít nhất `{c.idxmin()}` chỉ có {c.min():,} tế bào"
                                       + (f" ({int((c == 0).sum())} lớp vắng)" if (c == 0).any() else "")
                                       + " ⇒ F1 lớp hiếm dựa trên rất ít mẫu, Macro-F1 trên donor này dễ biến động (§6).")
        ds = ct["DonorID_Site"]
        n_site = (ds > 0).sum(1)
        multi = n_site[n_site > 1]
        res.add_interpretation(f"{int((n_site == 1).sum())}/{len(ds)} donor chỉ ở một site"
                               + (f" (nhiều site: {', '.join(f'{d} ({v})' for d, v in multi.items())})" if len(multi) else "")
                               + (" ⇒ hiệu ứng donor và site trộn lẫn; điểm chia theo donor phản ánh cả hai (§6)."
                                  if (n_site == 1).sum() > len(ds) / 2 else " ⇒ donor và site tách được phần lớn (§6)."))
        tr_sites = set(ds.columns[ds.reindex([d for d in TRAIN_DONORS if d in ds.index]).sum() > 0])
        held = {d: set(ds.columns[ds.loc[d] > 0]) for d in (VAL_DONOR, TEST_DONOR) if d in ds.index}
        miss = {d: s - tr_sites for d, s in held.items() if s - tr_sites}
        res.add_interpretation(("Site của donor validation/test đều có trong train." if not miss else "Site " + "; ".join(
            f"{sorted(s)} của donor {d}" for d, s in miss.items()) + " không có trong train.")
                               + " Mô tả thuần; totalVI không dùng biến batch (`batch_key=None`, §5.1).")

    # ---------------------------------------------------------------- figures
    def _fig_class(self, res, per, n) -> None:
        k, K = self.params["min_donors"], len(per)
        inside = per[f"ge_{k}_donors"].to_numpy()
        fig, ax = plt.subplots(figsize=(10, 0.27 * K + 1.8))
        ax.barh(np.arange(K), per.n_cells, color=np.where(inside, BLUE, GREY))
        for i, (v, d) in enumerate(zip(per.n_cells, per.n_donors)):
            ax.text(v * 1.08, i, f"{v:,} ({d} donor)", va="center", fontsize=7)
        ax.set_yticks(np.arange(K), per.cell_type, fontsize=8)
        ax.invert_yaxis()
        ax.set(xscale="log", xlim=(per.n_cells.min() / 1.5, per.n_cells.max() * 4), xlabel="Số tế bào (log)",
               title=f"{K} lớp cell_type ({tag(n)})")
        ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=c) for c in (BLUE, GREY)],
                  labels=[f"≥{k} donor ({int(inside.sum())} lớp)", f"<{k} donor ({int((~inside).sum())} lớp)"],
                  loc="lower right", fontsize=8)
        ax.grid(axis="x", which="both", alpha=0.25)
        res.add_figure("fig_class_distribution", fig, f"Số tế bào mỗi lớp; màu theo số donor có mặt, {tag(n)}.")

    @staticmethod
    def _fig_donor_site_counts(res, dists, n) -> None:
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), width_ratios=[9, 4], layout="constrained")
        for ax, f in zip(axes, ("DonorID", "Site")):
            d = dists[f].sort_values(f)
            ax.bar(d[f], d.n_cells, color=BLUE)
            for x, (v, p) in enumerate(zip(d.n_cells, d.pct)):
                ax.text(x, v, f"{v:,}\n{p:.1f}%", ha="center", va="bottom", fontsize=7.5)
            ax.set(xlabel=f, ylabel="Số tế bào", ylim=(0, d.n_cells.max() * 1.2), title=f"{f} ({tag(n)})")
            ax.tick_params(axis="x", labelsize=8)
        res.add_figure("fig_counts_donor_site", fig, f"Số tế bào theo DonorID và Site, {tag(n)}.")

    @staticmethod
    def _fig_heat(res, key, t, n) -> None:
        a, b = t.index.name, t.columns.name
        vals = t.to_numpy()
        cmap = plt.cm.viridis.copy()
        cmap.set_bad("0.85")
        fig, ax = plt.subplots(figsize=(1.0 * t.shape[1] + 4, 0.27 * t.shape[0] + 2.2))
        im = ax.imshow(np.ma.masked_equal(vals, 0), aspect="auto", cmap=cmap,
                       norm=LogNorm(vmin=1, vmax=max(2, vals.max())))
        heatmap_text(ax, im, vals, fmt="{:,}", fontsize=6 if t.shape[0] > 15 else 8)
        ax.set_yticks(range(t.shape[0]), t.index, fontsize=8)
        ax.set_xticks(range(t.shape[1]), t.columns, fontsize=8)
        ax.set(xlabel=b, ylabel=a, title=f"{a} × {b} ({tag(n)})")
        fig.colorbar(im, ax=ax, pad=0.01, fraction=0.04).set_label("Số tế bào (log); ô xám = 0")
        res.add_figure(f"fig_heatmap_{key}", fig, f"Số tế bào theo {a} × {b}, {tag(n)}.")
