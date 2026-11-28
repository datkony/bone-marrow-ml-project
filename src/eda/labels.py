"""Bước EDA `labels`: phân bố nhãn, donor, site, bảng chéo, liên kết (chi-square, Cramér's V),
audit donor–site–class (protocol §3.2) và hỗ trợ lớp chỉ từ donor train (protocol §6).

Lý thuyết: docs/eda/labels.md."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import BoundaryNorm, ListedColormap, LogNorm
from scipy import stats
from scipy.stats.contingency import association

from .base import DONOR_ORDER, DONOR_SPLIT, SPLIT_VI, TEST_DONOR, TRAIN_DONORS, VAL_DONOR, EDAContext, EDAResult, EDAStep, register
from .plots import BLUE, OKABE, VERMIL, donor_tick, heatmap_text, tag

META_COLS = ["DonorAge", "DonorGender", "DonorBMI", "DonorBloodType", "DonorRace", "Ethnicity",
             "DonorSmoker", "QCMeds", "VendorLot", "Samplename", "batch"]
SPLITS = list(SPLIT_VI)
N_TR = len(TRAIN_DONORS)


def _uniq(s: pd.Series) -> str:
    return "; ".join(sorted(map(str, pd.unique(s.dropna()))))


def _split_boundaries(ax) -> None:
    """Vạch tách cột train | validation | test (thứ tự DONOR_ORDER)."""
    for x in (N_TR - 0.5, N_TR + 0.5):
        ax.axvline(x, color="black", lw=1.5, ls="--")


@register
class LabelsStep(EDAStep):
    name = "labels"
    title = "Phân bố nhãn, donor, site và quan hệ chéo"
    default_params = {
        "support_threshold": 2,      # m_f của protocol §6.1, chỉ dùng làm mốc mô tả
        "top_k": 3,                  # số lớp chính trong bảng audit donor
        "top_n_composition": 10,     # số lớp tô màu riêng trong hình thành phần donor
        # Số tế bào ghi trong project_protocol.md §3.1 (trích tài liệu, để đối chiếu).
        "protocol_split_counts": {"train": 68539, "val": 6767, "test": 10481},
        "full_n_cells": 90261,       # chỉ đối chiếu §3.1 khi chạy trên dữ liệu đầy đủ
    }

    def run(self, ctx: EDAContext) -> EDAResult:
        res = EDAResult()
        n = ctx.adata.n_obs
        y, site = ctx.obs["cell_type"].astype(str), ctx.obs["Site"].astype(str)
        cnt = self._class_distribution(res, y, n)
        ct = self._crosstabs(ctx, res, y, site, cnt)
        site_of = {d: _uniq(site[ctx.donor == d]) for d in DONOR_ORDER}
        self._site_overlap(res, ct["donor_site"], site_of)
        vmap = self._association(res, ct, n)
        self._donor_audit(ctx, res, y, site_of)
        ndc, n_split = self._class_support(res, ct["celltype_donor"], cnt)
        self._split_counts(res, ct["celltype_donor"], ndc, n_split, n)
        self._fig_classes(res, cnt, ndc, n)
        self._fig_heat_cd(res, ct["celltype_donor"], n)
        self._fig_donor_site(res, ct["donor_site"], n)
        self._fig_composition(res, ct["celltype_donor"], n)
        self._fig_cramer(res, vmap, n)
        self._fig_hist(res, ndc, len(cnt))
        return res

    # ---------- 1. phân bố cell_type, donor, site ----------
    def _class_distribution(self, res, y, n) -> pd.Series:
        cnt = y.value_counts()
        K, pc = len(cnt), cnt / n
        H = float(stats.entropy(pc.to_numpy()))
        k_eff, J, IR = float(np.exp(H)), H / np.log(K), cnt.iloc[0] / cnt.iloc[-1]
        res.add_finding(f"{K} lớp: lớn nhất '{cnt.index[0]}' {pc.iloc[0]:.1%}, nhỏ nhất '{cnt.index[-1]}' "
                        f"{cnt.iloc[-1]:,} tế bào; IR = {IR:,.0f}, K_eff = {k_eff:.1f}/{K}, J = {J:.3f}; "
                        f"{int((pc.cumsum() <= 0.5).sum()) + 1} lớp lớn nhất chiếm ≥ 50%.")
        res.add_table("summary_class_distribution", pd.DataFrame({
            "chỉ_số": ["n_cells", "K", "max_n", "min_n", "imbalance_ratio", "entropy_H_nat", "K_eff_expH", "pielou_J"],
            "giá_trị": [n, K, int(cnt.iloc[0]), int(cnt.iloc[-1]), IR, H, k_eff, J]}))
        return cnt

    def _crosstabs(self, ctx, res, y, site, cnt) -> dict[str, pd.DataFrame]:
        donor = ctx.donor
        vc = donor.value_counts().reindex(DONOR_ORDER, fill_value=0)
        res.add_table("counts_donorid", pd.DataFrame({"DonorID": vc.index, "split": [SPLIT_VI[DONOR_SPLIT[d]] for d in vc.index],
                                                      "n_cells": vc.values, "pct": 100 * vc.values / len(y)}))
        vs = site.value_counts().sort_index()
        res.add_table("counts_site", pd.DataFrame({"Site": vs.index, "n_cells": vs.values, "pct": 100 * vs.values / len(y)}))
        ct = {"donor_site": pd.crosstab(donor, site).reindex(index=DONOR_ORDER, fill_value=0),
              "celltype_donor": pd.crosstab(y, donor).reindex(index=cnt.index, columns=DONOR_ORDER, fill_value=0),
              "celltype_site": pd.crosstab(y, site).reindex(index=cnt.index, fill_value=0)}
        for nm, t in ct.items():
            res.add_table(f"crosstab_{nm}_counts", t.rename_axis(columns=None).reset_index())
            res.add_table(f"crosstab_{nm}_rowprop", t.div(t.sum(1), axis=0).rename_axis(columns=None).reset_index())
        return ct

    def _site_overlap(self, res, ct_ds, site_of) -> None:
        k = (ct_ds > 0).sum(1)
        res.add_finding(f"Donor đo ở > 1 site: {', '.join(f'{d} ({v} site)' for d, v in k[k > 1].items()) or 'không có'}; "
                        f"{int((k == 1).sum())} donor nằm trọn trong một site ⇒ donor và site gộp lẫn (confounded).")
        for d in (VAL_DONOR, TEST_DONOR):
            same = {s: sum(s in site_of[t].split("; ") for t in TRAIN_DONORS) for s in site_of[d].split("; ")}
            res.add_finding(f"Donor {SPLIT_VI[DONOR_SPLIT[d]]} {d}: site {site_of[d]}; số donor train cùng site {same}.")

    # ---------- 2. liên kết ----------
    def _association(self, res, ct, n) -> dict[str, float]:
        pairs = {"cell_type × DonorID": ct["celltype_donor"], "cell_type × Site": ct["celltype_site"],
                 "DonorID × Site": ct["donor_site"]}
        rows = []
        for nm, t in pairs.items():
            O = t.loc[t.sum(1) > 0, t.sum(0) > 0].to_numpy()
            chi2, pval, dof, E = stats.chi2_contingency(O, correction=False)
            rows.append({"cặp_biến": nm, "r": O.shape[0], "k": O.shape[1], "n": n, "chi2": chi2, "dof": dof,
                         "p_value": pval, "log10_p": stats.chi2.logsf(chi2, dof) / np.log(10),
                         "cramers_v": float(association(O, method="cramer")), "pct_E_lt5": 100 * (E < 5).mean()})
        assoc = pd.DataFrame(rows)
        res.add_table("association_chi2_cramers_v", assoc)
        res.add_finding("Cramér's V: " + "; ".join(f"{r.cặp_biến} = {r.cramers_v:.3f}" for r in assoc.itertuples())
                        + ". p-value ≈ 0 ở mọi cặp do n lớn, nên chỉ so V.")
        return dict(zip(assoc["cặp_biến"], assoc.cramers_v))

    # ---------- 3. audit donor ----------
    def _donor_audit(self, ctx, res, y, site_of) -> None:
        rows = []
        for d in DONOR_ORDER:
            m = (ctx.donor == d).to_numpy()
            c = y[m].value_counts()
            row = {"DonorID": d, "split": SPLIT_VI[DONOR_SPLIT[d]], "Site": site_of[d], "n_cells": int(m.sum()),
                   "n_classes": len(c)}
            row.update({f"top{i + 1}": f"{c.index[i]} ({100 * c.iloc[i] / m.sum():.1f}%)" if i < len(c) else ""
                        for i in range(self.params["top_k"])})
            row.update({col: _uniq(ctx.obs.loc[m, col]) for col in META_COLS if col in ctx.obs})
            rows.append(row)
        audit = pd.DataFrame(rows)
        res.add_table("donor_audit", audit)
        multi = [c for c in META_COLS if c in audit and audit[c].str.contains(";").any()]
        nc = audit.set_index("DonorID").n_classes
        res.add_finding(f"Số lớp mỗi donor {nc.min()}–{nc.max()} (validation {nc[VAL_DONOR]}, test {nc[TEST_DONOR]}); "
                        f"metadata nhiều giá trị trong cùng donor: {multi or 'không có'}.")

    # ---------- 4. hỗ trợ lớp (CHỈ donor train) ----------
    def _class_support(self, res, ct_cd, cnt) -> tuple[pd.Series, pd.DataFrame]:
        m_f = self.params["support_threshold"]
        ct_tr = ct_cd[list(TRAIN_DONORS)]
        ndc = (ct_tr > 0).sum(1)
        n_split = ct_cd.T.groupby(DONOR_SPLIT).sum().T.reindex(columns=SPLITS)
        support = pd.DataFrame({"cell_type": cnt.index, "N_dc_train": ndc.values,
                                **{f"n_{s}": n_split[s].values for s in SPLITS}, "n_total": cnt.values,
                                "min_cells_per_train_donor_present": ct_tr.where(ct_tr > 0).min(1).fillna(0).astype(int).values})
        support = support.sort_values(["N_dc_train", "n_train"]).reset_index(drop=True)
        res.add_table("class_support_train_only", support)
        hist = ndc.value_counts().reindex(range(N_TR + 1), fill_value=0)
        res.add_table("hist_N_dc_train", pd.DataFrame({"N_dc_train": hist.index, "n_classes": hist.values}))
        res.add_finding(f"N_d,c (chỉ 7 donor train): {int((ndc >= m_f).sum())}/{len(cnt)} lớp có N_d,c ≥ m_f = {m_f}, "
                        f"{int((ndc == N_TR).sum())} lớp có mặt ở cả 7 donor. Đầu vào cho C_train (§6.2); bước này không khóa lớp.")
        cov = []
        for s in ("val", "test"):
            low = support[(support[f"n_{s}"] > 0) & (support.N_dc_train < m_f)]
            cov.append({"split": SPLIT_VI[s], "n_classes_present": int((support[f"n_{s}"] > 0).sum()),
                        f"n_classes_N_dc_lt_{m_f}": len(low), "n_cells_in_those_classes": int(low[f"n_{s}"].sum()),
                        "classes": "; ".join(f"{c} (N_dc={k}, n={v})" for c, k, v in zip(low.cell_type, low.N_dc_train, low[f"n_{s}"]))})
            res.add_finding(f"(Mô tả) Donor {SPLIT_VI[s]}: {len(low)} lớp có mặt nhưng N_d,c < {m_f} "
                            f"({int(low[f'n_{s}'].sum()):,} tế bào): {cov[-1]['classes'] or 'không có'}.")
        res.add_table("coverage_val_test_descriptive", pd.DataFrame(cov))
        return ndc, n_split

    def _split_counts(self, res, ct_cd, ndc, n_split, n) -> None:
        """Số tế bào mỗi split trước lọc, và quy tắc lọc nào tái lập được số §3.1 của protocol."""
        ref = self.params["protocol_split_counts"]
        nd9 = (ct_cd > 0).sum(1)
        rules = [("không lọc (mọi lớp)", "-", ndc >= 0)] \
            + [(f"N_dc_train ≥ {m}", "7 donor train", ndc >= m) for m in range(1, N_TR + 1)] \
            + [(f"có mặt ở ≥ {j}/{len(DONOR_ORDER)} donor", "cả 9 donor (rò rỉ)", nd9 >= j) for j in range(1, len(DONOR_ORDER) + 1)]
        tab = pd.DataFrame([{"quy_tắc": r, "nguồn_nhãn": src, "n_classes": int(k.sum()), **n_split[k].sum().astype(int)}
                            for r, src, k in rules])
        tab["khớp_protocol_3_1"] = (tab[SPLITS] == pd.Series(ref)).all(1)
        res.add_table("split_counts_vs_protocol", tab)
        tot, match = tab.iloc[0][SPLITS], tab[tab["khớp_protocol_3_1"]]
        res.add_finding(f"Trước lọc: train {tot['train']:,} / validation {tot['val']:,} / test {tot['test']:,}; §3.1 ghi "
                        f"{ref['train']:,} / {ref['val']:,} / {ref['test']:,}. Quy tắc tái lập §3.1: "
                        + ("; ".join(f"{r.quy_tắc} [{r.nguồn_nhãn}]" for r in match.itertuples()) or "không có") + ".")
        if n == self.params["full_n_cells"]:
            res.add_check("Số §3.1 của protocol được giải thích bởi một quy tắc lọc đã biết", len(match) > 0,
                          f"quy tắc khớp: {list(match.quy_tắc)}; trước lọc: {dict(tot)}")

    # ---------------------------------------------------------------- figures
    def _fig_classes(self, res, cnt, ndc, n):
        K = len(cnt)
        cmap = ListedColormap(plt.cm.viridis(np.linspace(0, 1, N_TR + 1)))
        norm = BoundaryNorm(np.arange(-0.5, N_TR + 1.5), cmap.N)
        fig, ax = plt.subplots(figsize=(10, 0.27 * K + 1.8))
        ax.barh(np.arange(K), cnt.values, color=cmap(norm(ndc.loc[cnt.index].values)), edgecolor="0.3", linewidth=0.4)
        for i, v in enumerate(cnt.values):
            ax.text(v * 1.08, i, f"{v:,}", va="center", fontsize=7)
        ax.set_yticks(np.arange(K), cnt.index, fontsize=8)
        ax.invert_yaxis()
        ax.set(xscale="log", xlim=(cnt.min() / 1.5, cnt.max() * 2.5), xlabel="Số tế bào (log)",
               title=f"{K} lớp cell_type ({tag(n)}, 9 donor); màu = N_d,c (7 donor train)")
        ax.grid(axis="x", which="both", alpha=0.25)
        fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), ax=ax, ticks=range(N_TR + 1), pad=0.01,
                     fraction=0.03).set_label("N_d,c")
        res.add_figure("fig_class_distribution", fig,
                       f"Số tế bào mỗi lớp, màu = N_d,c (7 donor train), {tag(n)}.")

    def _fig_heat_cd(self, res, ct, n):
        vals = ct.to_numpy()
        cmap = plt.cm.viridis.copy()
        cmap.set_bad("0.85")
        fig, ax = plt.subplots(figsize=(9.5, 0.27 * len(ct) + 2.2))
        im = ax.imshow(np.ma.masked_equal(vals, 0), aspect="auto", cmap=cmap, norm=LogNorm(vmin=1, vmax=max(2, vals.max())))
        heatmap_text(ax, im, vals, fmt="{}", fontsize=6)
        ax.set_yticks(range(len(ct)), ct.index, fontsize=8)
        ax.set_xticks(range(len(DONOR_ORDER)), [donor_tick(d) for d in DONOR_ORDER], fontsize=8)
        ax.xaxis.tick_top()
        _split_boundaries(ax)
        fig.colorbar(im, ax=ax, pad=0.01, fraction=0.04).set_label("Số tế bào (log); ô xám = 0")
        ax.set_title(f"Lớp × donor ({tag(n)}) — train | validation | test", pad=34)
        res.add_figure("fig_heatmap_celltype_donor", fig,
                       f"Số tế bào theo lớp × donor, {tag(n)}.")

    def _fig_donor_site(self, res, ct, n):
        vals = ct.to_numpy()
        cmap = plt.cm.viridis.copy()
        cmap.set_bad("0.85")
        fig, ax = plt.subplots(figsize=(6.5, 5.2))
        im = ax.imshow(np.ma.masked_equal(vals, 0), cmap=cmap, aspect="auto", vmin=0, vmax=vals.max())
        heatmap_text(ax, im, vals)
        ax.set_xticks(range(ct.shape[1]), ct.columns)
        ax.set_yticks(range(len(ct)), [donor_tick(d, " ") for d in ct.index], fontsize=8)
        ax.set(xlabel="Site", ylabel="Donor (vai trò)", title=f"Donor × Site ({tag(n)})")
        fig.colorbar(im, ax=ax, pad=0.02).set_label("Số tế bào; ô xám = 0")
        res.add_figure("fig_heatmap_donor_site", fig,
                       f"Số tế bào theo donor × site, {tag(n)}.")

    def _fig_composition(self, res, ct, n):
        top_n = min(self.params["top_n_composition"], len(OKABE))
        prop = ct.div(ct.sum(0), axis=1)
        parts = prop.loc[ct.sum(1).nlargest(top_n).index]
        parts.loc["Các lớp khác"] = 1 - parts.sum(0)
        fig, ax = plt.subplots(figsize=(11, 5.5))
        x, bottom = np.arange(len(DONOR_ORDER)), np.zeros(len(DONOR_ORDER))
        for (cls, row), col in zip(parts.iterrows(), OKABE[:top_n] + ["0.8"]):
            h = 100 * row.to_numpy()
            ax.bar(x, h, bottom=bottom, color=col, edgecolor="white", linewidth=0.5, label=cls)
            for xi in np.flatnonzero(h >= 4):
                ax.text(xi, bottom[xi] + h[xi] / 2, f"{h[xi]:.0f}", ha="center", va="center", fontsize=7)
            bottom += h
        ax.set_xticks(x, [f"{donor_tick(d)}\nn={int(ct[d].sum()):,}" for d in DONOR_ORDER], fontsize=8)
        _split_boundaries(ax)
        ax.set(ylim=(0, 100), ylabel="% tế bào của donor", title=f"Thành phần lớp theo donor: {top_n} lớp lớn nhất ({tag(n)})")
        ax.legend(bbox_to_anchor=(1.01, 1), loc="upper left", fontsize=8, title="cell_type", reverse=True)
        res.add_figure("fig_composition_by_donor", fig,
                       f"Tỷ lệ {top_n} lớp lớn nhất trong mỗi donor, {tag(n)}.")

    def _fig_cramer(self, res, vmap, n):
        names = ["cell_type", "DonorID", "Site"]
        M = np.eye(3)
        for key, v in vmap.items():
            a, b = [names.index(s.strip()) for s in key.split("×")]
            M[a, b] = M[b, a] = v
        fig, ax = plt.subplots(figsize=(5.2, 4.4))
        im = ax.imshow(M, cmap="cividis", vmin=0, vmax=1)
        heatmap_text(ax, im, M, fmt="{:.3f}", fontsize=10)
        ax.set_xticks(range(3), names); ax.set_yticks(range(3), names)
        fig.colorbar(im, ax=ax).set_label("Cramér's V")
        ax.set_title(f"Cramér's V ({tag(n)}, 9 donor)")
        res.add_figure("fig_cramers_v", fig,
                       f"Cramér's V giữa cell_type, DonorID, Site, {tag(n)}.")

    def _fig_hist(self, res, ndc, K):
        m_f = self.params["support_threshold"]
        hist = ndc.value_counts().reindex(range(N_TR + 1), fill_value=0)
        fig, ax = plt.subplots(figsize=(7, 4.2))
        ax.bar(hist.index, hist.values, color=BLUE, edgecolor="0.2")
        for k, v in hist.items():
            ax.text(k, v + 0.3, str(v), ha="center", va="bottom", fontsize=9)
        ax.axvline(m_f - 0.5, color=VERMIL, ls="--", lw=1.5, label=f"m_f = {m_f} (protocol §6.1)")
        ax.set(xticks=hist.index, xlabel="N_d,c = số donor train có ≥ 1 tế bào của lớp", ylabel="Số lớp",
               ylim=(0, hist.max() * 1.15 + 1), title=f"Hỗ trợ donor của {K} lớp (chỉ 7 donor train)")
        ax.legend()
        res.add_figure("fig_hist_N_dc_train", fig,
                       f"Số lớp theo N_d,c ({K} lớp, chỉ 7 donor train).")
