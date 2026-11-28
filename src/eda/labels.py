"""Bước EDA `labels`: phân bố nhãn, donor, site, bảng chéo, liên kết (chi-square, Cramér's V),
bảng audit donor–site–class (protocol §3.2) và hỗ trợ lớp chỉ từ donor train (protocol §6)."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import BoundaryNorm, ListedColormap, LogNorm
from scipy import stats
from scipy.stats.contingency import association

from .base import TEST_DONOR, TRAIN_DONORS, VAL_DONOR, EDAContext, EDAResult, EDAStep, register

META_COLS = ["DonorAge", "DonorGender", "DonorBMI", "DonorBloodType", "DonorRace", "Ethnicity",
             "DonorSmoker", "QCMeds", "VendorLot", "Samplename", "batch"]
ROLE_VI = {"train": "train", "val": "validation", "test": "test"}
# Okabe–Ito (bỏ màu đen) + 3 màu Paul Tol: an toàn cho người mù màu; lớp còn lại tô xám.
PALETTE = ["#E69F00", "#56B4E9", "#009E73", "#F0E442", "#0072B2", "#D55E00", "#CC79A7",
           "#882255", "#44AA99", "#999933"]


def _txt(im, v) -> str:
    """Màu chữ đọc được trên ô heatmap (đen trên nền sáng, trắng trên nền tối, xám cho ô 0)."""
    if v == 0:
        return "0.4"
    r, g, b, _ = im.cmap(im.norm(v))
    return "black" if 0.299 * r + 0.587 * g + 0.114 * b > 0.5 else "white"


def _uniq(s: pd.Series) -> str:
    return "; ".join(sorted(map(str, pd.unique(s.dropna()))))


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
        p = self.params
        res = EDAResult()
        obs = ctx.obs
        n = ctx.adata.n_obs
        y = obs["cell_type"].astype(str)
        donor = ctx.donor
        site = obs["Site"].astype(str)
        role = pd.Series(np.select([ctx.scope_mask("train"), ctx.scope_mask("val"), ctx.scope_mask("test")],
                                   ["train", "val", "test"], "none"), index=obs.index)
        m_f = p["support_threshold"]

        # ---------- kiểm tra cơ bản ----------
        n_missing = {c: int(obs[c].isna().sum()) for c in ("cell_type", "DonorID", "Site")}
        res.add_check("Không thiếu cell_type/DonorID/Site", sum(n_missing.values()) == 0, f"số thiếu: {n_missing}")
        donors_data = set(donor.unique())
        proto = set(TRAIN_DONORS) | {VAL_DONOR, TEST_DONOR}
        res.add_check(
            "Tập donor trong dữ liệu = 7 train + 1 val + 1 test (rời nhau)",
            donors_data == proto and len(set(TRAIN_DONORS)) == 7 and VAL_DONOR not in TRAIN_DONORS
            and TEST_DONOR not in TRAIN_DONORS and VAL_DONOR != TEST_DONOR,
            f"dữ liệu: {sorted(donors_data)}; thiếu so với protocol: {sorted(proto - donors_data)}; "
            f"thừa: {sorted(donors_data - proto)}",
        )
        res.add_check("Mọi tế bào được gán đúng một vai trò split", int((role == "none").sum()) == 0,
                      f"{int((role == 'none').sum())} tế bào không thuộc donor nào của protocol")

        # ---------- 1. phân bố cell_type ----------
        cnt = y.value_counts()
        cnt = cnt[cnt > 0]
        K = len(cnt)
        pc = cnt / n
        H = float(stats.entropy(pc.to_numpy()))
        k_eff, J, IR = float(np.exp(H)), H / np.log(K), cnt.iloc[0] / cnt.iloc[-1]
        res.add_check("Tổng số đếm cell_type = số tế bào; tỷ lệ cộng 100%",
                      int(cnt.sum()) == n and abs(pc.sum() - 1) < 1e-9, f"tổng={int(cnt.sum())}, n={n}")
        res.add_finding(
            f"{K} lớp trên {n:,} tế bào. Lớn nhất: '{cnt.index[0]}' {cnt.iloc[0]:,} tế bào ({100 * pc.iloc[0]:.2f}%); "
            f"nhỏ nhất: '{cnt.index[-1]}' {cnt.iloc[-1]:,} ({100 * pc.iloc[-1]:.3f}%); tỷ số mất cân bằng IR={IR:,.1f}. "
            f"H={H:.3f} nat, K_eff=e^H={k_eff:.1f} (so với K={K}), độ đều J={J:.3f}; "
            f"{int((pc.cumsum() <= 0.5).sum()) + 1} lớp lớn nhất đã chiếm ≥50% tế bào.")
        res.add_table("summary_class_distribution", pd.DataFrame({
            "chỉ_số": ["n_cells", "K", "max_n", "min_n", "imbalance_ratio", "entropy_H_nat", "K_eff_expH",
                       "pielou_J"],
            "giá_trị": [n, K, int(cnt.iloc[0]), int(cnt.iloc[-1]), IR, H, k_eff, J]}))

        for col, s in (("DonorID", donor), ("Site", site)):
            vc = s.value_counts().sort_index()
            df = pd.DataFrame({col: vc.index, "n_cells": vc.values, "pct": 100 * vc.values / n})
            if col == "DonorID":
                df.insert(1, "split", [ROLE_VI[role[donor == d].iloc[0]] for d in vc.index])
            res.add_table(f"counts_{col.lower()}", df)

        # ---------- 2. bảng chéo ----------
        donor_order = [d for d in (*TRAIN_DONORS, VAL_DONOR, TEST_DONOR) if d in donors_data]
        class_order = list(cnt.index)
        ct_cd = pd.crosstab(y, donor).reindex(index=class_order, columns=donor_order, fill_value=0)
        ct_cs = pd.crosstab(y, site).reindex(index=class_order, fill_value=0)
        ct_ds = pd.crosstab(donor, site).reindex(index=donor_order, fill_value=0)
        for nm, ct, (a, b) in (("donor_site", ct_ds, (donor, site)), ("celltype_donor", ct_cd, (y, donor)),
                               ("celltype_site", ct_cs, (y, site))):
            res.add_check(f"Tổng bảng chéo {nm} = số tế bào", int(ct.to_numpy().sum()) == n,
                          f"tổng={int(ct.to_numpy().sum())}")
            res.add_table(f"crosstab_{nm}_counts", ct.rename_axis(columns=None).reset_index())
            rp = pd.crosstab(a, b, normalize="index").reindex_like(ct)
            res.add_table(f"crosstab_{nm}_rowprop", rp.rename_axis(columns=None).reset_index())

        sites_per_donor = (ct_ds > 0).sum(1)
        multi = sites_per_donor[sites_per_donor > 1]
        res.add_finding(
            f"{len(donor_order)} donor, {ct_ds.shape[1]} site. Donor đo ở >1 site: "
            + (", ".join(f"{d} ({int(k)} site)" for d, k in multi.items()) or "không có")
            + f"; {int((sites_per_donor == 1).sum())} donor còn lại nằm trọn trong một site → donor và site gần "
              "như trùng nhau (confounded).")
        site_of = {d: _uniq(site[donor == d]) for d in donor_order}
        tr_sites = {s for d in TRAIN_DONORS if d in site_of for s in site_of[d].split("; ")}
        for d, lab in ((VAL_DONOR, "validation"), (TEST_DONOR, "test")):
            if d in site_of:
                ss = site_of[d].split("; ")
                n_tr_same = {s: sum(s in site_of[t].split("; ") for t in TRAIN_DONORS if t in site_of) for s in ss}
                res.add_finding(f"Donor {lab} {d} thuộc site {site_of[d]}; số donor train cùng site: {n_tr_same} "
                                f"(site có donor train: {sorted(tr_sites)}).")

        # ---------- 3. liên kết ----------
        pairs = {"cell_type × DonorID": ct_cd, "cell_type × Site": ct_cs, "DonorID × Site": ct_ds}
        rows, vmap = [], {}
        for nm, ct in pairs.items():
            O = ct.loc[ct.sum(1) > 0, ct.sum(0) > 0].to_numpy()
            chi2, pval, dof, E = stats.chi2_contingency(O, correction=False)
            v = float(association(O, method="cramer"))
            rows.append({"cặp_biến": nm, "r": O.shape[0], "k": O.shape[1], "n": n, "chi2": chi2, "dof": dof,
                         "p_value": pval, "log10_p": stats.chi2.logsf(chi2, dof) / np.log(10),
                         "cramers_v": v, "pct_E_lt5": 100 * (E < 5).mean()})
            vmap[nm] = v
        assoc = pd.DataFrame(rows)
        res.add_table("association_chi2_cramers_v", assoc)
        res.add_finding("Liên kết (Cramér's V; p-value χ²): " + "; ".join(
            f"{r_['cặp_biến']}: V={r_['cramers_v']:.3f}, "
            + (f"log10 p={r_['log10_p']:.0f}" if np.isfinite(r_["log10_p"]) else "p < 1e-300 (tràn số dấu phẩy động)")
            + f", {r_['pct_E_lt5']:.0f}% ô E<5" for _, r_ in assoc.iterrows())
            + ". p-value ~0 ở mọi cặp do n lớn; so sánh bằng V.")

        # ---------- 4. audit donor ----------
        audit = []
        for d in donor_order:
            m = (donor == d).to_numpy()
            c = y[m].value_counts()
            c = c[c > 0]
            row = {"DonorID": d, "split": ROLE_VI[role[m].iloc[0]], "Site": site_of[d], "n_cells": int(m.sum()),
                   "n_classes": len(c)}
            for i in range(p["top_k"]):
                row[f"top{i + 1}"] = f"{c.index[i]} ({100 * c.iloc[i] / m.sum():.1f}%)" if i < len(c) else ""
            for col in META_COLS:
                if col in obs:
                    row[col] = _uniq(obs.loc[m, col])
            audit.append(row)
        audit = pd.DataFrame(audit)
        res.add_table("donor_audit", audit)
        res.add_check("Tổng n_cells bảng audit donor = số tế bào", int(audit.n_cells.sum()) == n,
                      f"tổng={int(audit.n_cells.sum())}")
        multi_meta = [c for c in META_COLS if c in audit and audit[c].str.contains(";").any()]
        res.add_finding(
            f"Số lớp quan sát mỗi donor: {audit.n_classes.min()}–{audit.n_classes.max()} "
            f"(validation {VAL_DONOR}: {audit.set_index('DonorID').n_classes.get(VAL_DONOR, 0)}, "
            f"test {TEST_DONOR}: {audit.set_index('DonorID').n_classes.get(TEST_DONOR, 0)}). Số tế bào mỗi donor: "
            f"{audit.n_cells.min():,}–{audit.n_cells.max():,}. Metadata nhận >1 giá trị trong cùng donor: "
            f"{multi_meta or 'không có'} (do donor đo ở nhiều site/batch).")

        # ---------- 5. hỗ trợ lớp (CHỈ donor train) ----------
        tr = ctx.scope_mask("train")
        ndc = (ct_cd[[d for d in TRAIN_DONORS if d in ct_cd]] > 0).sum(1)
        res.add_check("N_d,c chỉ dùng tế bào donor train và nằm trong [0, 7]",
                      int(ct_cd[[d for d in TRAIN_DONORS if d in ct_cd]].to_numpy().sum()) == int(tr.sum())
                      and ndc.between(0, len(TRAIN_DONORS)).all(),
                      f"tế bào dùng = {int(tr.sum()):,} (train); min={ndc.min()}, max={ndc.max()}")
        n_split = {s: ct_cd.loc[:, [d for d in donor_order if role[donor == d].iloc[0] == s]].sum(1)
                   for s in ("train", "val", "test")}
        support = pd.DataFrame({"cell_type": class_order, "N_dc_train": ndc.values,
                                "n_train": n_split["train"].values, "n_val": n_split["val"].values,
                                "n_test": n_split["test"].values, "n_total": cnt.values})
        support["min_cells_per_train_donor_present"] = [
            int(r_[r_ > 0].min()) if (r_ > 0).any() else 0
            for _, r_ in ct_cd[[d for d in TRAIN_DONORS if d in ct_cd]].iterrows()]
        support = support.sort_values(["N_dc_train", "n_train"], ascending=[True, True]).reset_index(drop=True)
        res.add_table("class_support_train_only", support)
        hist = ndc.value_counts().reindex(range(len(TRAIN_DONORS) + 1), fill_value=0)
        res.add_table("hist_N_dc_train", pd.DataFrame({"N_dc_train": hist.index, "n_classes": hist.values}))
        res.add_finding(
            "Số lớp theo N_d,c (số donor train có ≥1 tế bào, chỉ 7 donor train): "
            + ", ".join(f"{k}: {v}" for k, v in hist.items() if v) + f". {int((ndc >= m_f).sum())}/{K} lớp có "
            f"N_d,c ≥ m_f={m_f}; {int((ndc == len(TRAIN_DONORS)).sum())} lớp có mặt ở cả 7 donor train. "
            "Đây là đầu vào cho quy tắc C_train (§6.2); bước EDA không khóa danh sách lớp.")

        # số tế bào mỗi split, trước lọc, vs §3.1
        tot = {s: int(n_split[s].sum()) for s in ("train", "val", "test")}
        ref = p["protocol_split_counts"]
        rules = [{"quy_tắc": "không lọc (mọi lớp)", "nguồn_nhãn": "-", "n_classes": K, **tot}]
        for mm in range(1, len(TRAIN_DONORS) + 1):
            keep = ndc >= mm
            rules.append({"quy_tắc": f"N_dc_train ≥ {mm}", "nguồn_nhãn": "7 donor train", "n_classes": int(keep.sum()),
                          **{s: int(n_split[s][keep].sum()) for s in tot}})
        nd9 = (ct_cd > 0).sum(1)
        for j in range(1, len(donor_order) + 1):
            keep = nd9 >= j
            rules.append({"quy_tắc": f"có mặt ở ≥ {j}/{len(donor_order)} donor", "nguồn_nhãn": "cả 9 donor (rò rỉ)",
                          "n_classes": int(keep.sum()), **{s: int(n_split[s][keep].sum()) for s in tot}})
        rules = pd.DataFrame(rules)
        rules["khớp_protocol_3_1"] = (rules[["train", "val", "test"]] == pd.Series(ref)).all(1)
        res.add_table("split_counts_vs_protocol", rules)
        res.add_check("n_train + n_val + n_test (trước lọc) = số tế bào", sum(tot.values()) == n, f"{tot}, n={n}")
        match = rules[rules["khớp_protocol_3_1"]]
        res.add_finding(
            f"Số tế bào mỗi split trước mọi lọc lớp: train {tot['train']:,}, validation {tot['val']:,}, test "
            f"{tot['test']:,}; protocol §3.1 ghi 'trước khi lọc benchmark' {ref['train']:,} / {ref['val']:,} / "
            f"{ref['test']:,} (chênh {tot['train'] - ref['train']:+,} / {tot['val'] - ref['val']:+,} / "
            f"{tot['test'] - ref['test']:+,}). "
            + (f"Số §3.1 trùng khớp với quy tắc: {'; '.join(match.quy_tắc + ' [' + match.nguồn_nhãn + ', ' + match.n_classes.astype(str) + ' lớp]')}"
               " — tức số §3.1 là số SAU lọc lớp" + (", và quy tắc đó dùng nhãn donor validation/test" if
                                                    match.nguồn_nhãn.str.contains("9").all() else "") + "."
               if len(match) else "Không quy tắc nào được thử tái lập đúng số §3.1."))
        if n == p["full_n_cells"]:
            res.add_check(
                "Số §3.1 của protocol được giải thích bởi một quy tắc lọc đã biết", len(match) > 0,
                f"quy tắc khớp: {list(match.quy_tắc)}; các số §3.1 KHÔNG phải số trước lọc "
                f"(trước lọc: {tot})" if len(match) else f"không tái lập được {ref}; trước lọc: {tot}")
        else:
            res.add_finding(f"Bỏ qua đối chiếu chính xác với §3.1 vì dữ liệu có {n:,} tế bào "
                            f"(không phải bản đầy đủ {p['full_n_cells']:,}).")

        # coverage mô tả
        cov = []
        for s, lab in (("val", "validation"), ("test", "test")):
            present = support[support[f"n_{s}"] > 0]
            low = present[present.N_dc_train < m_f]
            cov.append({"split": lab, "n_classes_present": len(present), f"n_classes_N_dc_lt_{m_f}": len(low),
                        "n_cells_in_those_classes": int(low[f"n_{s}"].sum()),
                        "classes": "; ".join(f"{c} (N_dc={k}, n={v})" for c, k, v in
                                             zip(low.cell_type, low.N_dc_train, low[f"n_{s}"]))})
        cov = pd.DataFrame(cov)
        res.add_table("coverage_val_test_descriptive", cov)
        for _, r_ in cov.iterrows():
            res.add_finding(
                f"(Mô tả, không dùng để chọn lớp) Donor {r_['split']}: {r_['n_classes_present']} lớp có mặt, trong "
                f"đó {r_[f'n_classes_N_dc_lt_{m_f}']} lớp có N_d,c<{m_f} ở train ({r_['n_cells_in_those_classes']:,} "
                f"tế bào): {r_['classes'] or 'không có'}.")

        # ---------- 6. hình ----------
        self._fig_classes(res, cnt, ndc, n)
        self._fig_heat_cd(res, ct_cd, donor_order, role, donor, n)
        self._fig_donor_site(res, ct_ds, donor_order, role, donor, n)
        self._fig_composition(res, ct_cd, donor_order, role, donor, n, p["top_n_composition"])
        self._fig_cramer(res, vmap, n)
        self._fig_hist(res, hist, m_f, K)
        return res

    # ---------------------------------------------------------------- figures
    @staticmethod
    def _dlabel(d, role, donor):
        return f"{d}\n({ROLE_VI[role[donor == d].iloc[0]]})"

    def _fig_classes(self, res, cnt, ndc, n):
        K = len(cnt)
        nmax = len(TRAIN_DONORS)
        cmap = ListedColormap(plt.cm.viridis(np.linspace(0, 1, nmax + 1)))
        norm = BoundaryNorm(np.arange(-0.5, nmax + 1.5), cmap.N)
        fig, ax = plt.subplots(figsize=(10, 0.27 * K + 1.8))
        yy = np.arange(K)
        ax.barh(yy, cnt.values, color=cmap(norm(ndc.loc[cnt.index].values)), edgecolor="0.3", linewidth=0.4)
        for i, v in enumerate(cnt.values):
            ax.text(v * 1.08, i, f"{v:,}", va="center", fontsize=7)
        ax.set_yticks(yy, cnt.index, fontsize=8)
        ax.invert_yaxis()
        ax.set_xscale("log")
        ax.set_xlim(cnt.min() / 1.5, cnt.max() * 2.5)
        ax.set_xlabel("Số tế bào (thang log)")
        ax.set_title(f"Phân bố {K} lớp cell_type (n = {n:,} tế bào, cả 9 donor); màu = N_d,c (chỉ 7 donor train)")
        ax.grid(axis="x", which="both", alpha=0.25)
        sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
        cb = fig.colorbar(sm, ax=ax, ticks=range(nmax + 1), pad=0.01, fraction=0.03)
        cb.set_label("N_d,c: số donor train có lớp")
        res.add_figure("fig_class_distribution", fig,
                       f"Số tế bào mỗi lớp `cell_type` trên toàn bộ {n:,} tế bào, sắp giảm dần, trục log; số cạnh thanh là "
                       "số tế bào. Màu thanh là N_d,c — số donor trong 7 donor train có ít nhất một tế bào của lớp (tính "
                       "chỉ trên train). Đọc: thanh ngắn và màu tối = lớp hiếm và ít donor hỗ trợ, dễ bị loại khỏi "
                       "benchmark hoặc có F1 không ổn định. Kỳ vọng nếu dữ liệu hợp lệ: phân bố đuôi dài (vài lớp lớn, nhiều "
                       "lớp nhỏ), lớp lớn thường có N_d,c=7, lớp ít donor tập trung ở đuôi.")

    def _fig_heat_cd(self, res, ct, donor_order, role, donor, n):
        K = ct.shape[0]
        fig, ax = plt.subplots(figsize=(9.5, 0.27 * K + 2.2))
        data = np.ma.masked_equal(ct.to_numpy(), 0)
        cmap = plt.cm.viridis.copy()
        cmap.set_bad("0.85")
        im = ax.imshow(data, aspect="auto", cmap=cmap, norm=LogNorm(vmin=1, vmax=max(2, ct.to_numpy().max())),
                       interpolation="nearest")
        vals = ct.to_numpy()
        for i in range(K):
            for j in range(ct.shape[1]):
                ax.text(j, i, f"{vals[i, j]}", ha="center", va="center", fontsize=6, color=_txt(im, vals[i, j]))
        ax.set_yticks(range(K), ct.index, fontsize=8)
        ax.set_xticks(range(len(donor_order)), [self._dlabel(d, role, donor) for d in donor_order], fontsize=8)
        ax.xaxis.tick_top()
        n_tr = sum(d in TRAIN_DONORS for d in donor_order)
        for x in (n_tr - 0.5, n_tr + 0.5):
            ax.axvline(x, color="red", lw=2)
        cb = fig.colorbar(im, ax=ax, pad=0.01, fraction=0.04)
        cb.set_label("Số tế bào (thang log); ô xám = 0")
        ax.set_title(f"Số tế bào theo lớp × donor (n = {n:,}, cả 9 donor) — train | validation | test", pad=34)
        res.add_figure("fig_heatmap_celltype_donor", fig,
                       f"Bảng chéo lớp × donor trên {n:,} tế bào; số trong ô là số tế bào, màu theo thang log, ô xám là 0 "
                       "tế bào. Cột chia bởi vạch đỏ: 7 donor train | donor validation 13272 | donor test 28045; hàng sắp "
                       "theo tổng số tế bào giảm dần. Đọc: hàng nhiều ô xám = lớp đặc thù donor; cột donor validation/test "
                       "có ô khác 0 ở hàng mà train gần như xám = lớp donor mới gần như không được học. Kỳ vọng: lớp lớn "
                       "có mặt ở mọi donor; ô 0 tập trung ở các lớp nhỏ phía dưới.")

    def _fig_donor_site(self, res, ct, donor_order, role, donor, n):
        fig, ax = plt.subplots(figsize=(6.5, 5.2))
        vals = ct.to_numpy()
        cmap = plt.cm.viridis.copy()
        cmap.set_bad("0.85")
        im = ax.imshow(np.ma.masked_equal(vals, 0), cmap=cmap, aspect="auto", vmin=0, vmax=vals.max())
        for i in range(vals.shape[0]):
            for j in range(vals.shape[1]):
                ax.text(j, i, f"{vals[i, j]:,}", ha="center", va="center", fontsize=8, color=_txt(im, vals[i, j]))
        ax.set_xticks(range(ct.shape[1]), ct.columns)
        ax.set_yticks(range(len(donor_order)), [self._dlabel(d, role, donor).replace("\n", " ") for d in donor_order],
                      fontsize=8)
        ax.set_xlabel("Site")
        ax.set_ylabel("Donor (vai trò split)")
        fig.colorbar(im, ax=ax, pad=0.02).set_label("Số tế bào; ô xám = 0")
        ax.set_title(f"Donor × Site (n = {n:,} tế bào)")
        res.add_figure("fig_heatmap_donor_site", fig,
                       f"Số tế bào theo donor (hàng, kèm vai trò train/validation/test) × site (cột), n = {n:,}. Ô xám = "
                       "0. Đọc: hàng chỉ có một ô khác 0 = donor nằm trọn trong một site; cột chỉ có một donor = site trùng "
                       "với donor đó. Kỳ vọng với dữ liệu này: hầu hết donor chỉ thuộc một site, một donor xuất hiện ở "
                       "mọi site (donor nối các site) → donor và site bị gộp lẫn (confounded).")

    def _fig_composition(self, res, ct, donor_order, role, donor, n, top_n):
        top_n = min(top_n, len(PALETTE))
        top = list(ct.sum(1).sort_values(ascending=False).index[:top_n])
        prop = ct.div(ct.sum(0), axis=1)
        parts = prop.loc[top].copy()
        parts.loc["Các lớp khác"] = 1 - parts.sum(0)
        colors = PALETTE[:len(top)] + ["0.8"]
        fig, ax = plt.subplots(figsize=(11, 5.5))
        bottom = np.zeros(len(donor_order))
        x = np.arange(len(donor_order))
        for (cls, row), col in zip(parts.iterrows(), colors):
            ax.bar(x, 100 * row.values, bottom=bottom, color=col, edgecolor="white", linewidth=0.5, label=cls)
            for xi, (b, h) in enumerate(zip(bottom, 100 * row.values)):
                if h >= 4:
                    ax.text(xi, b + h / 2, f"{h:.0f}", ha="center", va="center", fontsize=7)
            bottom += 100 * row.values
        ax.set_xticks(x, [f"{self._dlabel(d, role, donor)}\nn={int(ct[d].sum()):,}" for d in donor_order], fontsize=8)
        n_tr = sum(d in TRAIN_DONORS for d in donor_order)
        for xx in (n_tr - 0.5, n_tr + 0.5):
            ax.axvline(xx, color="black", lw=1.5, ls="--")
        ax.set_ylim(0, 100)
        ax.set_ylabel("% tế bào của donor")
        ax.set_title(f"Thành phần lớp theo donor: {top_n} lớp lớn nhất + nhóm còn lại (n = {n:,}, cả 9 donor)")
        ax.legend(bbox_to_anchor=(1.01, 1), loc="upper left", fontsize=8, title="cell_type", reverse=True)
        res.add_figure("fig_composition_by_donor", fig,
                       f"Mỗi cột là 100% tế bào của một donor (n ghi dưới tên), chia theo {top_n} lớp lớn nhất toàn dữ liệu "
                       "và nhóm xám 'Các lớp khác'; số trong khối là % (chỉ ghi khi ≥4%). Vạch đứt tách train | validation | "
                       "test. Đọc: so chiều cao cùng một màu giữa các donor để thấy dịch chuyển phân bố nhãn (label shift). "
                       "Kỳ vọng: cùng nhóm lớp chính ở mọi donor nhưng tỷ lệ dao động rõ giữa donor — lý do Macro-F1 và "
                       "phân tầng theo lớp quan trọng.")

    def _fig_cramer(self, res, vmap, n):
        names = ["cell_type", "DonorID", "Site"]
        M = np.eye(3)
        for key, v in vmap.items():
            a, b = [names.index(s.strip()) for s in key.split("×")]
            M[a, b] = M[b, a] = v
        fig, ax = plt.subplots(figsize=(5.2, 4.4))
        im = ax.imshow(M, cmap="cividis", vmin=0, vmax=1)
        for i in range(3):
            for j in range(3):
                ax.text(j, i, f"{M[i, j]:.3f}", ha="center", va="center", color="white" if M[i, j] < 0.6 else "black")
        ax.set_xticks(range(3), names)
        ax.set_yticks(range(3), names)
        fig.colorbar(im, ax=ax).set_label("Cramér's V")
        ax.set_title(f"Cramér's V giữa các biến phân loại\n(n = {n:,} tế bào, cả 9 donor)")
        res.add_figure("fig_cramers_v", fig,
                       f"Ma trận Cramér's V (scipy.stats.contingency.association) giữa cell_type, DonorID, Site trên {n:,} tế bào; "
                       "đường chéo đặt bằng 1. Đọc: 0 = độc lập, 1 = một biến xác định hoàn toàn biến kia; p-value χ² đều ~0 "
                       "nên chỉ so độ lớn V. Kỳ vọng: DonorID×Site rất cao (donor và site gần trùng nhau); cell_type×DonorID "
                       "và cell_type×Site nhỏ đến vừa (thành phần lớp khác nhau giữa donor/site nhưng nhãn không do donor "
                       "quyết định).")

    def _fig_hist(self, res, hist, m_f, K):
        fig, ax = plt.subplots(figsize=(7, 4.2))
        ax.bar(hist.index, hist.values, color="#0072B2", edgecolor="0.2")
        for k, v in hist.items():
            ax.text(k, v + 0.3, str(v), ha="center", va="bottom", fontsize=9)
        ax.axvline(m_f - 0.5, color="#D55E00", ls="--", lw=1.5, label=f"m_f = {m_f} (protocol §6.1)")
        ax.set_xticks(hist.index)
        ax.set_xlabel("N_d,c = số donor train có ≥1 tế bào của lớp")
        ax.set_ylabel("Số lớp")
        ax.set_ylim(0, hist.max() * 1.15 + 1)
        ax.yaxis.get_major_locator().set_params(integer=True)
        ax.legend()
        ax.set_title(f"Hỗ trợ donor của {K} lớp (chỉ 7 donor train)")
        res.add_figure("fig_hist_N_dc_train", fig,
                       f"Số lớp (trên {K} lớp) theo N_d,c, tính CHỈ từ tế bào của 7 donor train (không dùng nhãn donor "
                       "13272/28045). Vạch đứt là ngưỡng m_f của protocol §6.1: lớp bên trái vạch không đủ hỗ trợ trong "
                       "fold-train. Đọc: cột ở N_d,c=7 là lớp có mặt ở mọi donor train. Kỳ vọng: đa số lớp ở N_d,c cao, một "
                       "đuôi nhỏ lớp đặc thù 1–2 donor. Hình này không khóa C_train (m chính thức tính từ fold manifest).")
