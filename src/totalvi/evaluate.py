"""
Đánh giá embedding totalVI theo Proposal_hoan_thien_ke_hoach_va_phan_cong3.md §5.2 ("Lượng thông tin được bảo tồn",
"Quan hệ giữa thành phần và đầu ra"); cấu hình configs/totalvi.yaml (totalvi_eval); lý thuyết docs/totalvi_eval.md.

1. Tái tạo trên donor validation: NLL RNA/ADT với z thật so với mô hình mốc z hoán vị giữa các tế bào (giữ library size),
   tương quan số đếm quan sát với giá trị tái tạo.
2. Liên hệ latent–nhãn trên train: MI, η², Kruskal–Wallis; silhouette trên cùng mẫu tế bào với PCA, so với PCA cùng d.
Xuất tham số encoder của từng mô hình ra encoder_params/d<n>.pkl. Donor test không được dùng.
"""

from __future__ import annotations

import pickle

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import silhouette_score

from src.eda.base import ROOT, EDAContext, EDAResult, EDAStep
from src.eda.plots import GEX_C, ADT_C, GREY, OKABE, suptitle
from src.preprocessing.pipeline import ASSIGNMENTS, fitted
from src.reduction.pca import ETA2_LEVELS, LABELS, SIL_LEVELS, association, level
from src.totalvi.encoder import emb_path, encode, load_embedding, load_model, model_dir
from src.totalvi.step import CFG, CONFIG
from src.totalvi.train import to_anndata

PCA_TABLES = ROOT / "results" / "reduction" / "pca" / "tables"


def reconstruct(model, adata, z: np.ndarray, seed: int, batch_size: int = 1024):
    """Decode z cho trước (giữ library size quan sát của từng tế bào): (NLL RNA, NLL ADT) mỗi tế bào và số đếm kỳ vọng.

    Dùng module scvi-tools: inference → generative → get_reconstruction_loss; kỳ vọng = `.mean` của phân phối.
    Nền protein được lấy mẫu trong decoder, nên cố định seed để so sánh cặp z thật / z hoán vị.
    """
    import torch
    from scvi import REGISTRY_KEYS
    from scvi.distributions import NegativeBinomial, NegativeBinomialMixture

    torch.manual_seed(seed)
    m = model.module.eval()
    out, i = [], 0
    with torch.no_grad():
        for t in model._make_data_loader(adata=adata, batch_size=batch_size, shuffle=False):
            gi = m._get_generative_input(t, m.inference(**m._get_inference_input(t)))
            n = len(gi["z"])
            gi["z"] = torch.as_tensor(z[i:i + n], device=gi["z"].device)
            i += n
            g = m.generative(**gi)
            px, py, eff = g["px_"], g["py_"], g["per_batch_efficiency"]
            nll_g, nll_p = m.get_reconstruction_loss(t[REGISTRY_KEYS.X_KEY], t[REGISTRY_KEYS.PROTEIN_EXP_KEY], px, py,
                                                     None, eff)
            mu_g = NegativeBinomial(mu=px["rate"], theta=px["r"]).mean
            mu_p = NegativeBinomialMixture(mu1=eff * py["rate_back"], mu2=eff * py["rate_fore"], theta1=py["r"],
                                           mixture_logits=py["mixing"]).mean
            out.append([x.cpu().numpy() for x in (nll_g, nll_p, mu_g, mu_p)])
    return [np.concatenate(c) for c in zip(*out)]


def feature_corr(obs: np.ndarray, mu: np.ndarray) -> float:
    """Trung vị theo đặc trưng của Pearson(log1p quan sát, log1p kỳ vọng) giữa các tế bào; bỏ đặc trưng hằng."""
    with np.errstate(invalid="ignore", divide="ignore"):
        r = stats.pearsonr(np.log1p(obs), np.log1p(mu), axis=0).statistic
    return float(np.nanmedian(r))


class TotalVIEvalStep(EDAStep):
    name = "totalvi_eval"
    title = "totalVI: embedding có mang thông tin không (tái tạo validation, liên hệ nhãn)"
    default_params = {**CFG["totalvi_eval"], "n_latent": CFG["totalvi"]["n_latent"], "seed": CFG["train"]["seed"],
                      "batch_key": CFG["train"]["batch_key"]}
    depends = [ASSIGNMENTS, CONFIG, PCA_TABLES / "plot_sample_cells.csv", PCA_TABLES / "silhouette.csv",
               ROOT / "src" / "totalvi" / "train.py", ROOT / "src" / "totalvi" / "encoder.py", ROOT / "src" / "reduction" / "pca.py",
               *[f for d in CFG["totalvi"]["n_latent"] for f in (model_dir(d) / "model.pt", emb_path(d))]]

    def run(self, ctx: EDAContext) -> EDAResult:
        res, p = EDAResult(), self.params
        prep, _, _, rows = fitted(ctx)
        a_va = to_anndata(ctx, rows["val"], prep.hvg, p["batch_key"])
        obs_g, obs_p = a_va.X.toarray(), a_va.obsm["protein_expression"].to_numpy()
        names = ctx.adata.obs_names.astype(str)
        plot_ids = pd.read_csv(PCA_TABLES / "plot_sample_cells.csv", dtype=str).cell_id

        rec, assoc, sil = [], [], []
        for d in p["n_latent"]:
            model, emb = load_model(d, a_va), load_embedding(d)
            tr = names.get_indexer(emb["cell_id_train"])
            self._export(res, model, d, a_va, ctx.out_dir / self.name / "encoder_params" / f"d{d}.pkl")
            res.add_check(f"d={d}: embedding đã lưu khớp encoder (mã hóa lại validation)",
                          np.allclose(emb["z_val"], encode(model, a_va), atol=1e-5)
                          and np.array_equal(emb["cell_id_val"], a_va.obs_names.to_numpy(str)), f"{emb['z_val'].shape}")
            res.add_check(f"d={d}: embedding train chỉ gồm tế bào train donor split", bool(np.isin(tr, rows["train"]).all()),
                          f"{len(tr):,} tế bào")
            lab = {k: ctx.obs[k].astype(str).to_numpy()[tr] for k in LABELS}
            sample = pd.Index(emb["cell_id_train"]).get_indexer(plot_ids)
            res.add_check(f"d={d}: mẫu silhouette trùng mẫu của PCA (§5.2)", bool((sample >= 0).all()), f"{(sample >= 0).sum():,}/{len(sample):,}")
            sample = sample[sample >= 0]
            rec += self._reconstruction(res, model, a_va, emb["z_val"], obs_g, obs_p, d)
            assoc.append(association(emb["z_train"], lab, p["seed"]).assign(n_latent=d))
            sil += [{"n_latent": d, "label": k, "silhouette": silhouette_score(emb["z_train"][sample], lab[k][sample])}
                    for k in LABELS]
        rec, assoc = pd.DataFrame(rec), pd.concat(assoc)
        sil = pd.DataFrame(sil).merge(pd.read_csv(PCA_TABLES / "silhouette.csv").rename(columns={"d": "n_latent", "silhouette": "silhouette_pca"}),
                                      on=["n_latent", "label"], how="left")
        res.add_table("reconstruction", rec)
        res.add_table("association_latent_labels", assoc)
        res.add_table("silhouette", sil)
        self._fig_rec(res, rec, a_va.n_obs)
        self._fig_sil(res, sil, len(sample))
        self._interpret(res, rec, assoc, sil)
        return res

    def _export(self, res, model, d, a_va, f):
        """Tham số encoder (state_dict, numpy) + danh sách gene/protein đầu vào → encoder_params/d<n>.pkl."""
        import scvi

        params = {"n_latent": d, "genes": a_va.var_names.tolist(), "proteins": a_va.obsm["protein_expression"].columns.tolist(),
                  "scvi_tools": scvi.__version__, "init_params": model.init_params_,
                  "encoder": {k: v.cpu().numpy() for k, v in model.module.encoder.state_dict().items()}}
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(pickle.dumps(params))
        back = pickle.loads(f.read_bytes())["encoder"]
        res.add_check(f"d={d}: encoder_params/d{d}.pkl đọc lại đúng tham số", all(np.array_equal(back[k], v) for k, v in params["encoder"].items()),
                      f"{len(back)} tensor, {sum(v.size for v in back.values()):,} tham số")

    def _reconstruction(self, res, model, a_va, z, obs_g, obs_p, d) -> list[dict]:
        nll_g, nll_p, mu_g, mu_p = reconstruct(model, a_va, z, self.params["seed"])
        perm = [reconstruct(model, a_va, z[np.random.default_rng(s).permutation(len(z))], self.params["seed"])
                for s in self.params["perm_seeds"]]
        rows = []
        for mod, real, base, o, mu, k in (("RNA", nll_g, [q[0] for q in perm], obs_g, mu_g, 2),
                                         ("ADT", nll_p, [q[1] for q in perm], obs_p, mu_p, 3),
                                         ("total", nll_g + nll_p, [q[0] + q[1] for q in perm], None, None, None)):
            b = np.array([x.mean() for x in base])
            row = {"n_latent": d, "modality": mod, "nll_real": real.mean(), "nll_perm_mean": b.mean(), "nll_perm_sd": b.std(ddof=1),
                   "nll_reduction": 1 - real.mean() / b.mean()}
            if o is not None:
                row |= {"corr_real": feature_corr(o, mu), "corr_perm": np.mean([feature_corr(o, q[k]) for q in perm])}
            rows.append(row)
            res.add_check(f"d={d}: NLL {mod} với z thật < mô hình mốc z hoán vị", row["nll_real"] < b.min(),
                          f"{row['nll_real']:.1f} vs {b.mean():.1f} ± {row['nll_perm_sd']:.1f}")
        return rows

    def _interpret(self, res, rec, assoc, sil):
        """Ngưỡng η² (Cohen 1988), silhouette (Kaufman & Rousseeuw 1990): docs/pca.md, docs/totalvi_eval.md."""
        for d, g in rec.groupby("n_latent"):
            g = g.set_index("modality")
            res.add_finding(f"d={d}: NLL/tế bào trên validation giảm {g.nll_reduction['RNA']:.1%} (RNA), {g.nll_reduction['ADT']:.1%} (ADT) "
                            f"so với z hoán vị; tương quan theo đặc trưng RNA {g.corr_real['RNA']:.2f} (mốc {g.corr_perm['RNA']:.2f}), "
                            f"ADT {g.corr_real['ADT']:.2f} (mốc {g.corr_perm['ADT']:.2f}).")
        tot = rec[rec.modality == "total"]
        res.add_interpretation(f"z của từng tế bào làm NLL tổng trên donor validation giảm {tot.nll_reduction.min():.1%}–{tot.nll_reduction.max():.1%} "
                               "so với cùng mô hình nhưng z hoán vị: latent mang thông tin riêng của tế bào và tổng quát hóa sang donor "
                               "chưa thấy. Đây là độ giảm NLL, không phải explained variance (§5.2).")
        best = assoc.groupby(["n_latent", "label"]).eta2.max().unstack()
        for d, r in best.iterrows():
            frac = (assoc[(assoc.n_latent == d) & (assoc.label == "cell_type")].eta2 >= 0.14).mean()
            res.add_interpretation(f"d={d}: η² lớn nhất với cell_type {r['cell_type']:.2f} ({level(r['cell_type'], ETA2_LEVELS)}), "
                                   f"DonorID {r['DonorID']:.2f} ({level(r['DonorID'], ETA2_LEVELS)}), Site {r['Site']:.2f} "
                                   f"({level(r['Site'], ETA2_LEVELS)}); {frac:.0%} chiều có η²(cell_type) ≥ 0,14.")
        s = sil.set_index(["n_latent", "label"])
        for d in sil.n_latent.unique():
            ct, dn, pc = s.loc[(d, "cell_type"), "silhouette"], s.loc[(d, "DonorID"), "silhouette"], s.loc[(d, "cell_type"), "silhouette_pca"]
            res.add_interpretation(f"d={d}: silhouette cell_type {ct:.2f} ({level(ct, SIL_LEVELS)}) so với DonorID {dn:.2f}; PCA cùng d: "
                                   f"{pc:.2f}. " + ("totalVI gom tế bào cùng loại tốt hơn PCA." if ct > pc else "totalVI không gom tế bào cùng loại tốt hơn PCA."))
        res.add_interpretation("Thước đo quyết định là Macro-F1 validation của Logistic Regression trên embedding, ở bước phân loại (§6, chọn cấu hình chính).")

    def _fig_rec(self, res, rec, n):
        t = rec[rec.modality != "total"].pivot(index="n_latent", columns="modality", values="nll_reduction")
        fig, ax = plt.subplots(figsize=(5.5, 3.8))
        t.plot.bar(ax=ax, color=[ADT_C, GEX_C], rot=0, width=0.7)
        ax.set(xlabel="n_latent", ylabel="Độ giảm NLL so với z hoán vị")
        ax.yaxis.set_major_formatter(plt.matplotlib.ticker.PercentFormatter(1))
        suptitle(fig, "Tái tạo trên donor validation", n, "validation")
        res.add_figure("nll_reduction", fig, f"Độ giảm NLL/tế bào khi dùng z thật thay vì z hoán vị, n = {n:,}.")

    def _fig_sil(self, res, sil, n):
        fig, axes = plt.subplots(1, len(LABELS), figsize=(11, 3.6), sharey=True)
        for ax, k in zip(axes, LABELS):
            t = sil[sil.label == k].set_index("n_latent")[["silhouette", "silhouette_pca"]]
            t.columns = ["totalVI", "PCA"]
            t.plot.bar(ax=ax, color=[OKABE[2], GREY], rot=0, width=0.7, legend=k == LABELS[0])
            ax.axhline(0, color="0.3", lw=0.8)
            ax.set(title=k, xlabel="d")
        axes[0].set(ylabel="Silhouette")
        suptitle(fig, "Silhouette theo nhãn: totalVI so với PCA", n, "mẫu train (cùng tập với PCA)")
        res.add_figure("silhouette_vs_pca", fig, f"Silhouette theo cell_type/DonorID/Site tại từng d, n = {n:,}.")
