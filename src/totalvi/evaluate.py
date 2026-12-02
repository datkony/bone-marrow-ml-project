"""
Đánh giá embedding totalVI bằng metric chuẩn của thư viện, theo cách các paper đánh giá; cấu hình configs/totalvi.yaml
(totalvi_eval); lý thuyết docs/totalvi_eval.md. Dùng toàn bộ chiều latent (quyết định của nhóm, không xếp hạng chiều).

1. Tái tạo trên donor validation (Gayoso et al. 2021; Proposal_hoan_thien_ke_hoach_va_phan_cong3.md §5.2): NLL gene/protein
   (`get_reconstruction_error`), ELBO (`get_elbo`), MAE và calibration error từ mẫu dự đoán hậu nghiệm.
2. Chất lượng embedding trên train (scIB, Luecken et al. 2022; NeurIPS 2021 joint embedding): `scib_metrics.Benchmarker`,
   PCA và totalVI cùng d trong một bảng.
3. Thống kê từng chiều latent (§5.2) và MI/η²/Kruskal với nhãn (§5.2, dùng chung với PCA).
Xuất tham số encoder ra encoder_params/d<n>.pkl. Donor test không được dùng.
"""

from __future__ import annotations

import pickle

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error

from src.eda.base import ROOT, EDAContext, EDAResult, EDAStep
from src.eda.plots import ADT_C, GEX_C, heatmap_text, suptitle
from src.preprocessing.pipeline import ASSIGNMENTS, fitted
from src.reduction.pca import LABELS, association, score_stats
from src.totalvi.encoder import emb_path, encode, load_embedding, load_model, model_dir
from src.totalvi.step import CFG, CONFIG
from src.totalvi.train import PROTEIN_KEY, to_anndata

MODS = {"rna": "gene", "protein": "protein"}  # khóa posterior_predictive_sample → hậu tố get_reconstruction_error


def heldout(model, adata, n_samples: int, seed: int, chunk: int = 500) -> list[dict]:
    """NLL/tế bào (scvi `get_reconstruction_error`, càng thấp càng tốt), ELBO (`get_elbo`, càng cao càng tốt),
    MAE giữa quan sát và trung bình dự đoán hậu nghiệm, calibration error = (1 − tỷ lệ giá trị quan sát nằm trong khoảng
    [min, max] của các mẫu dự đoán)² (Gayoso et al. 2021, Methods, công thức 31). Tách gene/protein."""
    import scvi

    scvi.settings.seed = seed
    nll = {k: float(v) for k, v in model.get_reconstruction_error(adata).items()}
    elbo = float(model.get_elbo(adata))
    obs = {"rna": adata.X, "protein": adata.obsm[PROTEIN_KEY].to_numpy()}
    mae, cover = {m: 0.0 for m in MODS}, {m: 0.0 for m in MODS}
    for i in range(0, adata.n_obs, chunk):  # chia khối: n_samples mẫu × mọi đặc trưng không vừa RAM một lần
        idx = np.arange(i, min(i + chunk, adata.n_obs))
        s = model.posterior_predictive_sample(adata, indices=idx, n_samples=n_samples)
        for m in MODS:
            o = obs[m][idx]
            o = o.toarray() if hasattr(o, "toarray") else o
            mae[m] += mean_absolute_error(o, s[m].mean(-1)) * len(idx)
            cover[m] += ((s[m].min(-1) <= o) & (o <= s[m].max(-1))).mean() * len(idx)
    return [{"modality": m, "nll": nll[f"reconst_loss_{suf}"], "mae": mae[m] / adata.n_obs,
             "calibration_error": (1 - cover[m] / adata.n_obs) ** 2, "elbo": elbo} for m, suf in MODS.items()]


def scib(z: dict[str, np.ndarray], obs: pd.DataFrame, pre: str) -> pd.DataFrame:
    """scib-metrics Benchmarker, bộ metric mặc định trừ PCR comparison; batch = DonorID, nhãn = cell_type; không min–max.

    PCR comparison đo độ giảm phương sai theo batch so với embedding "chưa hiệu chỉnh"; ở đây không embedding nào được hiệu
    chỉnh batch và mốc sẵn có là chính PCA (luôn = 0), nên tắt. `pre` chỉ để Benchmarker không tự chạy PCA trên X.
    """
    import anndata as ad
    from scib_metrics.benchmark import BatchCorrection, Benchmarker

    a = ad.AnnData(np.zeros((len(obs), 1), np.float32), obs=obs, obsm=z)
    bm = Benchmarker(a, batch_key="DonorID", label_key="cell_type", embedding_obsm_keys=list(z),
                     pre_integrated_embedding_obsm_key=pre, progress_bar=False,
                     batch_correction_metrics=BatchCorrection(pcr_comparison=False))
    bm.benchmark()
    return bm.get_results(min_max_scale=False)


class TotalVIEvalStep(EDAStep):
    name = "totalvi_eval"
    title = "totalVI: đánh giá embedding bằng metric chuẩn (tái tạo validation, scIB)"
    default_params = {**CFG["totalvi_eval"], "n_latent": CFG["totalvi"]["n_latent"], "seed": CFG["train"]["seed"],
                      "batch_key": CFG["train"]["batch_key"]}
    depends = [ASSIGNMENTS, CONFIG, ROOT / "results" / "reduction" / "pca" / "embeddings" / "pca.npz",
               ROOT / "src" / "totalvi" / "train.py", ROOT / "src" / "totalvi" / "encoder.py", ROOT / "src" / "reduction" / "pca.py",
               *[f for d in CFG["totalvi"]["n_latent"] for f in (model_dir(d) / "model.pt", emb_path(d))]]

    def run(self, ctx: EDAContext) -> EDAResult:
        res, p = EDAResult(), self.params
        prep, _, _, rows = fitted(ctx)
        a_va = to_anndata(ctx, rows["val"], prep.hvg, p["batch_key"])
        names = ctx.adata.obs_names.astype(str)
        pca = dict(np.load(ctx.out_dir / "pca" / "embeddings" / "pca.npz"))
        tr = names.get_indexer(pca["cell_id_train"])
        a_tr = to_anndata(ctx, np.sort(np.random.default_rng(p["seed"]).choice(tr, a_va.n_obs, replace=False)), prep.hvg, p["batch_key"])
        lab = {k: ctx.obs[k].astype(str).to_numpy()[tr] for k in LABELS}

        rec, stats_, assoc, z = [], [], [], {}
        for d in p["n_latent"]:
            model, emb = load_model(d, a_va), load_embedding(d)
            self._export(res, model, d, a_va, ctx.out_dir / self.name / "encoder_params" / f"d{d}.pkl")
            res.add_check(f"d={d}: embedding đã lưu khớp encoder và cùng tế bào với PCA",
                          np.allclose(emb["z_val"], encode(model, a_va), atol=1e-5)
                          and np.array_equal(emb["cell_id_train"], pca["cell_id_train"])
                          and np.array_equal(emb["cell_id_val"], pca["cell_id_val"]), f"train {emb['z_train'].shape}, val {emb['z_val'].shape}")
            for split, a in (("val", a_va), ("train", a_tr)):
                rec += [r | {"n_latent": d, "split": split} for r in heldout(model, a, p["n_ppc_samples"], p["seed"])]
            stats_.append(pd.concat([score_stats(emb["z_train"], "train"), score_stats(emb["z_val"], "val")]).assign(n_latent=d))
            assoc.append(association(emb["z_train"], lab, p["seed"]).assign(n_latent=d))
            z[f"totalVI_d{d}"], z[f"PCA_d{d}"] = emb["z_train"], pca["z_train"][:, :d]
        rec = pd.DataFrame(rec)
        res.add_table("reconstruction", rec)
        res.add_table("latent_stats", pd.concat(stats_))
        res.add_table("association_latent_labels", pd.concat(assoc))
        sb = scib(z, ctx.obs.iloc[tr][["cell_type", "DonorID"]].astype(str).astype("category"), f"PCA_d{max(p['n_latent'])}")
        res.add_table("scib", sb.reset_index(names="embedding"))
        res.add_check("Mọi metric scIB hữu hạn", bool(np.isfinite(sb.drop("Metric Type").astype(float).to_numpy()).all()),
                      f"{sb.shape[1]} metric × {len(z)} embedding")
        self._fig_rec(res, rec, a_va.n_obs)
        self._fig_scib(res, sb, len(tr))
        self._interpret(res, rec, sb)
        return res

    def _export(self, res, model, d, a_va, f):
        """Tham số encoder (state_dict, numpy) + danh sách gene/protein đầu vào → encoder_params/d<n>.pkl."""
        import scvi

        params = {"n_latent": d, "genes": a_va.var_names.tolist(), "proteins": a_va.obsm[PROTEIN_KEY].columns.tolist(),
                  "scvi_tools": scvi.__version__, "init_params": model.init_params_,
                  "encoder": {k: v.cpu().numpy() for k, v in model.module.encoder.state_dict().items()}}
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(pickle.dumps(params))
        back = pickle.loads(f.read_bytes())["encoder"]
        res.add_check(f"d={d}: encoder_params/d{d}.pkl đọc lại đúng tham số", all(np.array_equal(back[k], v) for k, v in params["encoder"].items()),
                      f"{len(back)} tensor, {sum(v.size for v in back.values()):,} tham số")

    def _interpret(self, res, rec, sb):
        v = rec.pivot_table(index=["n_latent", "modality"], columns="split", values=["nll", "mae", "calibration_error"])
        for (d, m), r in v.iterrows():
            gap = r[("nll", "val")] / r[("nll", "train")] - 1
            res.add_finding(f"d={d} {m}: NLL/tế bào validation {r[('nll', 'val')]:.1f} (train {r[('nll', 'train')]:.1f}, {gap:+.1%}); "
                            f"MAE {r[('mae', 'val')]:.3f}; calibration error {r[('calibration_error', 'val')]:.4f}.")
        val = rec[rec.split == "val"].pivot(index="n_latent", columns="modality", values="nll")
        spread = (val.max() - val.min()) / val.min()
        res.add_interpretation(f"NLL validation gần như không đổi theo d (chênh giữa các d: gene {spread['rna']:.1%}, protein {spread['protein']:.1%}): "
                               "tăng số chiều latent không cải thiện tái tạo; d nhỏ đủ giữ thông tin.")
        gap = (v[("nll", "val")] / v[("nll", "train")] - 1).groupby(level="modality").mean()
        mae = (v[("mae", "val")] / v[("mae", "train")]).groupby(level="modality").mean()
        res.add_interpretation(f"Donor validation khó tái tạo hơn train: NLL cao hơn {gap['rna']:.0%} (gene), {gap['protein']:.0%} (protein); MAE protein "
                               f"gấp {mae['protein']:.1f} lần. Protein lệch mạnh hơn RNA, khớp với dịch chuyển ADT ở bước tiền xử lý.")
        cal = rec[(rec.split == "val") & (rec.modality == "rna")].calibration_error.max()
        if cal < 1e-3:
            res.add_interpretation("Calibration error RNA ≈ 0 ở mọi d: khoảng [min, max] của các mẫu dự đoán phủ gần hết giá trị RNA thưa, "
                                   "nên metric này không phân biệt cấu hình với RNA; dựa vào NLL và MAE.")
        s = sb.drop("Metric Type").astype(float)
        for d in sorted({int(k.split("_d")[1]) for k in s.index}):
            t, q = s.loc[f"totalVI_d{d}"], s.loc[f"PCA_d{d}"]
            res.add_interpretation(f"d={d}: scIB bảo tồn sinh học totalVI {t['Bio conservation']:.3f} vs PCA {q['Bio conservation']:.3f}; "
                                   f"loại batch (DonorID) {t['Batch correction']:.3f} vs {q['Batch correction']:.3f}; tổng {t['Total']:.3f} vs {q['Total']:.3f}.")
        tv, pc = s[s.index.str.startswith("totalVI")], s[s.index.str.startswith("PCA")]
        bio = (tv["Bio conservation"].to_numpy() - pc["Bio conservation"].to_numpy())
        res.add_interpretation(f"Bảo tồn sinh học của totalVI và PCA tương đương (chênh {bio.min():+.3f} đến {bio.max():+.3f}): totalVI không giữ cấu trúc "
                               "loại tế bào tốt hơn PCA trên dữ liệu này.")
        res.add_interpretation(f"iLISI totalVI {tv.iLISI.mean():.3f} so với PCA {pc.iLISI.mean():.3f}, kBET {tv.KBET.mean():.3f} so với {pc.KBET.mean():.3f}: "
                               "láng giềng trong latent totalVI hầu như cùng donor, tức totalVI giữ hiệu ứng donor mạnh hơn PCA. Train không dùng "
                               "biến batch (`batch_key: null`) nên mô hình tự do mã hóa khác biệt donor; §5.1 cho phép dùng Site làm biến batch.")
        res.add_interpretation("Thước đo quyết định là Macro-F1 validation của Logistic Regression trên embedding, ở bước phân loại (§6).")

    def _fig_rec(self, res, rec, n):
        fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
        for ax, col, lab in zip(axes, ("nll", "mae", "calibration_error"), ("NLL / tế bào", "MAE", "Calibration error")):
            for m, c in (("rna", GEX_C), ("protein", ADT_C)):
                for split, ls in (("val", "-"), ("train", "--")):
                    t = rec[(rec.modality == m) & (rec.split == split)]
                    ax.plot(t.n_latent, t[col], ls, marker="o", color=c, label=f"{m} {split}")
            ax.set(xlabel="n_latent", ylabel=lab, xticks=sorted(rec.n_latent.unique()))
        axes[0].legend(fontsize=7)
        suptitle(fig, "Tái tạo: donor validation và train", n, "validation; train cùng số tế bào")
        res.add_figure("reconstruction", fig, f"NLL, MAE, calibration error theo n_latent, gene và protein, n = {n:,} mỗi tập.")

    def _fig_scib(self, res, sb, n):
        s = sb.drop("Metric Type").astype(float)
        fig, ax = plt.subplots(figsize=(1.0 * s.shape[1] + 2, 0.5 * len(s) + 1.5))
        im = ax.imshow(s.to_numpy(), cmap="Greens", vmin=0, vmax=1, aspect="auto")
        heatmap_text(ax, im, s.to_numpy(), fmt="{:.2f}", fontsize=7)
        ax.set(xticks=range(s.shape[1]), yticks=range(len(s)), yticklabels=s.index)
        ax.set_xticklabels(s.columns, rotation=45, ha="right", fontsize=8)
        suptitle(fig, "scIB: PCA và totalVI", n, "train donor split")
        res.add_figure("scib", fig, f"Metric scIB (0–1, cao hơn tốt hơn), batch = DonorID, nhãn = cell_type, n = {n:,}.")
