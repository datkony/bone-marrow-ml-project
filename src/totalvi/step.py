"""
Bước pipeline totalVI (giai đoạn `reduction`): train trên toàn bộ tế bào donor train, mã hóa train/validation bằng mô hình
cố định, chọn n_latent theo ELBO trên donor validation (selected.json), lưu mô hình + embedding cho bước phân loại.
Proposal_do_an_hoc_may_ban_cuoi_cung.md §5.1 "Nhánh totalVI", §5.2, §8.4 giai đoạn 1 (pilot). Cấu hình configs/totalvi.yaml;
lý thuyết docs/totalvi.md, docs/totalvi_pilot.md. Donor test không được dùng.
"""

from __future__ import annotations

import hashlib
import json
import os

import joblib

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

from src.eda.base import ROOT, TRAIN_DONORS, VAL_DONOR, EDAContext, EDAResult, EDAStep
from src.eda.plots import GEX_C, LINE_C, suptitle
from src.preprocessing import pipeline
from src.preprocessing.pipeline import ASSIGNMENTS, fitted
from src.system import peak_rss_gb
from src.totalvi.encoder import SELECTED, emb_path, encode, load_model, model_dir
from src.totalvi.train import LAYER, PROTEIN_KEY, to_anndata, train

CONFIG = ROOT / "configs" / "totalvi.yaml"
CFG = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
VAL_TOL = 0.01  # validation loss cuối ≤ (1 + VAL_TOL) × min: không tăng lại (lựa chọn của nhóm)


def _fit(a_tr, a_va, d: int, kw: dict, ckpt, mdir, epath, n_jobs: int) -> dict:
    """Một cấu hình n_latent (chạy trong tiến trình con khi song song): train, lưu mô hình + embedding, trả lịch sử loss."""
    import torch

    torch.set_num_threads(max(1, (os.cpu_count() or 1) // n_jobs))  # chia nhân CPU, tránh các tiến trình tranh nhau
    model, info = train(a_tr, d, checkpoint_dir=ckpt, **kw, **({"enable_progress_bar": False} if n_jobs > 1 else {}))
    done, new = info["resumed_from_epoch"], info["epochs"] - info["resumed_from_epoch"]
    model.save(str(mdir), overwrite=True)
    epath.parent.mkdir(parents=True, exist_ok=True)
    np.savez(epath, z_train=encode(model, a_tr), z_val=encode(model, a_va),
             cell_id_train=a_tr.obs_names.to_numpy(str), cell_id_val=a_va.obs_names.to_numpy(str))
    h = pd.concat([model.history["elbo_train"], model.history["elbo_validation"]], axis=1).astype(float)
    if len(h) < done + new:  # checkpoint giữa chừng không lưu lịch sử: đánh số tiếp từ epoch đã có
        h.index = h.index + done
    return {"n_latent": d, "history": h, "epochs": info["epochs"], "resumed_from_epoch": done, "early_stopped": info["early_stopped"],
            "seconds": info["seconds"], "s_per_epoch": round(info["seconds"] / max(info["epochs"], 1), 2), "peak_rss_gb": peak_rss_gb()}


def _state_hash(model) -> str:
    """sha256 của toàn bộ state_dict (kiểm tra suy luận không cập nhật tham số, §5.1)."""
    h = hashlib.sha256()
    for k, v in model.module.state_dict().items():
        h.update(k.encode() + v.detach().cpu().numpy().tobytes())
    return h.hexdigest()


class TotalVIStep(EDAStep):
    name = "totalvi"
    title = "totalVI: train trên donor train, chọn n_latent theo ELBO donor validation"
    default_params = {**CFG["totalvi"], "train": CFG["train"]}
    depends = [ASSIGNMENTS, pipeline.CONFIG, ROOT / "src" / "preprocessing" / "pipeline.py",
               ROOT / "src" / "totalvi" / "train.py", ROOT / "src" / "totalvi" / "encoder.py"]

    def run(self, ctx: EDAContext) -> EDAResult:
        res, p, t = EDAResult(), self.params, self.params["train"]
        prep, _, _, rows = fitted(ctx)
        tr, va = rows["train"], rows["val"]
        if p["train_fraction"]:
            tr = np.sort(np.random.default_rng(t["seed"]).choice(tr, round(p["train_fraction"] * len(tr)), replace=False))
        a_tr, a_va = (to_anndata(ctx, r, prep.hvg, t["batch_key"]) for r in (tr, va))
        self._check_input(res, ctx, a_tr, tr, va)

        kw = {k: v for k, v in t.items() if k != "checkpoint_dir"}
        n_jobs = min(p["n_jobs"], len(p["n_latent"]))
        fits = joblib.Parallel(n_jobs=n_jobs)(  # mỗi n_latent một tiến trình (loky; chạy được cả Windows)
            joblib.delayed(_fit)(a_tr, a_va, d, kw, self.ckpt_dir(d, tr, a_tr.var_names), model_dir(d, self.name),
                                 emb_path(d, self.name), n_jobs)
            for d in p["n_latent"])
        runs, hist, val = [], {}, []
        for f in fits:
            d, h = f["n_latent"], f.pop("history")
            emb = np.load(emb_path(d, self.name))
            hist[d] = h
            runs.append({"n_latent": d, "n_train_cells": len(tr), "n_val_cells": len(va), **f, "max_epochs": t["max_epochs"],
                         "best_epoch": int(h.elbo_validation.idxmin()), "device": t["accelerator"], "n_jobs": n_jobs,
                         "elbo_train_last": h.elbo_train.iloc[-1], "elbo_validation_last": h.elbo_validation.iloc[-1],
                         "elbo_validation_min": h.elbo_validation.min()})
            val.append(self._check_run(res, d, h, load_model(d, a_va, self.name), a_va, emb["z_val"], emb["z_train"], len(tr), len(va)))
        runs, val = pd.DataFrame(runs), pd.DataFrame(val)
        self._select(res, ctx.out_dir / self.name / SELECTED.name, val, t["seed"])
        res.add_table("training", runs)
        res.add_table("validation_elbo", val)
        res.add_table("loss_history", pd.concat({d: h for d, h in hist.items()}, names=["n_latent", "epoch"]).reset_index())
        self._fig_loss(res, hist, len(tr))
        self._interpret(res, runs, val)
        return res

    def ckpt_dir(self, d: int, tr: np.ndarray, genes):
        """Thư mục checkpoint riêng cho (bước, d, mọi tham số train, danh sách HVG, tập tế bào train): không nạp/train tiếp
        nhầm mô hình của cấu hình khác (vd HVG cũ)."""
        t = {k: v for k, v in self.params["train"].items() if k not in ("checkpoint_dir", "accelerator")}
        key = hashlib.sha256(json.dumps([self.name, d, t, list(genes), tr.tolist()], sort_keys=True).encode()).hexdigest()[:10]
        return ROOT / self.params["train"]["checkpoint_dir"] / f"{self.name}_d{d}_{key}"

    def _select(self, res, f, val, seed):
        """§5.1: n_latent có ELBO donor validation (trung bình/tế bào) cao nhất. Chưa có lặp để đo dao động nên không
        tuyên bố tương đương; báo cáo mọi giá trị."""
        import scvi

        best = val.loc[val.elbo_val.idxmax()]
        sel = {"n_latent": int(best.n_latent), "criterion": "max ELBO donor validation (get_elbo, trung bình/tế bào)",
               "elbo_val": dict(zip(val.n_latent.astype(int).astype(str), val.elbo_val)), "n_val_cells": int(best.n_val_cells),
               "seed": seed, "scvi_tools": scvi.__version__}
        f.write_text(json.dumps(sel, indent=1), encoding="utf-8")
        val["selected"] = val.n_latent == sel["n_latent"]
        res.add_finding(f"ELBO donor validation (cao hơn tốt hơn): " + "; ".join(f"d={int(r.n_latent)}: {r.elbo_val:.2f}" for r in val.itertuples())
                        + f". Chọn n_latent = {sel['n_latent']} (selected.json).")

    def _check_input(self, res, ctx, a_tr, tr, va):
        x, prot = a_tr.layers[LAYER], a_tr.obsm[PROTEIN_KEY].to_numpy()
        res.add_check("Đầu vào là counts nguyên ≥ 0, chưa log/CLR/z-score (§5.1)",
                      bool((x.data % 1 == 0).all() and x.data.min() >= 0 and (prot % 1 == 0).all() and prot.min() >= 0),
                      f"RNA {x.shape[1]} HVG, ADT {prot.shape[1]} protein")
        res.add_check("Đúng 2.000 HVG chọn trên train + 134 ADT (§5.1)", a_tr.n_vars == 2000 and prot.shape[1] == 134,
                      f"{a_tr.n_vars} + {prot.shape[1]}")
        don_tr, don_va = set(ctx.donor.iloc[tr]), set(ctx.donor.iloc[va])
        res.add_check("Train chỉ gồm donor train, validation chỉ donor validation; không có donor test (§6)",
                      don_tr <= set(TRAIN_DONORS) and don_va == {VAL_DONOR}, f"train {sorted(don_tr)}; val {sorted(don_va)}")
        res.add_check("Không đưa cell_type vào totalVI (§5.1)", "cell_type" not in a_tr.obs, f"obs: {list(a_tr.obs.columns)}")

    def _check_run(self, res, d, h, model, a_va, zva, ztr, n_tr, n_va) -> dict:
        """Kiểm chứng một cấu hình; trả ELBO/NLL tái tạo trên donor validation (suy luận bằng mô hình cố định, §5.1)."""
        import scvi

        v = h.elbo_validation
        res.add_check(f"d={d}: loss hữu hạn", bool(np.isfinite(h.to_numpy()).all()), f"{len(h)} epoch")
        res.add_check(f"d={d}: history elbo_validation giảm khi train (đúng early_stopping_mode=min, §5.1)",
                      v.min() < v.iloc[0], f"epoch đầu {v.iloc[0]:.1f} → min {v.min():.1f}")
        h0 = _state_hash(model)
        scvi.settings.seed = self.params["train"]["seed"]
        elbo = float(model.get_elbo(a_va))  # scvi 1.3.3: = −(NLL tái tạo + KL), tức ELBO (không phải ELBO âm), cao hơn tốt hơn
        rec = {k: float(x) for k, x in model.get_reconstruction_error(a_va).items()}
        zre = encode(model, a_va)
        res.add_check(f"d={d}: tham số mô hình không đổi sau suy luận validation (hash state_dict, §5.1)", h0 == _state_hash(model), h0[:12])
        res.add_check(f"d={d}: get_elbo() hữu hạn, ≤ −(NLL gene + NLL protein) vì KL ≥ 0: đúng là ELBO, cao hơn tốt hơn",
                      bool(np.isfinite(elbo)) and elbo <= -sum(rec.values()), f"get_elbo = {elbo:.1f}; NLL = {sum(rec.values()):.1f}")
        res.add_check(f"d={d}: validation loss không tăng lại (cuối ≤ {1 + VAL_TOL:.2f} × min)",
                      v.iloc[-1] <= (1 + VAL_TOL) * v.min(), f"cuối {v.iloc[-1]:.1f}, min {v.min():.1f} (epoch {v.idxmin()})")
        res.add_check(f"d={d}: encoder cố định (mã hóa lại validation cho cùng z)", np.array_equal(zva, zre), "give_mean=True")
        res.add_check(f"d={d}: embedding hữu hạn, đúng kích thước",
                      bool(np.isfinite(ztr).all() and np.isfinite(zva).all()) and ztr.shape == (n_tr, d) and zva.shape == (n_va, d),
                      f"train {ztr.shape}, val {zva.shape}")
        return {"n_latent": d, "n_val_cells": n_va, "elbo_val": elbo, **rec}

    def _interpret(self, res, runs, val):
        for r in runs.itertuples():
            stop = ("dừng sớm theo early stopping" if r.early_stopped else f"chạy hết {r.max_epochs} epoch") \
                + f", dùng trọng số epoch tốt nhất {r.best_epoch}" + (f", train tiếp từ epoch {r.resumed_from_epoch}" if r.resumed_from_epoch else "")
            gap = (r.elbo_validation_last - r.elbo_train_last) / r.elbo_train_last
            ok = r.elbo_validation_last <= (1 + VAL_TOL) * r.elbo_validation_min
            res.add_finding(f"d={r.n_latent}: {r.epochs} epoch ({stop}), {r.seconds / 60:.1f} phút ({r.s_per_epoch} s/epoch); "
                            f"ELBO âm (loss, history) train {r.elbo_train_last:.1f}, validation nội bộ {r.elbo_validation_last:.1f}.")
            if not ok:
                verdict = "validation loss tăng lại sau điểm thấp nhất: dấu hiệu quá khớp, xem đường loss trước khi dùng."
            elif r.early_stopped:
                verdict = "early stopping dừng sớm vì validation loss hết cải thiện và không tăng lại: đã hội tụ, chưa thấy quá khớp."
            else:
                verdict = "chạy hết max_epochs, early stopping chưa kích hoạt: validation loss có thể còn giảm, chưa xác nhận hội tụ."
            res.add_interpretation(f"d={r.n_latent}: validation nội bộ lệch train {gap:+.1%}; {verdict}")
        wall = runs.seconds.max() if runs.n_jobs.iloc[0] > 1 else runs.seconds.sum()  # song song: thời gian thực = cấu hình lâu nhất
        res.add_interpretation(f"Thời gian train {wall / 3600:.2f} giờ cho {len(runs)} cấu hình trên {runs.n_train_cells.iloc[0]:,} tế bào "
                               f"({runs.n_jobs.iloc[0]} tiến trình song song; tính cả lần train trước khi train tiếp): "
                               "dùng để ước lượng chi phí train lại trong từng fold/split (§6, §8.2).")
        rank_e = val.sort_values("elbo_val", ascending=False).n_latent.tolist()
        rank_r = val.assign(r=val.filter(like="reconst_loss").sum(axis=1)).sort_values("r").n_latent.tolist()
        res.add_interpretation(f"Xếp hạng theo ELBO validation: {rank_e}; theo NLL tái tạo (gene + protein, thấp hơn tốt hơn): {rank_r}. "
                               + ("Hai tiêu chí cùng thứ hạng." if rank_e == rank_r else
                                  "Hai tiêu chí xếp hạng khác nhau; vẫn chọn theo ELBO như quy tắc đã đăng ký (§5.1).")
                               + " Chưa có lần lặp để đo dao động nên không tuyên bố các cấu hình tương đương.")

    def _fig_loss(self, res, hist, n):
        fig, axes = plt.subplots(1, len(hist), figsize=(max(5.5, 4.2 * len(hist)), 4.2), squeeze=False)
        for ax, (d, h) in zip(axes[0], hist.items()):
            ax.plot(h.index, h.elbo_train, color=GEX_C, label="train")
            ax.plot(h.index, h.elbo_validation, color=LINE_C, label="validation nội bộ")
            ax.set(title=f"n_latent = {d}", xlabel="Epoch", yscale="log")
        axes[0, 0].set(ylabel="ELBO âm / tế bào")
        axes[0, 0].legend(fontsize=8)
        suptitle(fig, "Đường loss totalVI", n, "train donor split")
        res.add_figure("loss_curves", fig, f"ELBO âm theo epoch, train và 10% validation nội bộ, n = {n:,}.")


class TotalVIPilotStep(TotalVIStep):
    name = "totalvi_pilot"
    title = "totalVI pilot: subset 10% donor train"
    default_params = {**CFG["totalvi_pilot"], "train": CFG["train"]}
