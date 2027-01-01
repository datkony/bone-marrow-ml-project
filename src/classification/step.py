"""
Bước phân loại theo Proposal_do_an_hoc_may_ban_cuoi_cung.md §5.3, §6 (dòng 186, 190, 219, 223), Bảng 3 TN6.

- Mô hình: DummyClassifier(most_frequent) baseline + 4 classifier chính: Decision Tree, Gaussian NB,
  Softmax–Logistic (multinomial L2), Linear SVM (sklearn.svm.LinearSVC). MLP/K-NN/SVM-RBF/K-Means không dùng.
- Biểu diễn: raw P = 2.134 (A), PCA-90 (trọng số khối B, fit trên split-train), totalVI latent (`selected_n_latent`)
  — **chỉ** nhánh donor-held-out (`representations_by_protocol`; encoder totalVI train trên cả 7 donor train nên đã thấy
  tế bào random validation, §5.1).
- **KHÔNG cross-validation cho bất kỳ classifier** (§4/§5.3/§6): lưới siêu tham số chấm trực tiếp trên validation của
  nhánh tương ứng (donor `13272`; random của từng tỷ lệ × seed trên toàn bộ 9 donor). Nhánh random dùng thêm SD
  Macro-F1 qua đúng 3 seed 30, 42, 52 khi xét hòa tiêu chí; nghiệm ở biên lưới mở rộng một lần (§5.3).
  Kết quả mỗi seed lưu ngay vào `seeds/<split_name>/` (metric, dự đoán, artefact, log) trước khi sang seed kế tiếp.
- Metric: Macro-F1 trên C_train (labels=C_train, zero_division=0), Macro-F1_observed, coverage, Accuracy,
  Weighted-F1, precision/recall từng lớp, confusion matrix chuẩn hóa theo nhãn thật, G_F1,obs, cờ overfitting
  (gap ≥ 0,05 ở ≥ 2/3 seed random), calibration Softmax (Brier, log-loss, reliability 10 bin), thời gian, RAM.
"""

from __future__ import annotations

import gc
import hashlib
import json
import math
import time

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

from src.classification.data import RATIO_ORDER, SEED_ORDER, SplitSpec, build_splits, load_assignments
from src.classification.models import (MODEL_NAMES, at_edge, calibration, expansion_validation, fit_model, grid,
                                       minority_classes, param_text, per_class, reliability, scores,
                                       select_validation, select_validation_seeds)
from src.classification.representations import RepresentationBuilder
from src.eda.base import ROOT, TEST_DONOR, EDAContext, EDAResult, EDAStep
from src.eda.plots import GREY, OKABE, suptitle
from src.preprocessing.pipeline import ASSIGNMENTS
from src.totalvi.encoder import emb_path

CONFIG = ROOT / "configs" / "classification.yaml"
PREP_CONFIG = ROOT / "configs" / "preprocessing.yaml"
PCA_CONFIG = ROOT / "configs" / "pca.yaml"
SELECTED = ROOT / "results" / "reduction" / "totalvi" / "selected.json"
SRC = ROOT / "src" / "classification"


def selected_latent() -> tuple[int | None, str]:
    """n_latent đã khóa bởi totalVI (Task totalVI); (None, lý do) nếu chưa có selected.json hoặc embedding."""
    try:
        from src.totalvi.encoder import selected_n_latent

        d = int(selected_n_latent())
    except (ImportError, OSError, KeyError, ValueError) as e:
        return None, f"chưa có n_latent đã chọn ({type(e).__name__}: {e})"
    return (d, "") if emb_path(d).exists() else (None, f"thiếu {emb_path(d).relative_to(ROOT).as_posix()}")


def _eval_score(model, params, cfg, seed, x_fit, y_fit, x_val, y_val, labels, minority, calibrate, rep=None):
    """Một ô lưới trên training/validation của một split (chạy song song bằng joblib): metric val, metric train +
    G_F1,obs trên C_obs^val (§6), Brier/log-loss khi `calibrate`. Trả (dòng kết quả, xác suất val, dự đoán val)."""
    est, info = fit_model(model, params, cfg, seed, x_fit, y_fit, rep)
    t0 = time.perf_counter()
    pv = est.predict(x_val)
    predict_s = time.perf_counter() - t0
    row = {"model": model, "params": param_text(params), **scores(y_val, pv, labels, minority),
           "predict_seconds": predict_s, **info}
    pt = est.predict(x_fit)
    obs = np.intersect1d(labels, y_val)
    row |= {"train_macro_f1": scores(y_fit, pt, labels)["macro_f1"],
            "train_macro_f1_observed": scores(y_fit, pt, obs)["macro_f1"]}
    row["gap_f1_obs"] = row["train_macro_f1_observed"] - row["macro_f1_observed"]
    proba = None
    if calibrate:
        proba = est.predict_proba(x_val).astype(np.float32)
        row |= calibration(y_val, proba, est.classes_)
    return row, proba, pv


class ClassificationStep(EDAStep):
    name = "classification"
    title = "Phân loại (4 classifier + Dummy; raw / PCA-90 / totalVI; không CV, 3 seed random)"
    default_params = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))["classification"]
    depends = [ASSIGNMENTS, CONFIG, PREP_CONFIG, PCA_CONFIG, SELECTED, *SRC.glob("*.py"),
               ROOT / "src" / "preprocessing" / "pipeline.py", ROOT / "src" / "reduction" / "pca.py",
               ROOT / "src" / "totalvi" / "encoder.py", *[emb_path(d) for d in (16, 32, 64)]]

    def run(self, ctx: EDAContext) -> EDAResult:
        res, p = EDAResult(), self.params
        y = ctx.obs["cell_type"].astype(str).to_numpy()
        assignments = load_assignments(ctx)
        splits = build_splits(ctx, assignments, p)
        n_latent, why = selected_latent()
        if not n_latent:
            res.add_finding(f"BỎ QUA totalVI: {why}.")
        builder = RepresentationBuilder(ctx, yaml.safe_load(PREP_CONFIG.read_text(encoding="utf-8"))["preprocessing"],
                                        yaml.safe_load(PCA_CONFIG.read_text(encoding="utf-8"))["pca"],
                                        n_latent, p["standardize_latent"])
        models = {m: c for m, c in p["models"].items() if c.get("enabled", True)}
        self._check_splits(res, ctx, splits, assignments)
        out = {k: [] for k in ("summary", "per_class", "confusion", "grid_results", "predictions_val",
                               "grid_expansion", "reliability", "random_seed_results")}
        for protocol, excl in ((pr, set(p["representations"]) - set(self._reps(pr))) for pr in p["protocols"]):
            if excl:
                res.add_finding(f"{protocol}: không chạy {', '.join(sorted(excl))} (`representations_by_protocol`; B1: encoder "
                                "totalVI train trên cả 7 donor train nên đã thấy tế bào random validation, §5.1).")

        # Nhóm theo giao thức/tỷ lệ: 3 seed của cùng tỷ lệ được xử lý tuần tự; mỗi seed lưu ngay, sau đó chọn
        # cấu hình chung cho cả nhóm theo SD Macro-F1 qua 3 seed (§5.3) rồi ghi kết quả chọn lấy từng seed.
        groups = [(splits[0].name, [splits[0]])] if splits and splits[0].protocol == "donor" else []
        random_splits = [s for s in splits if s.protocol == "random"]
        for ratio in RATIO_ORDER:
            g = [s for s in random_splits if s.ratio == ratio]
            if g:
                groups.append((ratio, g))
        for s in random_splits:
            if s.ratio not in RATIO_ORDER and not any(s in g for _, g in groups):
                groups.append((s.ratio, [s]))

        for group_name, group in groups:
            t_group = time.perf_counter()
            cache, grids = {}, []
            for split in group:  # tuần tự theo seed 30 → 42 → 52
                for rep in [r for r in self._reps(split.protocol) if r != "totalvi" or n_latent]:
                    active = self._active_models(models, split, rep)
                    if not active:
                        continue
                    key = (split.name, rep)
                    if key not in cache:
                        if not builder.covers(rep, np.concatenate([split.fit, split.val])):
                            res.add_finding(f"{split.name}: BỎ QUA {rep} vì embedding chưa phủ đủ tế bào của split.")
                            continue
                        cache[key] = builder.build(rep, split.fit, split.val)
                    t0 = time.perf_counter()
                    x_fit, x_val, meta = cache[key]
                    gdf = self._grid_pass(ctx, builder, split, rep, x_fit, x_val, meta, y, active, out, grid)
                    grids.append(gdf)
                    res.add_finding(f"{split.name} / {rep} ({time.perf_counter() - t0:.0f}s, {len(gdf)} ô lưới, "
                                    "không CV): " + "; ".join(f"{MODEL_NAMES[m]} {param_text(best)}" +
                                    "".join(f" (biên lưới {k} = {v:g}: giới hạn tìm kiếm, §5.3)"
                                            for k, v in at_edge(gdf[gdf.model == m], best).items())
                                    for m, best in select_validation(gdf, p["selection"]["tolerance"]).items()) + ".")
                    gc.collect()
            if not grids:
                continue
            all_grid = pd.concat(grids, ignore_index=True)
            chosen = {}
            for rep in pd.unique(all_grid.representation):
                rep_models = sorted(set(all_grid.model))
                for m in rep_models:
                    chosen[(rep, m)] = select_validation_seeds(
                        all_grid[(all_grid.representation == rep) & (all_grid.model == m)],
                        p["selection"]["tolerance"])[m]
            # Giai phong ma tran grid truoc khi fit final de tranh giu dong thoi nhieu (split,rep) lon tren RAM Kaggle.
            built = set(cache)
            del cache
            gc.collect()
            for split in group:
                for rep in [r for r in self._reps(split.protocol) if (split.name, r) in built]:
                    active = self._active_models(models, split, rep)
                    if not active:
                        continue
                    x_fit, x_val, meta = builder.build(rep, split.fit, split.val)
                    self._final(ctx, split, rep, x_fit, x_val, meta, y, active,
                                {m: chosen[(rep, m)] for m in active if (rep, m) in chosen}, out)
                    del x_fit, x_val
                    gc.collect()
            gc.collect()
            print(f"[classification] nhóm {group_name}: {len(group)} seed, {time.perf_counter() - t_group:.0f}s", flush=True)
        for k, v in out.items():
            res.add_table(k, pd.DataFrame(v) if k in ("summary", "grid_expansion", "random_seed_results")
                          else pd.concat(v, ignore_index=True) if v else pd.DataFrame())
        self._overfitting(res)
        self._checks(res)
        self._figures(res)
        self._interpret(res)
        return res

    def _reps(self, protocol) -> list[str]:
        return (self.params.get("representations_by_protocol") or {}).get(protocol, self.params["representations"])

    def _model_protocols(self, model_cfg) -> list[str]:
        return model_cfg.get("protocols", self.params["protocols"])

    def _model_reps(self, model_cfg, protocol) -> list[str]:
        by_proto = model_cfg.get("representations_by_protocol") or self.params.get("representations_by_protocol") or {}
        return by_proto.get(protocol, model_cfg.get("representations", self.params["representations"]))

    def _active_models(self, models: dict, split: SplitSpec, rep: str) -> dict:
        return {m: c for m, c in models.items()
                if split.protocol in self._model_protocols(c) and rep in self._model_reps(c, split.protocol)}

    def _check_splits(self, res, ctx, splits, a):
        donor_rows = np.concatenate([r for s in splits if s.protocol == "donor" for r in (s.fit, s.val)]) if any(
            s.protocol == "donor" for s in splits) else np.array([], dtype=int)
        used = set(ctx.donor.iloc[donor_rows])
        res.add_check("Nhánh donor-held-out không dùng tế bào donor test 28045 (§6; nhánh random dùng cả 9 donor)",
                      TEST_DONOR not in used, f"donor dùng ở nhánh donor: {sorted(used) or '(không chạy nhánh donor)'}")
        ok = all(not np.intersect1d(s.fit, s.val).size for s in splits)
        res.add_check("Train/validation không giao nhau; không fold CV cho classifier (§6 dòng 186/190/223)", ok,
                      f"{len(splits)} split; không có fold")
        rnd = [s for s in splits if s.protocol == "random"]
        seeds = sorted({s.seed for s in rnd})
        ratios = sorted({s.ratio for s in rnd})
        donors = set(ctx.donor.iloc[np.concatenate([s.fit for s in rnd] + [s.val for s in rnd])]) if rnd else set()
        want_ratios = sorted(set(self.params.get("random_ratios") or RATIO_ORDER))
        want_seeds = sorted({int(s) for s in (self.params.get("random_seeds") or SEED_ORDER)})
        want = {(r, s) for r in want_ratios for s in want_seeds} if "random" in self.params["protocols"] else set()
        got = {(s.ratio, s.seed) for s in rnd}
        res.add_check("Random: đúng tỷ lệ × seed đã cấu hình trên toàn bộ 9 donor (§6 dòng 190)",
                      got == want and len(rnd) == len(want) and (not rnd or len(donors) == 9),
                      f"tỷ lệ {ratios}; seed {seeds}; {len(donors)} donor; {len(rnd)} split")

    def _grid_pass(self, ctx, builder, split: SplitSpec, rep, x_fit, x_val, meta, y, models, out, grid):
        """Toàn bộ lưới chấm trên validation của split (không CV); mở rộng biên đúng một lần; lưu ngay artefact seed."""
        tag = {"protocol": split.protocol, "split_name": split.name, "representation": rep,
               "ratio": split.ratio, "seed": split.seed if split.protocol == "random" else self.params["seed"],
               "n_features": meta["n_features"], "n_train": len(split.fit), "n_val": len(split.val),
               **({k: meta[k] for k in ("evr_cumulative", "modality_weighting") if k in meta})}
        yf, yv, labels = y[split.fit], y[split.val], split.labels
        minority = minority_classes(yf, labels)
        seed = split.seed if split.protocol == "random" else self.params["seed"]
        jobs = [(m, prm) for m, c in models.items() for prm in grid(c)]
        gdf, proba, pred = self._grid(x_fit, yf, x_val, yv, labels, minority, jobs, models, tag, seed)
        before = select_validation(gdf, self.params["selection"]["tolerance"])
        extra = expansion_validation(gdf, models, self.params["selection"]["tolerance"])
        if extra:
            print(f"[classification] {split.name} / {rep}: mở rộng lưới {[param_text(e[1]) for e in extra]}", flush=True)
            gdf2, proba2, pred2 = self._grid(x_fit, yf, x_val, yv, labels, minority, extra, models, tag, seed)
            gdf, proba, pred = pd.concat([gdf, gdf2], ignore_index=True), proba | proba2, pred | pred2
        after = select_validation(gdf, self.params["selection"]["tolerance"])
        for m, k, added in {(m, k, prm[k]) for m, prm in extra for k in models[m]["expand_at_edge"] if prm[k] not in models[m]["grid"][k]}:
            out["grid_expansion"].append(tag | {"model": m, "param": k, "grid": models[m]["grid"][k], "edge": before[m][k],
                                                "added": added, "best_before": param_text(before[m]),
                                                "best_after": param_text(after[m]),
                                                "still_at_edge": k in at_edge(gdf[gdf.model == m], after[m])})
        out["grid_results"].append(gdf)
        # Lưu ngay kết quả của seed này (metric lưới, dự đoán sơ bộ theo cấu hình tốt nhất từng mô hình, log)
        d = ctx.out_dir / self.name / "seeds" / split.name
        (d / "tables").mkdir(parents=True, exist_ok=True)
        gdf.to_csv(d / "tables" / f"grid_results_{rep}.csv", index=False, encoding="utf-8-sig")
        prelim = pd.concat([pd.DataFrame({"cell_id": ctx.adata.obs_names[split.val].astype(str),
                                          "true_cell_type": yv, "pred_cell_type": pred[(m, param_text(best))],
                                          "model": m, **{k: tag[k] for k in ("protocol", "split_name", "representation", "ratio", "seed")}})
                            for m, best in after.items()], ignore_index=True)
        prelim.to_csv(d / "tables" / f"predictions_val_{rep}_preliminary.csv", index=False, encoding="utf-8-sig")
        with (d / "log.txt").open("a", encoding="utf-8") as f:
            f.write(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {split.name} / {rep}: {len(gdf)} ô lưới, không CV; "
                    f"chọn sơ bộ " + "; ".join(f"{m}={param_text(best)}" for m, best in after.items()) + "\n")
        if split.protocol == "donor":
            nb = self.params["calibration_bins"]
            for m in self.params["calibration_models"]:
                if m in models:
                    key = (m, param_text(after[m]))
                    if key in proba:
                        out["reliability"].append(reliability([(yv, proba[key], np.unique(yf))], nb)
                                                  .assign(**{k: tag[k] for k in ("protocol", "split_name", "representation", "ratio", "seed")},
                                                          model=m, source="donor validation"))
        return gdf

    def _grid(self, x_fit, yf, x_val, yv, labels, minority, jobs, models, tag, seed):
        """Mọi ô lưới trên cùng một split chạy song song; trả (bảng kết quả, {(m,p): xác suất}, {(m,p): dự đoán})."""
        cal = set(self.params["calibration_models"])
        tasks = [(m, prm) for m, prm in jobs]
        r = joblib.Parallel(n_jobs=self.params["n_jobs"])(
            joblib.delayed(_eval_score)(m, prm, models[m], seed, x_fit, yf, x_val, yv, labels, minority, m in cal, tag["representation"])
            for m, prm in tasks)
        rows = [tag | row for (_, _), (row, _, _) in zip(tasks, r)]
        return (pd.DataFrame(rows),
                {(m, param_text(prm)): pr for (m, prm), (_, pr, _) in zip(tasks, r) if pr is not None},
                {(m, param_text(prm)): pv for (m, prm), (_, _, pv) in zip(tasks, r)})

    def _final(self, ctx, split: SplitSpec, rep, x_fit, x_val, meta, y, models, chosen, out):
        """Fit cấu hình đã chọn trên split-train; đánh giá validation; lưu artefact từng seed ngay khi xong nhóm."""
        xf, xv = x_fit, x_val
        yf, yv, labels = y[split.fit], y[split.val], split.labels
        minority = minority_classes(yf, labels)
        obs = np.intersect1d(labels, yv)
        tag = {"protocol": split.protocol, "split_name": split.name, "representation": rep,
               "ratio": split.ratio, "seed": split.seed if split.protocol == "random" else self.params["seed"],
               "n_features": meta["n_features"], "n_train": len(yf),
               **({k: meta[k] for k in ("evr_cumulative", "modality_weighting") if k in meta})}
        seed = split.seed if split.protocol == "random" else self.params["seed"]
        d_seed = ctx.out_dir / self.name / "seeds" / split.name
        (d_seed / "tables").mkdir(parents=True, exist_ok=True)
        (d_seed / "models").mkdir(parents=True, exist_ok=True)
        seed_summary, seed_pred = [], []
        for m in models:
            est, info = fit_model(m, chosen[m], models[m], seed, xf, yf, rep)
            t0 = time.perf_counter()
            pv = est.predict(xv)
            pred_s = time.perf_counter() - t0
            pt = est.predict(xf)
            sv, st = scores(yv, pv, labels, minority), scores(yf, pt, labels, minority)
            gap = scores(yf, pt, obs)["macro_f1"] - scores(yv, pv, obs)["macro_f1"]
            row = tag | {"model": m, "params": param_text(chosen[m]),
                         **{f"val_{k}": v for k, v in sv.items()}, **{f"train_{k}": v for k, v in st.items()},
                         "gap_f1_obs": gap, "predict_seconds": pred_s, **info}
            if hasattr(est, "predict_proba"):
                row["proba_sums_to_1"] = bool(np.allclose(est.predict_proba(xv[:1000]).sum(1), 1, atol=1e-5))
            if m in self.params["calibration_models"] and hasattr(est, "predict_proba"):
                pv_proba = est.predict_proba(xv)
                row |= {f"val_{k}": v for k, v in calibration(yv, pv_proba, est.classes_).items()}
            out["summary"].append(row)
            seed_summary.append(row)
            pc, cm = per_class(yv, pv, labels)
            out["per_class"].append(pc.assign(**{k: tag[k] for k in ("protocol", "split_name", "representation", "ratio", "seed")}, model=m))
            out["confusion"].append(cm.assign(**{k: tag[k] for k in ("protocol", "split_name", "representation", "ratio", "seed")}, model=m))
            pr = pd.DataFrame({"cell_id": ctx.adata.obs_names[split.val].astype(str),
                               "true_cell_type": yv, "pred_cell_type": pv, "model": m,
                               **{k: tag[k] for k in ("protocol", "split_name", "representation", "ratio", "seed")}})
            out["predictions_val"].append(pr)
            seed_pred.append(pr)
            h = hashlib.sha256(param_text(chosen[m]).encode()).hexdigest()[:8]
            joblib.dump(est, d_seed / "models" / f"{rep}__{m}__{h}.joblib")
        pd.DataFrame(seed_summary).to_csv(d_seed / "tables" / f"summary_{rep}.csv", index=False, encoding="utf-8-sig")
        pd.concat(seed_pred, ignore_index=True).to_csv(d_seed / "tables" / f"predictions_val_{rep}_selected.csv",
                                                       index=False, encoding="utf-8-sig")
        with (d_seed / "log.txt").open("a", encoding="utf-8") as f:
            f.write(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {split.name} / {rep}: cấu hình chọn "
                    + "; ".join(f"{m}={param_text(chosen[m])}" for m in models) + "\n")

    def _overfitting(self, res):
        """§6: random gắn cờ khi G_F1,obs ≥ 0,05 (val thấp hơn train) ở ≥ 2/3 seed; donor chỉ báo cáo gap đơn lẻ."""
        s = res.tables["summary"]
        if s.empty:
            return
        th = self.params["overfitting"]
        need = math.ceil(th["seed_fraction"] * 3)
        stat_cols = ["n_seeds", "seed_sd_val_macro_f1", "seed_sd_gap_f1_obs",
                     "n_seeds_val_lower", "n_seeds_gap_ge_threshold", "overfit_flag"]
        stats = pd.DataFrame(index=s.index, columns=stat_cols)
        # Nhóm theo (protocol, ratio, representation, model): với random các seed khác nhau có split_name
        # khác nhau (RATIO_x_y_s30/s42/s52) nhưng chung ratio nên mới tính được mean/SD/cờ qua 3 seed.
        for _, t in s.groupby(["protocol", "ratio", "representation", "model"], sort=False, dropna=False):
            n = len(t)
            lower = int((t.gap_f1_obs > 0).sum())
            big = int((t.gap_f1_obs >= th["gap"]).sum())
            flag = bool((t.protocol == "random").all() and n == 3 and big >= need)
            stats.loc[t.index] = [
                n,
                float(t.val_macro_f1.std()) if n > 1 else 0.0,
                float(t.gap_f1_obs.std()) if n > 1 else 0.0,
                lower,
                big,
                flag,
            ]
        for c in ("n_seeds", "n_seeds_val_lower", "n_seeds_gap_ge_threshold"):
            stats[c] = stats[c].astype(int)
        for c in ("seed_sd_val_macro_f1", "seed_sd_gap_f1_obs"):
            stats[c] = stats[c].astype(float)
        stats["overfit_flag"] = stats["overfit_flag"].astype(bool)
        res.tables["summary"] = pd.concat([s, stats], axis=1)
        g = res.tables["grid_results"]
        g = g[g.model != "dummy"]
        keys = ["protocol", "ratio", "representation", "model", "params"]
        agg = {"train_macro_f1": ("train_macro_f1", "mean"), "val_macro_f1": ("macro_f1", "mean"),
               "gap_f1_obs": ("gap_f1_obs", "mean"), "n_seeds": ("macro_f1", "size"),
               **({"val_brier": ("brier", "mean"), "val_log_loss": ("log_loss", "mean")} if "brier" in g else {})}
        res.add_table("regularization", g.groupby(keys, sort=False).agg(**agg).reset_index())
        rnd = res.tables["summary"][res.tables["summary"].protocol == "random"]
        cols = [c for c in ("ratio", "seed", "representation", "model", "params", "val_macro_f1",
                            "train_macro_f1", "gap_f1_obs", "val_coverage", "val_accuracy",
                            "val_brier", "val_log_loss", "overfit_flag") if c in rnd.columns]
        res.add_table("random_seed_results", rnd[cols].sort_values(
            ["ratio", "seed", "representation", "model"]))

    def _checks(self, res):
        s, g = res.tables["summary"], res.tables["grid_results"]
        if s.empty:
            return
        res.add_check("Metric hữu hạn, Macro-F1 ∈ [0, 1]", bool(s.val_macro_f1.between(0, 1).all()), f"{len(s)} cấu hình")
        if "proba_sums_to_1" in s:
            lr = s[s.model == "logistic_regression"]
            res.add_check("Softmax–Logistic: predict_proba mỗi mẫu tổng = 1 (§5.3)", bool(lr.proba_sums_to_1.all()),
                          f"{len(lr)} mô hình")
        nc = s[~s.converged.astype(bool)]
        res.add_check("Mô hình cuối hội tụ (sau tối đa 1 lần nhân đôi max_iter, §5.3)", nc.empty,
                      "; ".join(f"{r.split_name}/{r.representation}/{r.model}" for r in nc.itertuples()) or "tất cả hội tụ")
        cal = s[s.model.isin(self.params["calibration_models"])]
        if len(cal):
            res.add_check("Calibration Softmax: Brier/log-loss hữu hạn trên validation (§5.3, §6)",
                          bool(np.isfinite(cal[["val_brier", "val_log_loss"]].to_numpy()).all()),
                          f"{len(cal)} mô hình; Brier validation {cal.val_brier.min():.3f}–{cal.val_brier.max():.3f}")
        res.add_check("Không dùng cross-validation/fold cho classifier (§6 dòng 186/190/223)",
                      "fold" not in g.columns and len(s) == len(g.groupby(["split_name", "representation", "model"])),
                      f"{len(g)} ô lưới trên validation trực tiếp, 0 fold")
        fits = g.groupby(["split_name", "representation", "model"]).fit_seconds.median()
        ok = all(r.fit_seconds <= max(3 * fits.get((r.split_name, r.representation, r.model), np.inf), 30)
                 for r in s.itertuples())
        res.add_check("Thời gian fit cấu hình chọn không bất thường so với lưới cùng split (I4)", ok,
                      "mọi cấu hình chọn nằm trong phân phối thời gian ô lưới" if ok else "có cấu hình bất thường")
        dm = s[s.model == "dummy"].set_index(["split_name", "representation"]).val_macro_f1
        beat = s[s.model != "dummy"].apply(lambda r: r.val_macro_f1 > dm.get((r.split_name, r.representation), -1), axis=1)
        res.add_finding(f"{int(beat.sum())}/{len(beat)} cấu hình vượt baseline Dummy theo Macro-F1 validation (§5.3).")

    def _figures(self, res):
        s = res.tables["summary"]
        if s.empty:
            return
        col = {m: c for m, c in zip(MODEL_NAMES, [OKABE[i] for i in (7, 4, 2, 0, 5)])}
        d = s[s.protocol == "donor"]
        if not d.empty:
            labels = d.representation + " / " + d.model.map(MODEL_NAMES)
            fig, axes = plt.subplots(2, 1, figsize=(max(8, 0.5 * len(d)), 7), sharex=True)
            for ax, c, yl in zip(axes, ("val_macro_f1", "gap_f1_obs"), ("Macro-F1 validation (C_train)", "G_F1,obs = train − val")):
                ax.bar(np.arange(len(d)), d[c], color=d.model.map(col))
                ax.set(ylabel=yl)
                ax.axhline(0, color="0.5", lw=0.8)
            axes[1].axhline(self.params["overfitting"]["gap"], color=OKABE[5], ls="--", lw=0.8)
            axes[1].set_xticks(np.arange(len(d)), labels, rotation=70, ha="right", fontsize=7)
            suptitle(fig, "Donor-held-out: Macro-F1 validation 13272 và generalization gap", int(d.val_n_cells.iloc[0]),
                     "donor validation 13272")
            res.add_figure("macro_f1_gap_donor", fig, "Trên: Macro-F1 trên donor validation 13272 (đồng thời là tập chọn "
                                                        "siêu tham số, không CV). Dưới: G_F1,obs; đường đứt = ngưỡng 0,05 (§6).")
        r = s[s.protocol == "random"]
        if not r.empty:
            agg = r.groupby(["ratio", "representation", "model"]).agg(f1=("val_macro_f1", "mean"),
                                                                      sd=("val_macro_f1", "std"),
                                                                      gap=("gap_f1_obs", "mean"),
                                                                      gsd=("gap_f1_obs", "std")).reset_index()
            labels = agg.ratio.str.replace("RATIO_", "") + " / " + agg.representation + " / " + agg.model.map(MODEL_NAMES)
            fig, axes = plt.subplots(2, 1, figsize=(max(9, 0.42 * len(agg)), 7), sharex=True)
            axes[0].bar(np.arange(len(agg)), agg.f1, yerr=agg.sd.fillna(0), color=agg.model.map(col), capsize=2)
            axes[0].set(ylabel="Macro-F1 validation (mean ± SD, 3 seed)")
            axes[1].bar(np.arange(len(agg)), agg.gap, yerr=agg.gsd.fillna(0), color=agg.model.map(col), capsize=2)
            axes[1].set(ylabel="G_F1,obs (mean ± SD)")
            axes[1].axhline(self.params["overfitting"]["gap"], color=OKABE[5], ls="--", lw=0.8)
            axes[1].axhline(0, color="0.5", lw=0.8)
            axes[1].set_xticks(np.arange(len(agg)), labels, rotation=70, ha="right", fontsize=7)
            suptitle(fig, "Random split (toàn bộ 9 donor): Macro-F1 và gap qua 3 seed", int(r.val_n_cells.mean()),
                     "mean ± SD qua seed 30/42/52")
            res.add_figure("macro_f1_gap_random", fig, "Trung bình ± SD của Macro-F1 validation và G_F1,obs qua đúng 3 seed "
                                                        "30/42/52 cho mỗi tỷ lệ / biểu diễn / mô hình; từng seed trong "
                                                        "`tables/random_seed_results.csv` và `seeds/`.")
            fig, ax = plt.subplots(figsize=(10, 4))
            for (rep, m), t in r.groupby(["representation", "model"]):
                ax.plot(t.seed, t.val_macro_f1, "-o", color=col[m], ls="--" if rep == "pca" else "-",
                        label=f"{rep} / {MODEL_NAMES[m]}")
            ax.set(xlabel="Seed random", ylabel="Macro-F1 validation", xticks=[30, 42, 52])
            ax.legend(fontsize=7, ncol=2)
            suptitle(fig, "Random split: kết quả từng seed (30, 42, 52)", int(r.val_n_cells.mean()), "3 seed × 3 tỷ lệ")
            res.add_figure("random_seed_curves", fig, "Đường Macro-F1 từng seed cho thấy độ biến thiên theo seed; "
                                                       "không coi mean ± SD là kiểm định thống kê (§6).")
        if d.empty:
            return
        b = d[d.model != "dummy"].sort_values("val_macro_f1").iloc[-1]
        cm = res.tables["confusion"]
        z = cm[(cm.protocol == "donor") & (cm.representation == b.representation) & (cm.model == b.model)]
        cls = list(pd.unique(z.true_cell_type))
        mat = z.pivot(index="true_cell_type", columns="pred_cell_type", values="row_normalized").reindex(index=cls, columns=cls)
        fig, ax = plt.subplots(figsize=(10, 9))
        im = ax.imshow(mat.to_numpy(), cmap="Blues", vmin=0, vmax=1)
        ax.set(xlabel="Dự đoán", ylabel="Nhãn thật", xticks=range(len(cls)), yticks=range(len(cls)), xticklabels=cls, yticklabels=cls)
        ax.tick_params(axis="x", rotation=90, labelsize=6)
        ax.tick_params(axis="y", labelsize=6)
        fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02, label="Tỷ lệ theo hàng")
        suptitle(fig, f"Confusion matrix: {b.representation} / {MODEL_NAMES[b.model]}", int(b.val_n_cells), "donor validation 13272")
        res.add_figure("confusion_best_donor", fig, "Chuẩn hóa theo nhãn thật (đường chéo = recall); cấu hình có Macro-F1 "
                                                     "donor validation cao nhất; hàng rỗng = lớp vắng ở validation.")
        rel = res.tables["reliability"]
        if not rel.empty:
            self._fig_reliability(res, rel)

    def _fig_reliability(self, res, t):
        """§6: reliability one-vs-rest từng lớp (10 bin đều), một ô/lớp, một đường/biểu diễn; cỡ điểm ∝ log10 số mẫu/bin."""
        cls = sorted(t.cell_type.unique())
        reps = list(pd.unique(t.representation))
        nc = 6
        fig, axes = plt.subplots(math.ceil(len(cls) / nc), nc, figsize=(2.4 * nc, 2.3 * math.ceil(len(cls) / nc)),
                                 sharex=True, sharey=True)
        for ax, c in zip(axes.flat, cls):
            ax.plot([0, 1], [0, 1], color=GREY, lw=0.8, ls="--")
            for k, r in enumerate(reps):
                g = t[(t.cell_type == c) & (t.representation == r)]
                ax.plot(g.mean_predicted, g.fraction_positive, "-o", color=OKABE[k], lw=1, ms=0, label=r)
                ax.scatter(g.mean_predicted, g.fraction_positive, s=4 * np.log10(g.n + 1) ** 2, color=OKABE[k], zorder=3)
            n_pos = int(t[t.cell_type == c].n_positive.max())
            ax.set_title(f"{c} (n+={n_pos:,})", fontsize=6)
            ax.tick_params(labelsize=6)
        for ax in axes.flat[len(cls):]:
            ax.axis("off")
        axes.flat[0].legend(fontsize=6)
        n = int(t.groupby(["representation", "cell_type"]).n.sum().max())
        suptitle(fig, "Reliability Softmax–Logistic (one-vs-rest, 10 bin đều): donor validation 13272", n,
                 "donor protocol")
        fig.supxlabel("Xác suất dự đoán trung bình trong bin")
        fig.supylabel("Tỷ lệ thực tế thuộc lớp")
        fig.tight_layout()
        res.add_figure("reliability_donor_val", fig, "Reliability diagram từng lớp C_train, cấu hình Softmax–Logistic đã chọn "
                                                     "trên donor validation 13272; chỉ vẽ bin có mẫu, cỡ điểm ∝ log10(số mẫu/bin), "
                                                     "số mẫu/bin trong `tables/reliability.csv`; n+ = số tế bào thật thuộc lớp. "
                                                     "Đường chéo = calibration hoàn hảo; lớp vắng (n+ = 0) chỉ cho thấy xác suất "
                                                     "gán nhầm. Không CV → không có OOF train reliability.")

    def _interpret(self, res):
        s = res.tables["summary"]
        if s.empty:
            return
        for (protocol, rep), t in s.groupby(["protocol", "representation"]):
            q = t.groupby("model").val_macro_f1.mean().sort_values(ascending=False)
            res.add_finding(f"{protocol} / {rep}: Macro-F1 validation " + ", ".join(f"{MODEL_NAMES[m]} {v:.3f}" for m, v in q.items())
                            + f"; coverage {t.val_coverage.iloc[0]:.0%}.")
        r = s[s.protocol == "random"]
        if not r.empty:
            for (ratio, rep, m), t in r.groupby(["ratio", "representation", "model"]):
                sd = t.val_macro_f1.std() if len(t) > 1 else 0.0
                gap_sd = t.gap_f1_obs.std() if len(t) > 1 else 0.0
                res.add_finding(f"Random {ratio} / {rep} / {MODEL_NAMES[m]} {param_text(json.loads(t.params.iloc[0]))}: "
                                f"Macro-F1 validation {t.val_macro_f1.mean():.3f} ± {sd:.3f} "
                                f"qua {len(t)} seed ({', '.join(f'{int(x)}: {v:.3f}' for x, v in zip(t.seed, t.val_macro_f1))}); "
                                f"gap {t.gap_f1_obs.mean():.3f} ± {gap_sd:.3f}.")
        ge = res.tables["grid_expansion"]
        for row in ge.itertuples():
            res.add_finding(f"Mở rộng lưới (§5.3) {row.split_name}/{row.representation}/{MODEL_NAMES[row.model]}: "
                            f"{row.param} = {row.edge:g} ở biên {row.grid} → thêm {row.added:g}; chọn {row.best_after}"
                            + (" — vẫn ở biên: giới hạn tìm kiếm, không mở rộng tiếp." if row.still_at_edge else "."))
        th = self.params["overfitting"]
        hi = s[(s.model != "dummy") & (s.gap_f1_obs >= th["gap"])]
        fl = s[s.overfit_flag]
        res.add_interpretation(f"{len(hi)}/{int((s.model != 'dummy').sum())} cấu hình có G_F1,obs ≥ {th['gap']} (ngưỡng cảnh báo §6); "
                               f"{len(fl)} dòng thuộc tổ hợp random bị GẮN CỜ overfitting theo §6 (gap ≥ {th['gap']} ở ≥ 2/3 seed): "
                               + (", ".join(f"{r.ratio}/{r.representation}/{MODEL_NAMES[r.model]}" for r in fl.drop_duplicates(
                                   ["ratio", "representation", "model"]).itertuples()) or "không có")
                               + ". Mức 0,05 là ngưỡng vận hành, không phải kiểm định; random split còn chịu ảnh hưởng chung donor (§6).")
        reg = res.tables["regularization"]
        for row in fl[fl.model.isin([m for m, c in self.params["models"].items() if c.get("expand_at_edge")])].drop_duplicates(
                ["ratio", "representation", "model"]).itertuples():
            best = json.loads(row.params)
            t = reg[(reg.ratio == row.ratio) & (reg.representation == row.representation) & (reg.model == row.model)]
            ks = self.params["models"][row.model]["expand_at_edge"]
            t = t[[all(json.loads(q).get(k) == v for k, v in best.items() if k not in ks) for q in t.params]]
            t = t.iloc[np.argsort([json.loads(q)[next(iter(ks))] for q in t.params])]
            res.add_finding(f"Phản ứng regularization (§6, không CV) {row.ratio}/{row.representation}/{MODEL_NAMES[row.model]}: "
                            + "; ".join(f"{q} → train {x.train_macro_f1:.3f} / val {x.val_macro_f1:.3f}"
                                        for q, x in zip(t.params, t.itertuples())) + ".")
        if "totalvi" in set(s.representation):
            res.add_interpretation("totalVI chỉ chạy giao thức donor: encoder học (không nhãn) trên cả 7 donor train; outer donor "
                                   "validation 13272 không bị encoder thấy (frozen inference). Nhánh random không dùng totalVI.")
        res.add_interpretation("Chọn siêu tham số trực tiếp trên validation của từng nhánh (không CV theo §6) nên điểm validation "
                               "có thể lạc quan hơn so với quy trình có nested tuning; random split dùng lại donor cho train và "
                               "validation nên cũng lạc quan hơn donor-held-out. Hai nhánh báo cáo riêng, mean ± SD qua 3 seed "
                               "không coi là kiểm định thống kê (§6).")
