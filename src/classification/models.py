"""Bộ ước lượng, lưới siêu tham số và metric (Proposal_do_an_hoc_may_ban_cuoi_cung.md §5.3, §6).

Lưới và tham số cố định đọc từ configs/classification.yaml (`models.<tên>.grid`, `.fixed`, `.expand_at_edge`). Mọi fit
chỉ nhận train/fold-train. ConvergenceWarning: tăng `max_iter` gấp đôi đúng một lần; vẫn không hội tụ thì đánh dấu (§5.3).
Nghiệm ở biên lưới: mở rộng đúng một lần theo hướng biên (§5.3). Calibration Softmax: Brier đa lớp, log-loss, reliability
one-vs-rest 10 bin (§5.3, §6).
"""

from __future__ import annotations

import itertools
import json
import time
import tracemalloc
import warnings

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.calibration import calibration_curve
from sklearn.metrics import (accuracy_score, brier_score_loss, confusion_matrix, f1_score, log_loss,
                             precision_recall_fscore_support, recall_score)
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier
from sklearn.tree import DecisionTreeClassifier

ESTIMATORS = {"dummy": DummyClassifier, "decision_tree": DecisionTreeClassifier, "gaussian_nb": GaussianNB,
              "logistic_regression": LogisticRegression, "mlp": MLPClassifier}
MODEL_NAMES = {"dummy": "Dummy (most_frequent)", "decision_tree": "Decision Tree", "gaussian_nb": "Gaussian NB",
               "logistic_regression": "Softmax–Logistic", "mlp": "MLP"}


def grid(cfg: dict) -> list[dict]:
    """Tích Descartes của `cfg['grid']`; lưới rỗng (Dummy) = một cấu hình {}."""
    g = cfg.get("grid") or {}
    return [dict(zip(g, v)) for v in itertools.product(*g.values())]


def make_model(model: str, params: dict, cfg: dict, seed: int):
    est = ESTIMATORS[model](**(cfg.get("fixed") or {}), **params)
    if "random_state" in est.get_params():
        est.set_params(random_state=seed)
    return est


def param_text(params: dict) -> str:
    return json.dumps(params, ensure_ascii=False, sort_keys=True)


def fit_model(model: str, params: dict, cfg: dict, seed: int, x, y):
    """Fit một cấu hình; trả (estimator, {fit_seconds, peak_python_mb, converged, max_iter_used})."""
    est = make_model(model, params, cfg, seed)
    for attempt in range(2):
        tracemalloc.start()
        t0 = time.perf_counter()
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always", ConvergenceWarning)
            est.fit(x, y)
        info = {"fit_seconds": time.perf_counter() - t0, "peak_python_mb": tracemalloc.get_traced_memory()[1] / 2**20}
        tracemalloc.stop()
        converged = not any(issubclass(i.category, ConvergenceWarning) for i in w)
        if converged or attempt or "max_iter" not in est.get_params():
            break
        est.set_params(max_iter=2 * est.get_params()["max_iter"])  # §5.3: tăng gấp đôi đúng một lần
    return est, info | {"converged": converged, "max_iter_used": est.get_params().get("max_iter", "")}


def scores(y_true, y_pred, labels, minority=None) -> dict:
    """§6: Macro-F1 trên nhãn cố định (zero_division=0), Macro-F1_observed, coverage, Accuracy, Weighted-F1."""
    obs = np.intersect1d(labels, y_true)
    out = {"macro_f1": f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0),
           "macro_f1_observed": f1_score(y_true, y_pred, labels=obs, average="macro", zero_division=0),
           "coverage": len(obs) / len(labels), "accuracy": accuracy_score(y_true, y_pred),
           "weighted_f1": f1_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0),
           "n_cells": len(y_true), "n_classes_observed": len(obs)}
    if minority is not None:  # §5.3: recall trung bình nhóm lớp có số mẫu train < median (lớp có mặt)
        m = np.intersect1d(minority, y_true)
        out["minority_recall"] = recall_score(y_true, y_pred, labels=m, average="macro", zero_division=0) if len(m) else np.nan
    return out


def minority_classes(y_fit, labels) -> np.ndarray:
    n = pd.Series(y_fit).value_counts().reindex(labels, fill_value=0)
    return n.index[n < n.median()].to_numpy()


def per_class(y_true, y_pred, labels) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Precision/recall/F1/support từng lớp và confusion matrix dạng dài (đếm + chuẩn hóa theo nhãn thật)."""
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=labels, zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    rows = cm.sum(axis=1, keepdims=True)
    norm = np.divide(cm, rows, out=np.zeros_like(cm, dtype=float), where=rows > 0)
    pc = pd.DataFrame({"cell_type": labels, "precision": p, "recall": r, "f1_score": f, "support": s})
    long = pd.DataFrame({"true_cell_type": np.repeat(labels, len(labels)), "pred_cell_type": np.tile(labels, len(labels)),
                         "count": cm.ravel(), "row_normalized": norm.ravel()})
    return pc, long


def select(cv: pd.DataFrame) -> dict[str, dict]:
    """§5.3 quy tắc chọn: Macro-F1 CV trung bình cao nhất; chênh ≤ 0,01 coi là hòa → recall nhóm lớp ít mẫu cao hơn
    → SD qua fold nhỏ hơn → thời gian predict thấp hơn. Cấu hình không hội tụ bị loại nếu còn cấu hình khác."""
    best = {}
    for m, t in cv.groupby("model"):
        g = t.groupby("params").agg(mean=("macro_f1", "mean"), sd=("macro_f1", "std"), minority=("minority_recall", "mean"),
                                    predict=("predict_seconds", "mean"), converged=("converged", "all")).reset_index()
        g = g[g.converged] if g.converged.any() else g
        tie = g[g["mean"] >= g["mean"].max() - 0.01].fillna({"sd": 0, "minority": 0})
        best[m] = json.loads(tie.sort_values(["minority", "sd", "predict"], ascending=[False, True, True]).iloc[0]["params"])
    return best


def expansion(cv: pd.DataFrame, models: dict) -> list[tuple[str, dict]]:
    """§5.3: nghiệm tốt nhất ở biên lưới của tham số k trong `expand_at_edge: {k: hệ số}` → thêm đúng một mức theo hướng
    biên (min / hệ số hoặc max × hệ số; C: 0,1 → 0,01, 10 → 100), giữ nguyên các tham số còn lại của lưới. Gọi một lần."""
    best, extra = select(cv), []
    for m, c in models.items():
        for k, f in (c.get("expand_at_edge") or {}).items():
            g, v = c["grid"][k], best[m][k]
            new = v / f if v == min(g) else v * f if v == max(g) else None
            if new is not None:
                extra += [(m, prm | {k: new}) for prm in grid(c) if prm[k] == v]
    return extra


def at_edge(cv_model: pd.DataFrame, best: dict) -> dict:
    """{tham số số: giá trị} khi nghiệm chọn nằm ở biên các mức đã thử (≥ 2 mức) — "giới hạn tìm kiếm" (§5.3)."""
    tried = [json.loads(p) for p in cv_model.params.unique()]
    out = {}
    for k, v in best.items():
        vals = {q[k] for q in tried if isinstance(q.get(k), (int, float)) and not isinstance(q.get(k), bool)}
        if len(vals) > 1 and v in (min(vals), max(vals)):
            out[k] = v
    return out


def calibration(y, proba, classes) -> dict:
    """§6: Brier đa lớp = trung bình theo mẫu của tổng (p_ic − 1[y_i = c])² trên danh sách lớp cố định (sklearn ≥ 1.7,
    `labels`) và log-loss −mean ln p_{i,y_i} (epsilon của sklearn chỉ tránh log 0); không hiệu chỉnh xác suất."""
    return {"brier": brier_score_loss(y, proba, labels=classes), "log_loss": log_loss(y, proba, labels=classes)}


def reliability(parts, n_bins: int) -> pd.DataFrame:
    """§6: reliability one-vs-rest từng lớp, `n_bins` khoảng đều trên [0, 1] (`calibration_curve`, strategy uniform);
    parts = [(y, proba, classes)] (vd các fold CV, gộp theo lớp ở các phần mô hình có lớp đó). Chỉ giữ bin có mẫu + số mẫu."""
    by_class: dict = {}
    for y, p, classes in parts:
        for j, c in enumerate(classes):
            by_class.setdefault(c, []).append((y == c, p[:, j]))
    edges, rows = np.linspace(0, 1, n_bins + 1), []
    for c, v in by_class.items():
        pos, pr = np.concatenate([a for a, _ in v]), np.concatenate([b for _, b in v])
        frac, mean = calibration_curve(pos, pr, n_bins=n_bins)
        n = np.bincount(np.searchsorted(edges[1:-1], pr), minlength=n_bins)  # đúng quy tắc chia bin của calibration_curve
        rows.append(pd.DataFrame({"cell_type": c, "mean_predicted": mean, "fraction_positive": frac, "n": n[n > 0],
                                  "n_positive": int(pos.sum())}))
    return pd.concat(rows, ignore_index=True)
