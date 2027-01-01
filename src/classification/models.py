"""Bộ ước lượng, lưới siêu tham số và metric (Proposal_do_an_hoc_may_ban_cuoi_cung.md §5.3, §6).

Lưới và tham số cố định đọc từ configs/classification.yaml (`models.<tên>.grid`, `.fixed`, `.expand_at_edge`).
KHÔNG cross-validation cho classifier (§4/§5.3/§6): mọi ô lưới fit trên training partition của split, chấm trên
validation của chính nhánh đó (donor validation `13272` hoặc random validation của từng tỷ lệ × seed); với nhánh
random, SD Macro-F1 qua đúng 3 seed được dùng ở bước hòa tiêu chí.
ConvergenceWarning: tăng `max_iter` gấp đôi đúng một lần; vẫn không hội tụ thì đánh dấu (§5.3).
Nghiệm ở biên lưới: mở rộng đúng một lần theo hướng biên (§5.3). Calibration Softmax: Brier đa lớp, log-loss,
reliability one-vs-rest 10 bin (§5.3, §6).
"""

from __future__ import annotations

import itertools
import json
import time
import tracemalloc
import warnings

import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.dummy import DummyClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, brier_score_loss, confusion_matrix, f1_score, log_loss,
                             precision_recall_fscore_support, recall_score)
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier

ESTIMATORS = {"dummy": DummyClassifier, "decision_tree": DecisionTreeClassifier, "gaussian_nb": GaussianNB,
              "logistic_regression": LogisticRegression, "linear_svc": LinearSVC}
MODEL_NAMES = {"dummy": "Dummy (most_frequent)", "decision_tree": "Decision Tree", "gaussian_nb": "Gaussian NB",
               "logistic_regression": "Softmax–Logistic", "linear_svc": "Linear SVM"}


def grid(cfg: dict) -> list[dict]:
    """Tích Descartes của `cfg['grid']`; lưới rỗng (Dummy) = một cấu hình {}."""
    g = cfg.get("grid") or {}
    return [dict(zip(g, v)) for v in itertools.product(*g.values())]


def fixed_for(cfg: dict, rep: str | None = None) -> dict:
    """Tham số khóa của mô hình; `fixed_by_representation.<rep>` ghi đè cho một biểu diễn (vd raw tốn nhiều iter hơn)."""
    return {**(cfg.get("fixed") or {}), **((cfg.get("fixed_by_representation") or {}).get(rep) or {})}


def make_model(model: str, params: dict, cfg: dict, seed: int, rep: str | None = None):
    est = ESTIMATORS[model](**fixed_for(cfg, rep), **params)
    if "random_state" in est.get_params():
        est.set_params(random_state=seed)
    return est


def param_text(params: dict) -> str:
    return json.dumps(params, ensure_ascii=False, sort_keys=True)


def fit_model(model: str, params: dict, cfg: dict, seed: int, x, y, rep: str | None = None):
    """Fit một cấu hình; trả (estimator, {fit_seconds, peak_python_mb, converged, max_iter_used})."""
    est = make_model(model, params, cfg, seed, rep)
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


def _rank(g: pd.DataFrame, tolerance: float, score_col: str, minority_col: str, sd_col: str | None) -> pd.DataFrame:
    """§5.3 dòng 152: score cao nhất; chênh ≤ tolerance coi là hòa → recall nhóm lớp ít mẫu →
    (nếu có nhiều seed) SD Macro-F1 qua seed nhỏ nhất → thời gian predict → peak RAM."""
    tie = g[g[score_col] >= g[score_col].max() - tolerance].copy()
    # `agg` đặt tên cột thời gian/RAM là `predict`, `ram` (không phải tên gốc `predict_seconds`, `peak_python_mb`).
    fill = {c: 0 for c in (minority_col, sd_col, "predict", "ram") if c is not None and c in tie.columns}
    tie = tie.fillna(fill)
    keys = [minority_col] + ([sd_col] if sd_col else []) + ["predict", "ram"]
    asc = [False] + ([True] if sd_col else []) + [True, True]
    return tie.sort_values(keys, ascending=asc)


def select_validation(g: pd.DataFrame, tolerance: float = 0.01) -> dict[str, dict]:
    """Chọn cấu hình cho một split (không CV): chấm trực tiếp trên validation của nhánh đó (§5.3, §6)."""
    best = {}
    for m, t in g.groupby("model"):
        agg = t.groupby("params").agg(score=("macro_f1", "mean"), minority=("minority_recall", "mean"),
                                      predict=("predict_seconds", "mean"), ram=("peak_python_mb", "mean"),
                                      converged=("converged", "all")).reset_index()
        agg = agg[agg.converged] if agg.converged.any() else agg
        best[m] = json.loads(_rank(agg, tolerance, "score", "minority", None).iloc[0]["params"])
    return best


def select_validation_seeds(g: pd.DataFrame, tolerance: float = 0.01) -> dict[str, dict]:
    """Chọn cấu hình dùng chung cho cả 3 seed của một tỷ lệ random (không CV): mean Macro-F1 validation qua 3 seed;
    hòa ≤ 0,01 → mean recall nhóm lớp ít mẫu → SD Macro-F1 qua 3 seed → thời gian predict → peak RAM (§5.3)."""
    best = {}
    for m, t in g.groupby("model"):
        agg = t.groupby("params").agg(score=("macro_f1", "mean"), seed_sd=("macro_f1", "std"),
                                      minority=("minority_recall", "mean"), predict=("predict_seconds", "mean"),
                                      ram=("peak_python_mb", "mean"), converged=("converged", "all")).reset_index()
        agg = agg[agg.converged] if agg.converged.any() else agg
        best[m] = json.loads(_rank(agg.fillna({"seed_sd": 0}), tolerance, "score", "minority", "seed_sd").iloc[0]["params"])
    return best


def expansion_validation(g: pd.DataFrame, models: dict, tolerance: float = 0.01) -> list[tuple[str, dict]]:
    """§5.3: nghiệm tốt nhất trên validation ở biên lưới của tham số k trong `expand_at_edge` →
    thêm đúng một mức theo hướng biên (C: 0,1 → 0,01, 10 → 100), giữ nguyên các tham số còn lại. Gọi một lần."""
    best, extra = select_validation(g, tolerance), []
    for m, c in models.items():
        for k, _ in (c.get("expand_at_edge") or {}).items():
            gk, v = c["grid"][k], best[m][k]
            new = v / 10 if v == min(gk) else v * 10 if v == max(gk) else None
            if new is not None:
                extra += [(m, prm | {k: new}) for prm in grid(c) if prm[k] == v]
    return extra


def at_edge(g: pd.DataFrame, best: dict) -> dict:
    """{tham số số: giá trị} khi nghiệm chọn nằm ở biên các mức đã thử (≥ 2 mức) — "giới hạn tìm kiếm" (§5.3)."""
    tried = [json.loads(p) for p in g.params.unique()]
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
    parts = [(y, proba, classes)] (vd từng validation split); chỉ giữ bin có mẫu + số mẫu."""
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
