"""Bộ ước lượng, lưới siêu tham số và metric cho Hồi quy Logistic / MLP.

Lưới nhỏ theo Proposal_hoan_thien_ke_hoach_va_phan_cong3.md §5.3; mọi fit chỉ nhận train/fold-train,
validation ngoài không được dùng để chọn siêu tham số hay early stopping (§6).
"""

from __future__ import annotations

import itertools
import json
import time
import tracemalloc

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support
from sklearn.neural_network import MLPClassifier

MODEL_NAMES = {"logistic_regression": "Logistic Regression", "mlp": "MLP"}


def _as_list(x):
    return x if isinstance(x, (list, tuple)) else [x]


def grid(model: str, cfg: dict) -> list[dict]:
    """Sinh lưới nhỏ; mỗi dict là một cấu hình đầy đủ để tái lập."""
    if model == "logistic_regression":
        keys = ("C", "class_weight")
        vals = [_as_list(cfg[k]) for k in keys]
        return [dict(zip(keys, v)) for v in itertools.product(*vals)]
    if model == "mlp":
        keys = ("hidden_layer_sizes", "alpha")
        vals = [_as_list(cfg[k]) for k in keys]
        return [dict(zip(keys, v)) for v in itertools.product(*vals)]
    raise ValueError(model)


def make_model(model: str, params: dict, seed: int, common: dict):
    """Tạo estimator sklearn từ một cấu hình lưới; nhãn luôn là số nguyên (tránh lỗi sklearn với nhãn chuỗi)."""
    if model == "logistic_regression":
        return LogisticRegression(
            C=float(params["C"]),
            class_weight=None if params["class_weight"] in (None, "none", "None") else str(params["class_weight"]),
            solver=str(common.get("solver", "lbfgs")),
            max_iter=int(common.get("max_iter", 300)),
            tol=float(common.get("tol", 1e-3)),
            random_state=seed,
        )
    if model == "mlp":
        hidden = params["hidden_layer_sizes"]
        hidden = tuple(hidden) if isinstance(hidden, (list, tuple)) else (int(hidden),)
        return MLPClassifier(
            hidden_layer_sizes=hidden,
            alpha=float(params["alpha"]),
            batch_size=int(common.get("batch_size", 512)),
            learning_rate_init=float(common.get("learning_rate_init", 1e-3)),
            max_iter=int(common.get("max_iter", 80)),
            early_stopping=bool(common.get("early_stopping", True)),
            n_iter_no_change=int(common.get("n_iter_no_change", 8)),
            validation_fraction=float(common.get("validation_fraction", 0.1)),
            shuffle=True,
            random_state=seed,
        )
    raise ValueError(model)


def param_text(params: dict) -> str:
    return json.dumps(params, ensure_ascii=False, sort_keys=True)


def fit_model(model: str, params: dict, common: dict, seed: int, x_fit, y_fit,
              x_val=None, y_val=None, x_train_eval=None, y_train_eval=None) -> tuple[object, dict]:
    """Fit một cấu hình, đo thời gian/RAM, trả (estimator, metrics)."""
    est = make_model(model, params, seed, common)
    tracemalloc.start()
    t0 = time.perf_counter()
    est.fit(x_fit, y_fit)
    fit_sec = time.perf_counter() - t0
    peak_mb = tracemalloc.get_traced_memory()[1] / 1024 / 1024
    tracemalloc.stop()

    out = {"fit_seconds": fit_sec, "peak_python_mb": peak_mb,
           "n_iter": int(np.asarray(getattr(est, "n_iter_", 0)).ravel().max() if np.size(getattr(est, "n_iter_", 0)) else 0)}
    if x_val is not None:
        t1 = time.perf_counter()
        pred = est.predict(x_val)
        out |= {"val_macro_f1": float(f1_score(y_val, pred, average="macro", zero_division=0)),
                "val_accuracy": float(accuracy_score(y_val, pred)),
                "predict_seconds": time.perf_counter() - t1}
        if hasattr(est, "predict_proba"):
            p = est.predict_proba(x_val)
            out["val_mean_top_prob"] = float(np.max(p, axis=1).mean())
    if x_train_eval is not None:
        t1 = time.perf_counter()
        pred = est.predict(x_train_eval)
        out |= {"train_macro_f1": float(f1_score(y_train_eval, pred, average="macro", zero_division=0)),
                "train_accuracy": float(accuracy_score(y_train_eval, pred)),
                "train_predict_seconds": time.perf_counter() - t1}
    return est, out


def metrics_detail(y_true: np.ndarray, y_pred: np.ndarray, labels: np.ndarray, class_names: np.ndarray,
                   split_name: str, n_features: int, selected_d: int | None) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    """Metric tổng hợp + per-class + confusion matrix dạng dài (đếm và chuẩn hóa theo nhãn thật)."""
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=labels, zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    row_sum = cm.sum(axis=1, keepdims=True)
    cm_norm = np.divide(cm, row_sum, out=np.zeros_like(cm, dtype=float), where=row_sum > 0)
    per_class = pd.DataFrame({
        "split": split_name, "cell_type": class_names, "precision": p, "recall": r, "f1_score": f,
        "support": s, "n_features": n_features, "selected_d": selected_d if selected_d is not None else "",
    })
    long = pd.DataFrame({
        "split": split_name,
        "true_cell_type": np.repeat(class_names, len(class_names)),
        "pred_cell_type": np.tile(class_names, len(class_names)),
        "count": cm.ravel(),
        "row_normalized": cm_norm.ravel(),
    })
    summary = {
        "split": split_name,
        "macro_f1": float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "n_cells": int(len(y_true)),
        "n_classes_true": int(len(np.unique(y_true))),
        "n_classes_pred": int(len(np.unique(y_pred))),
        "n_features": int(n_features),
        "selected_d": selected_d if selected_d is not None else "",
    }
    return summary, per_class, long
