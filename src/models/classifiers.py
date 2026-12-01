"""
Module classifiers.py
Triển khai Decision Tree và Gaussian Naïve Bayes để phân loại cell type.

Tuân thủ nguyên tắc:
- Fit chỉ trên X_train / y_train.
- Báo cáo metric: Macro-F1, Accuracy, Weighted-F1, recall từng lớp.
- Báo cáo chi phí: thời gian fit, thời gian predict, peak RAM ước tính.
- Lưu confusion matrix, per-class report và bảng tổng hợp.
"""

import os
import time
import tracemalloc
import platform
import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix
)


# ---------------------------------------------------------------------------
# Hàm đánh giá tổng hợp
# ---------------------------------------------------------------------------

def evaluate_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    split_name: str = "val",
    zero_division: int = 0
) -> dict:
    """
    Tính Macro-F1, Accuracy, Weighted-F1 và per-class metrics.
    Trả về dict kết quả.
    """
    macro_f1    = f1_score(y_true, y_pred, average="macro",    zero_division=zero_division)
    weighted_f1 = f1_score(y_true, y_pred, average="weighted", zero_division=zero_division)
    acc         = accuracy_score(y_true, y_pred)

    report_dict = classification_report(
        y_true, y_pred,
        output_dict=True,
        zero_division=zero_division
    )
    # Chuyển per-class report thành DataFrame
    per_class_df = pd.DataFrame(report_dict).T.drop(
        ["accuracy", "macro avg", "weighted avg"], errors="ignore"
    )

    return {
        "split": split_name,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "accuracy": acc,
        "per_class_df": per_class_df,
        "report_dict": report_dict,
    }


# ---------------------------------------------------------------------------
# Lớp cơ sở ghi log chi phí
# ---------------------------------------------------------------------------

class CostTracker:
    """Context manager đo thời gian + peak RSS (approximate)."""

    def __init__(self):
        self.elapsed_sec = 0.0
        self.peak_ram_mb = 0.0

    def __enter__(self):
        self._t0 = time.time()
        tracemalloc.start()
        return self

    def __exit__(self, *args):
        self.elapsed_sec = time.time() - self._t0
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        self.peak_ram_mb = peak / 1024 / 1024


# ---------------------------------------------------------------------------
# Decision Tree Classifier
# ---------------------------------------------------------------------------

class DecisionTreeClassifierWrapper:
    """
    Bao bọc sklearn DecisionTreeClassifier với logging chi phí và metric.
    """

    def __init__(
        self,
        max_depth=None,
        min_samples_leaf: int = 1,
        class_weight: str = "balanced",
        random_state: int = 42,
    ):
        self.clf = DecisionTreeClassifier(
            max_depth=max_depth,
            min_samples_leaf=min_samples_leaf,
            class_weight=class_weight,
            random_state=random_state,
        )
        self.model_name   = "DecisionTree"
        self.fit_time_sec = None
        self.fit_ram_mb   = None
        self._is_fitted   = False

    def fit(self, X_train: np.ndarray, y_train: np.ndarray) -> "DecisionTreeClassifierWrapper":
        print(f"  [DecisionTree] Fit trên {X_train.shape[0]:,} train cells x {X_train.shape[1]:,} features...")
        with CostTracker() as ct:
            self.clf.fit(X_train, y_train)
        self.fit_time_sec = ct.elapsed_sec
        self.fit_ram_mb   = ct.peak_ram_mb
        self._is_fitted   = True
        print(f"  [DecisionTree] Fit xong trong {self.fit_time_sec:.2f}s | Peak RAM ~{self.fit_ram_mb:.1f} MB")
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        assert self._is_fitted
        return self.clf.predict(X)

    def evaluate_all_splits(
        self,
        X_train, y_train,
        X_val,   y_val,
        X_test=None, y_test=None,
    ) -> pd.DataFrame:
        """
        Đánh giá trên train, val (và tùy chọn test).
        Trả về DataFrame tổng hợp + dict per-split chi tiết.
        """
        assert self._is_fitted
        rows = []
        details = {}

        for split_name, X_sp, y_sp in [
            ("train", X_train, y_train),
            ("val",   X_val,   y_val),
        ] + ([("test", X_test, y_test)] if X_test is not None else []):
            with CostTracker() as ct:
                y_pred = self.predict(X_sp)
            pred_time = ct.elapsed_sec

            res = evaluate_predictions(y_sp, y_pred, split_name=split_name)
            details[split_name] = res
            rows.append({
                "model":          self.model_name,
                "representation": "raw",   # sẽ được override bởi caller
                "split":          split_name,
                "macro_f1":       round(res["macro_f1"],    4),
                "weighted_f1":    round(res["weighted_f1"], 4),
                "accuracy":       round(res["accuracy"],    4),
                "fit_time_sec":   round(self.fit_time_sec,  2),
                "fit_ram_mb":     round(self.fit_ram_mb,    2),
                "predict_time_sec": round(pred_time,        4),
            })

        summary_df = pd.DataFrame(rows)
        # Tính generalization gap (train_macro_f1 - val_macro_f1)
        train_f1 = summary_df.loc[summary_df["split"] == "train", "macro_f1"].values[0]
        val_f1   = summary_df.loc[summary_df["split"] == "val",   "macro_f1"].values[0]
        summary_df["gen_gap_macro_f1"] = train_f1 - summary_df["macro_f1"]

        return summary_df, details


# ---------------------------------------------------------------------------
# Gaussian Naïve Bayes Classifier
# ---------------------------------------------------------------------------

class GaussianNBClassifierWrapper:
    """
    Bao bọc sklearn GaussianNB với logging chi phí và metric.
    GaussianNB yêu cầu dense matrix; không dùng được với ma trận thưa.
    """

    def __init__(self, var_smoothing: float = 1e-9):
        self.clf = GaussianNB(var_smoothing=var_smoothing)
        self.model_name   = "GaussianNB"
        self.fit_time_sec = None
        self.fit_ram_mb   = None
        self._is_fitted   = False

    def fit(self, X_train: np.ndarray, y_train: np.ndarray) -> "GaussianNBClassifierWrapper":
        print(f"  [GaussianNB] Fit trên {X_train.shape[0]:,} train cells x {X_train.shape[1]:,} features...")
        with CostTracker() as ct:
            self.clf.fit(X_train, y_train)
        self.fit_time_sec = ct.elapsed_sec
        self.fit_ram_mb   = ct.peak_ram_mb
        self._is_fitted   = True
        print(f"  [GaussianNB] Fit xong trong {self.fit_time_sec:.2f}s | Peak RAM ~{self.fit_ram_mb:.1f} MB")
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        assert self._is_fitted
        return self.clf.predict(X)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        assert self._is_fitted
        return self.clf.predict_proba(X)

    def evaluate_all_splits(
        self,
        X_train, y_train,
        X_val,   y_val,
        X_test=None, y_test=None,
    ) -> tuple:
        assert self._is_fitted
        rows = []
        details = {}

        for split_name, X_sp, y_sp in [
            ("train", X_train, y_train),
            ("val",   X_val,   y_val),
        ] + ([("test", X_test, y_test)] if X_test is not None else []):
            with CostTracker() as ct:
                y_pred = self.predict(X_sp)
            pred_time = ct.elapsed_sec

            res = evaluate_predictions(y_sp, y_pred, split_name=split_name)
            details[split_name] = res
            rows.append({
                "model":          self.model_name,
                "representation": "raw",
                "split":          split_name,
                "macro_f1":       round(res["macro_f1"],    4),
                "weighted_f1":    round(res["weighted_f1"], 4),
                "accuracy":       round(res["accuracy"],    4),
                "fit_time_sec":   round(self.fit_time_sec,  2),
                "fit_ram_mb":     round(self.fit_ram_mb,    2),
                "predict_time_sec": round(pred_time,        4),
            })

        summary_df = pd.DataFrame(rows)
        train_f1 = summary_df.loc[summary_df["split"] == "train", "macro_f1"].values[0]
        summary_df["gen_gap_macro_f1"] = train_f1 - summary_df["macro_f1"]

        return summary_df, details


# ---------------------------------------------------------------------------
# Hàm chạy cả hai mô hình và tổng hợp kết quả
# ---------------------------------------------------------------------------

def run_dt_and_gnb(
    X_train, y_train,
    X_val,   y_val,
    X_test=None, y_test=None,
    representation: str = "raw",
    dt_kwargs: dict = None,
    gnb_kwargs: dict = None,
    tab_dir: str = "results/tables",
    fig_dir: str = "results/figures",
    save_per_class: bool = True,
) -> dict:
    """
    Fit + Evaluate Decision Tree và GaussianNB.
    Lưu:
        - tab22_dt_gnb_summary.csv           : Metric tổng hợp
        - tab23_dt_per_class_<split>.csv     : Per-class report DT
        - tab24_gnb_per_class_<split>.csv    : Per-class report GNB
        - tab25_dt_gnb_cost.csv              : Chi phí tính toán
    Trả về dict kết quả.
    """
    os.makedirs(tab_dir, exist_ok=True)

    dt_kwargs  = dt_kwargs  or {}
    gnb_kwargs = gnb_kwargs or {}

    system_info = {
        "OS":        platform.system() + " " + platform.release(),
        "Processor": platform.processor(),
        "Python":    platform.python_version(),
        "representation": representation,
        "X_train_shape": str(X_train.shape),
        "X_val_shape":   str(X_val.shape),
    }

    all_summary_rows = []
    all_details = {}

    # ---- Decision Tree ----
    print("\n" + "="*60)
    print(f" Decision Tree – {representation} representation")
    print("="*60)
    dt = DecisionTreeClassifierWrapper(**dt_kwargs)
    dt.fit(X_train, y_train)
    dt_summary, dt_details = dt.evaluate_all_splits(
        X_train, y_train, X_val, y_val, X_test, y_test
    )
    dt_summary["representation"] = representation
    all_summary_rows.append(dt_summary)
    all_details["DecisionTree"] = dt_details

    # ---- GaussianNB ----
    print("\n" + "="*60)
    print(f" GaussianNB – {representation} representation")
    print("="*60)
    gnb = GaussianNBClassifierWrapper(**gnb_kwargs)
    gnb.fit(X_train, y_train)
    gnb_summary, gnb_details = gnb.evaluate_all_splits(
        X_train, y_train, X_val, y_val, X_test, y_test
    )
    gnb_summary["representation"] = representation
    all_summary_rows.append(gnb_summary)
    all_details["GaussianNB"] = gnb_details

    # ---- Lưu bảng tổng hợp ----
    summary_df = pd.concat(all_summary_rows, ignore_index=True)
    summary_path = os.path.join(tab_dir, "tab22_dt_gnb_summary.csv")
    summary_df.to_csv(summary_path, index=False, encoding="utf-8-sig")
    print(f"\n -> Đã lưu: {summary_path}")

    # ---- In kết quả nhanh ----
    print("\n=== BẢNG TỔNG HỢP METRIC ===")
    print(summary_df[["model", "representation", "split", "macro_f1", "accuracy", "weighted_f1", "gen_gap_macro_f1"]].to_string(index=False))

    # ---- Lưu per-class reports ----
    if save_per_class:
        for model_name, details in all_details.items():
            prefix_map = {"DecisionTree": "tab23", "GaussianNB": "tab24"}
            prefix = prefix_map.get(model_name, "tabXX")
            for split_name, res in details.items():
                per_class_df = res["per_class_df"].copy()
                per_class_df.index.name = "cell_type"
                per_class_df = per_class_df.reset_index()
                path = os.path.join(tab_dir, f"{prefix}_{model_name.lower()}_per_class_{split_name}.csv")
                per_class_df.to_csv(path, index=False, encoding="utf-8-sig")
                print(f" -> Đã lưu: {path}")

    # ---- Lưu bảng chi phí tính toán ----
    cost_rows = []
    for model_name, wrapper in [("DecisionTree", dt), ("GaussianNB", gnb)]:
        cost_rows.append({
            "model":           model_name,
            "representation":  representation,
            "fit_time_sec":    round(wrapper.fit_time_sec, 4),
            "fit_ram_mb":      round(wrapper.fit_ram_mb, 2),
            "X_train_shape":   str(X_train.shape),
            "X_val_shape":     str(X_val.shape),
            "OS":              system_info["OS"],
            "Processor":       system_info["Processor"],
        })
    cost_df = pd.DataFrame(cost_rows)
    cost_path = os.path.join(tab_dir, "tab25_dt_gnb_cost.csv")
    cost_df.to_csv(cost_path, index=False, encoding="utf-8-sig")
    print(f" -> Đã lưu: {cost_path}")

    return {
        "summary_df":   summary_df,
        "dt":           dt,
        "gnb":          gnb,
        "details":      all_details,
        "cost_df":      cost_df,
        "system_info":  system_info,
    }
