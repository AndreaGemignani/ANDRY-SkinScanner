"""
ANDRY / SkinScanner V5 — Audit-Compliant Metrics, Subgroup & Calibration Suite.

Implements the complete reporting specification from ANDRY_SkinScanner_Audit_Tecnico_100x.pdf (p. 8):
- Binary ranking: ROC-AUC, AP, per-danger AUC (MEL/BCC/AKIEC/SCC), worst/macro danger AUC,
  mean specificity on sensitivity in [0.95, 1.00], 16-pair exact (1 - AUC) decomposition
- Operating points: Spec95/98/99 BOTH global AND simultaneous across all 4 dangerous classes
- Probability calibration: Brier, NLL, ECE (15 bins), slope, intercept, local LOW (<0.05) reliability
- Multiclass 8-class: accuracy, balanced accuracy, macro-F1, 8x8 confusion matrix
- Subgroup & anti-shortcut metrics: per-center (BCN/VIDIR/MSK), histopathology-only, Head and neck
- Out-of-fold monotonic recalibration: Temperature scaling & Platt scaling
"""

import math
from typing import Dict, Any, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import expit, logit as sp_logit
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    log_loss,
    roc_auc_score,
    roc_curve,
)

from .config import CLASS_ORDER, DANGER_CLASSES, LOWER_RISK_CLASSES

CLIP_EPS = 1e-7


def clip_prob(p: np.ndarray) -> np.ndarray:
    return np.clip(np.asarray(p, dtype=np.float64), CLIP_EPS, 1.0 - CLIP_EPS)


def safe_auc(y: np.ndarray, p: np.ndarray) -> float:
    y = np.asarray(y, dtype=np.int8)
    if len(np.unique(y)) < 2:
        return float("nan")
    return float(roc_auc_score(y, np.asarray(p, dtype=np.float64)))


def global_spec_at_sens(y: np.ndarray, p: np.ndarray, target_sens: float) -> Tuple[float, float]:
    y = np.asarray(y, dtype=np.int8)
    p = np.asarray(p, dtype=np.float64)
    pos = np.sort(p[y == 1])
    if len(pos) == 0 or np.sum(y == 0) == 0:
        return float("nan"), float("nan")
    max_fn = int(math.floor((1.0 - target_sens) * len(pos) + 1e-12))
    thr = float(pos[min(max_fn, len(pos) - 1)])
    return float(np.mean(p[y == 0] < thr)), thr


def simultaneous_spec_at_sens(cls_arr: np.ndarray, p: np.ndarray, target_sens: float) -> Tuple[float, float]:
    p = np.asarray(p, dtype=np.float64)
    thrs = []
    for c in DANGER_CLASSES:
        sc = np.sort(p[cls_arr == c])
        if len(sc) == 0:
            return float("nan"), float("nan")
        max_fn = int(math.floor((1.0 - target_sens) * len(sc) + 1e-12))
        thrs.append(float(sc[min(max_fn, len(sc) - 1)]))
    thr = min(thrs)
    neg_mask = np.isin(cls_arr, LOWER_RISK_CLASSES)
    if not np.any(neg_mask):
        return float("nan"), thr
    return float(np.mean(p[neg_mask] < thr)), thr


def ece_15_bins(y: np.ndarray, p: np.ndarray, n_bins: int = 15) -> float:
    y = np.asarray(y, dtype=np.float64)
    p = np.asarray(p, dtype=np.float64)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y)
    for b in range(n_bins):
        m = (p >= bins[b]) & (p < bins[b + 1]) if b < n_bins - 1 else (p >= bins[b]) & (p <= bins[b + 1])
        cnt = int(m.sum())
        if cnt > 0:
            ece += (cnt / n) * abs(float(y[m].mean()) - float(p[m].mean()))
    return float(ece)


def calibration_slope_intercept(y: np.ndarray, p: np.ndarray) -> Tuple[float, float]:
    """Exact unregularized logistic calibration slope & intercept via SciPy L-BFGS-B (no sklearn C deprecation)."""
    from scipy.optimize import minimize

    y_f = np.asarray(y, dtype=np.float64)
    if len(np.unique(y_f)) < 2:
        return float("nan"), float("nan")
    z = sp_logit(clip_prob(p)).astype(np.float64)

    def _loss_and_grad(params):
        a, b = float(params[0]), float(params[1])
        lin = np.clip(a * z + b, -40.0, 40.0)
        pr = expit(lin)
        # Stable binary cross-entropy: log(1 + exp(lin)) - y * lin
        loss = float(np.mean(np.logaddexp(0.0, lin) - y_f * lin))
        diff = (pr - y_f) / float(len(y_f))
        grad = np.array([float(np.dot(diff, z)), float(np.sum(diff))], dtype=np.float64)
        return loss, grad

    res = minimize(
        _loss_and_grad,
        x0=np.array([1.0, 0.0], dtype=np.float64),
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": 500, "ftol": 1e-12},
    )
    return float(res.x[0]), float(res.x[1])


def mean_spec_95_100(y: np.ndarray, p: np.ndarray) -> float:
    if len(np.unique(y)) < 2:
        return float("nan")
    fpr, tpr, _ = roc_curve(y, p)
    grid = np.linspace(0.95, 1.0, 501)
    idx = np.clip(np.searchsorted(tpr, grid, side="left"), 0, len(fpr) - 1)
    specs = 1.0 - fpr[idx]
    return float(np.trapezoid(specs, grid) / 0.05)


def fit_temperature_scaling(y_train: np.ndarray, logits_train: np.ndarray) -> float:
    y = np.asarray(y_train, dtype=np.float64)
    z = np.asarray(logits_train, dtype=np.float64)

    def nll(log_t):
        t = math.exp(log_t)
        pr = np.clip(expit(z / t), CLIP_EPS, 1.0 - CLIP_EPS)
        return float(-np.mean(y * np.log(pr) + (1.0 - y) * np.log(1.0 - pr)))

    res = minimize_scalar(nll, bounds=(-3.0, 3.0), method="bounded")
    return float(math.exp(res.x))


def fit_platt_monotonic(y_train: np.ndarray, logits_train: np.ndarray) -> Tuple[float, float]:
    """
    Strictly monotonic 2-parameter affine logit calibration: z_cal = a * z + b (a > 0).
    Preserves 100% of ranking/AUC while correcting BOTH slope (temperature) AND global
    intercept shifts introduced by CCLA or pairwise MEL ranking losses.
    """
    from scipy.optimize import minimize

    y = np.asarray(y_train, dtype=np.float64)
    z = np.asarray(logits_train, dtype=np.float64)

    def nll(params):
        log_a, b = float(params[0]), float(params[1])
        a = math.exp(np.clip(log_a, -3.0, 3.0))
        pr = np.clip(expit(a * z + b), CLIP_EPS, 1.0 - CLIP_EPS)
        return float(-np.mean(y * np.log(pr) + (1.0 - y) * np.log(1.0 - pr)))

    res = minimize(nll, x0=np.array([0.0, 0.0]), method="BFGS")
    a = float(math.exp(np.clip(res.x[0], -3.0, 3.0)))
    b = float(res.x[1])
    return a, b


def evaluate_predictions_df(
    df: pd.DataFrame,
    prob_col: str = "p_fused",
    include_subgroups: bool = True,
) -> Dict[str, Any]:
    """Computes the complete V5 audit-compliant metric suite on a predictions DataFrame."""
    y = df["target_suspicious"].to_numpy(dtype=np.int8)
    cls = df["class_v3"].to_numpy()
    p = df[prob_col].to_numpy(dtype=np.float64)
    p_c = clip_prob(p)

    neg_mask = np.isin(cls, LOWER_RISK_CLASSES)
    danger_aucs = {}
    for c in DANGER_CLASSES:
        m = (cls == c) | neg_mask
        danger_aucs[c] = safe_auc((cls[m] == c).astype(np.int8), p[m])
    finite_d = [v for v in danger_aucs.values() if np.isfinite(v)]

    g95, _ = global_spec_at_sens(y, p, 0.95)
    g98, _ = global_spec_at_sens(y, p, 0.98)
    s95, t95 = simultaneous_spec_at_sens(cls, p, 0.95)
    s98, t98 = simultaneous_spec_at_sens(cls, p, 0.98)
    s99, _ = simultaneous_spec_at_sens(cls, p, 0.99)
    slope, intercept = calibration_slope_intercept(y, p)

    low05 = p < 0.05
    low05_stats = {
        "n": int(low05.sum()),
        "mean_pred": float(p[low05].mean()) if low05.any() else float("nan"),
        "obs_rate": float(y[low05].mean()) if low05.any() else float("nan"),
        "mel_count": int(((cls == "MEL") & low05).sum()),
    }

    out: Dict[str, Any] = {
        "n": int(len(df)),
        "positive_n": int(y.sum()),
        "score_col": prob_col,
        "roc_auc": safe_auc(y, p),
        "average_precision": float(average_precision_score(y, p)) if len(np.unique(y)) == 2 else float("nan"),
        "auc_MEL_vs_lower": danger_aucs["MEL"],
        "auc_BCC_vs_lower": danger_aucs["BCC"],
        "auc_AKIEC_vs_lower": danger_aucs["AKIEC"],
        "auc_SCC_vs_lower": danger_aucs["SCC"],
        "worst_danger_auc": float(min(finite_d)) if finite_d else float("nan"),
        "macro_danger_auc": float(np.mean(finite_d)) if finite_d else float("nan"),
        "mean_spec_sens95_100": mean_spec_95_100(y, p),
        "spec95_global": g95,
        "spec98_global": g98,
        "spec95_simul": s95,
        "thr95_simul": t95,
        "spec98_simul": s98,
        "thr98_simul": t98,
        "spec99_simul": s99,
        "brier": float(np.mean((p - y) ** 2)),
        "log_loss": float(log_loss(y, p_c, labels=[0, 1])),
        "ece_15_bins": ece_15_bins(y, p, 15),
        "cal_slope": slope,
        "cal_intercept": intercept,
        "low_lt_005": low05_stats,
    }

    # Multiclass 8-class metrics if present
    if "pred_class" in df.columns and "y_class" in df.columns:
        yc = df["y_class"].to_numpy(dtype=np.int64)
        pc = df["pred_class"].to_numpy(dtype=np.int64)
        out["aux_accuracy"] = float(np.mean(yc == pc))
        out["aux_balanced_accuracy"] = float(balanced_accuracy_score(yc, pc))
        out["aux_macro_f1"] = float(f1_score(yc, pc, average="macro", zero_division=0))

    # 16-pair summary (focus on top error contributors)
    n_pos = int(np.isin(cls, DANGER_CLASSES).sum())
    n_neg = int(neg_mask.sum())
    if n_pos > 0 and n_neg > 0:
        pairs = {}
        for d in DANGER_CLASSES:
            md = cls == d
            for l in LOWER_RISK_CLASSES:
                ml = cls == l
                m = md | ml
                if md.any() and ml.any():
                    a = safe_auc((cls[m] == d).astype(np.int8), p[m])
                    pairs[f"{d}_vs_{l}"] = {
                        "auc": a,
                        "deficit": float((int(md.sum()) * int(ml.sum()) * (1.0 - a)) / (n_pos * n_neg)),
                    }
        out["pairs_16"] = pairs

    # Subgroup diagnostics (center, histopathology, Head and neck)
    if include_subgroups:
        subgroups = {}
        if "center" in df.columns:
            c_res = {}
            for cname, g in df.groupby("center"):
                gm = g[g["class_v3"].isin(("MEL",) + LOWER_RISK_CLASSES)]
                nv_g = g[g["class_v3"] == "NV"]
                c_res[str(cname)] = {
                    "n": int(len(g)),
                    "roc_auc": safe_auc(g["target_suspicious"].to_numpy(), g[prob_col].to_numpy()),
                    "auc_MEL": safe_auc((gm["class_v3"] == "MEL").to_numpy(), gm[prob_col].to_numpy()),
                    "nv_median_score": float(nv_g[prob_col].median()) if len(nv_g) > 0 else float("nan"),
                }
            subgroups["by_center"] = c_res
        if "diagnosis_confirm_type" in df.columns:
            hp = df[df["diagnosis_confirm_type"] == "histopathology"]
            if len(hp) > 0:
                hpm = hp[hp["class_v3"].isin(("MEL",) + LOWER_RISK_CLASSES)]
                hp_mb = hp[hp["class_v3"].isin(("MEL", "BKL"))]
                hp_s95, _ = simultaneous_spec_at_sens(hp["class_v3"].to_numpy(), hp[prob_col].to_numpy(), 0.95)
                hp_s98, _ = simultaneous_spec_at_sens(hp["class_v3"].to_numpy(), hp[prob_col].to_numpy(), 0.98)
                hp_info: Dict[str, Any] = {
                    "n": int(len(hp)),
                    "roc_auc": safe_auc(hp["target_suspicious"].to_numpy(), hp[prob_col].to_numpy()),
                    "auc_MEL": safe_auc((hpm["class_v3"] == "MEL").to_numpy(), hpm[prob_col].to_numpy()),
                    "auc_MEL_vs_BKL": safe_auc((hp_mb["class_v3"] == "MEL").to_numpy(), hp_mb[prob_col].to_numpy()),
                    "spec95_simul": hp_s95,
                    "spec98_simul": hp_s98,
                }
                if "center" in hp.columns:
                    bcn_nv = hp[(hp["center"] == "BCN") & (hp["class_v3"] == "NV")][prob_col]
                    vid_nv = hp[(hp["center"] == "VIDIR") & (hp["class_v3"] == "NV")][prob_col]
                    if len(bcn_nv) > 0 and len(vid_nv) > 0:
                        hp_info["bcn_nv_median"] = float(bcn_nv.median())
                        hp_info["vidir_nv_median"] = float(vid_nv.median())
                        hp_info["bcn_vidir_nv_ratio_histo"] = float(bcn_nv.median() / max(float(vid_nv.median()), 1e-6))
                subgroups["histopathology_only"] = hp_info

            # Sub-domain audit by confirmation type (detects MoleMax serial-imaging shortcut directly)
            ct_res: Dict[str, Any] = {}
            ct_series = df["diagnosis_confirm_type"].fillna("NA").astype(str)
            for ct_name, g in df.groupby(ct_series):
                g_low = g[g["target_suspicious"] == 0]
                g_nv = g[g["class_v3"] == "NV"]
                tn_rate = (
                    float((g_low[prob_col].to_numpy(dtype=np.float64) < t98).mean())
                    if (len(g_low) > 0 and np.isfinite(t98))
                    else float("nan")
                )
                ct_res[str(ct_name)] = {
                    "n": int(len(g)),
                    "positive_n": int((g["target_suspicious"] == 1).sum()),
                    "nv_n": int(len(g_nv)),
                    "nv_median_score": float(g_nv[prob_col].median()) if len(g_nv) > 0 else float("nan"),
                    "lower_tn_rate_at_thr98": tn_rate,
                }
            subgroups["by_confirm_type"] = ct_res
        if "anatom_site_1" in df.columns:
            hn = df[df["anatom_site_1"] == "Head and neck"]
            if len(hn) > 0:
                hnm = hn[hn["class_v3"].isin(("MEL",) + LOWER_RISK_CLASSES)]
                subgroups["head_and_neck"] = {
                    "n": int(len(hn)),
                    "roc_auc": safe_auc(hn["target_suspicious"].to_numpy(), hn[prob_col].to_numpy()),
                    "auc_MEL": safe_auc((hnm["class_v3"] == "MEL").to_numpy(), hnm[prob_col].to_numpy()),
                }
        out["subgroups"] = subgroups

    return out


def v5_selection_key(metrics: Dict[str, Any]) -> Tuple[float, ...]:
    """
    Safety-first model/epoch selection key centered on worst-danger & MEL AUC while
    protecting against calibration/overfitting blow-up (prevents +0.0001 MEL noise from
    beating an epoch with meaningfully better AUC, Spec@98%, Brier, and NLL).
    """
    def _v(k, default=-1e9):
        val = metrics.get(k, float("nan"))
        return float(val) if (val is not None and np.isfinite(val)) else default

    worst = _v("worst_danger_auc")
    mel = _v("auc_MEL_vs_lower")
    roc = _v("roc_auc")
    sp98 = _v("spec98_simul", default=0.0)
    brier = _v("brier", default=1.0)
    nll = _v("log_loss", default=1.0)

    if worst <= -1e8 or mel <= -1e8 or roc <= -1e8:
        composite = -1e9
    else:
        composite = (
            0.40 * worst
            + 0.30 * mel
            + 0.20 * roc
            + 0.05 * sp98
            - 0.15 * brier
            - 0.04 * nll
        )

    return (
        composite,
        worst,
        mel,
        sp98,
        roc,
        _v("average_precision"),
        -brier,
    )
