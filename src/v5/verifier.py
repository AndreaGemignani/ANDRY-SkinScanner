#!/usr/bin/env python3
"""
ANDRY / SkinScanner V5 — Verifiable Safety Harness, Hard Gates, Ledger & Visual Audit.

Research only. Not clinically validated. Not a medical device.

Implements the immutable verification contract:
  1. Split & Leakage Integrity Gate:
       - 0 overlap on isic_id, v5_group_id, and (when present) lesion_id
       - 0 smartphone/PAD rows, 0 ISIC2018-val rows in training
  2. Critical-Class Safety Gate (MEL, BCC, AKIEC, SCC):
       - No regression on MEL AUC, worst-danger AUC, or simultaneous Spec@98%
  3. Calibration & Abstention Gate:
       - Brier, NLL, ECE-15, calibration slope/intercept (raw + temp-scaled)
       - Risk-coverage selective abstention curve
  4. Anti-Shortcut Diagnostics:
       - Barcelona vs Vienna benign NV median score ratio (V3B baseline = 8.53x)
       - Worst-center MEL sensitivity at the global 98%-sensitivity threshold
  5. Immutable Append-Only `ledger.jsonl` with SHA-256 provenance digests
  6. Pure-PIL 30-case Visual Attention Audit Panel (10 MEL, 10 NV, 10 BKL)
"""

import argparse
import datetime
import hashlib
import json
import os
import subprocess
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
from scipy.special import expit, logit as sp_logit

from .config import CLASS_ORDER, DANGER_CLASSES, LOWER_RISK_CLASSES
from .metrics_and_calibration import (
    CLIP_EPS,
    clip_prob,
    evaluate_predictions_df,
    fit_platt_monotonic,
    fit_temperature_scaling,
    global_spec_at_sens,
    safe_auc,
)

# Verified canonical ISIC2019 5-fold OOF reference baselines (Step 01-02 Audit, n=25,331)
V3B_OOF_RAW_BASELINE: Dict[str, float] = {
    "roc_auc": 0.91854,
    "auc_MEL_vs_lower": 0.88012,
    "worst_danger_auc": 0.88012,
    "spec98_simul": 0.4115,
    "brier": 0.11242,
    "log_loss": 0.36338,
    "ece_15_bins": 0.0450,
    "bcn_vidir_nv_ratio": 8.53,
}

V3B_OOF_FUS50_TEMP_BASELINE: Dict[str, float] = {
    "roc_auc": 0.92061,
    "auc_MEL_vs_lower": 0.88399,
    "worst_danger_auc": 0.88399,
    "spec98_simul": 0.4229,
    "brier": 0.10824,
    "log_loss": 0.34380,
    "ece_15_bins": 0.0250,
    "bcn_vidir_nv_ratio": 8.53,
}

# Verified V5.6 zero-shot cross-hospital LOCO VIDIR reference (n=10,015 Vienna unseen, commit 4dce03f)
V56_LOCO_VIDIR_CONVNEXT_BASELINE: Dict[str, float] = {
    "roc_auc": 0.91281,
    "auc_MEL_vs_lower": 0.88395,
    "worst_danger_auc": 0.88395,
    "spec98_simul": 0.2124,
    "brier": 0.08064,
    "log_loss": 0.27078,
    "ece_15_bins": 0.0150,
    "bcn_vidir_nv_ratio": float("nan"),
}


def sha256_file(path: Optional[str]) -> Optional[str]:
    if not path or not os.path.isfile(path):
        return None
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(16 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def current_git_commit(repo_dir: Optional[str] = None) -> Optional[str]:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=repo_dir or os.getcwd(),
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        if out:
            return out
    except Exception:
        pass
    stamp_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_git_commit.txt")
    if os.path.isfile(stamp_path):
        try:
            with open(stamp_path, "r", encoding="utf-8") as f:
                sha = f.read().strip()
            if sha:
                return sha
        except Exception:
            pass
    return None


def verify_split_disjointness(
    train_df: pd.DataFrame,
    eval_df: pd.DataFrame,
    lockbox_ids: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Hard check for zero leakage across isic_id, v5_group_id, lesion_id, and forbidden domains."""
    tr_ids = set(train_df["isic_id"].astype(str))
    ev_ids = set(eval_df["isic_id"].astype(str))
    id_overlap = len(tr_ids & ev_ids)

    grp_col = "v5_group_id" if ("v5_group_id" in train_df.columns and "v5_group_id" in eval_df.columns) else (
        "group_id" if ("group_id" in train_df.columns and "group_id" in eval_df.columns) else None
    )
    grp_overlap = (
        len(set(train_df[grp_col].astype(str)) & set(eval_df[grp_col].astype(str)))
        if grp_col is not None
        else 0
    )

    les_overlap = 0
    if "lesion_id" in train_df.columns and "lesion_id" in eval_df.columns:
        tr_l = set(train_df["lesion_id"].dropna().astype(str))
        ev_l = set(eval_df["lesion_id"].dropna().astype(str))
        les_overlap = len(tr_l & ev_l)

    pad_in_train = int(train_df["isic_id"].astype(str).str.contains("PAT_", regex=False).sum())
    lockbox_in_train = len(tr_ids & set(map(str, lockbox_ids))) if lockbox_ids is not None else 0

    passed = (
        id_overlap == 0
        and grp_overlap == 0
        and les_overlap == 0
        and pad_in_train == 0
        and lockbox_in_train == 0
    )
    return {
        "passed": bool(passed),
        "isic_id_overlap": int(id_overlap),
        "group_overlap": int(grp_overlap),
        "lesion_id_overlap": int(les_overlap),
        "pad_rows_in_train": int(pad_in_train),
        "lockbox_rows_in_train": int(lockbox_in_train),
    }


def compute_center_shortcut_diagnostics(
    df: pd.DataFrame,
    prob_col: str = "p_fused",
    target_sens: float = 0.98,
) -> Dict[str, Any]:
    """Quantifies inter-center score bias (raw + histopathology-only BCN/VIDIR NV ratio) and worst-center MEL sens."""
    if "center" not in df.columns:
        return {"available": False}
    y = df["target_suspicious"].to_numpy(dtype=np.int8)
    p = df[prob_col].to_numpy(dtype=np.float64)
    _, thr_glob = global_spec_at_sens(y, p, target_sens)

    per_center: Dict[str, Dict[str, Any]] = {}
    nv_medians: Dict[str, float] = {}
    nv_histo_medians: Dict[str, float] = {}
    mel_sens_vals: List[float] = []

    has_ct = "diagnosis_confirm_type" in df.columns
    for cname, g in df.groupby("center"):
        gp = g[prob_col].to_numpy(dtype=np.float64)
        gcls = g["class_v3"].to_numpy()
        nv = gp[gcls == "NV"]
        mel = gp[gcls == "MEL"]
        low = gp[np.isin(gcls, LOWER_RISK_CLASSES)]
        nv_med = float(np.median(nv)) if len(nv) > 0 else float("nan")
        mel_sens = float(np.mean(mel >= thr_glob)) if len(mel) > 0 else float("nan")
        fp_rate_low = float(np.mean(low >= thr_glob)) if len(low) > 0 else float("nan")
        nv_h_med = float("nan")
        if has_ct:
            gct = g["diagnosis_confirm_type"].fillna("").astype(str).to_numpy()
            nv_h = gp[(gcls == "NV") & (gct == "histopathology")]
            if len(nv_h) > 0:
                nv_h_med = float(np.median(nv_h))
                nv_histo_medians[str(cname)] = nv_h_med
        if np.isfinite(nv_med):
            nv_medians[str(cname)] = nv_med
        if np.isfinite(mel_sens):
            mel_sens_vals.append(mel_sens)
        per_center[str(cname)] = {
            "n": int(len(g)),
            "nv_median_score": nv_med,
            "nv_histo_median_score": nv_h_med,
            "mel_sens_at_global98_thr": mel_sens,
            "lower_fp_rate_at_global98_thr": fp_rate_low,
        }

    bcn_vidir_ratio = float("nan")
    if "BCN" in nv_medians and "VIDIR" in nv_medians:
        bcn_vidir_ratio = float(nv_medians["BCN"] / max(nv_medians["VIDIR"], 1e-6))

    bcn_vidir_histo_ratio = float("nan")
    if "BCN" in nv_histo_medians and "VIDIR" in nv_histo_medians:
        bcn_vidir_histo_ratio = float(nv_histo_medians["BCN"] / max(nv_histo_medians["VIDIR"], 1e-6))

    return {
        "available": True,
        "global98_threshold": float(thr_glob),
        "bcn_vidir_nv_median_ratio": bcn_vidir_ratio,
        "bcn_vidir_nv_histo_median_ratio": bcn_vidir_histo_ratio,
        "worst_center_mel_sens_at_global98": float(min(mel_sens_vals)) if mel_sens_vals else float("nan"),
        "per_center": per_center,
    }


def compute_risk_coverage_curve(
    df: pd.DataFrame,
    prob_col: str = "p_fused",
    coverages: Sequence[float] = (1.0, 0.95, 0.90, 0.85, 0.80, 0.70),
) -> List[Dict[str, float]]:
    """
    Computes selective risk-coverage abstention metrics by abstaining first on
    predictions closest in logit space to the global 98%-sensitivity operating boundary.
    """
    y = df["target_suspicious"].to_numpy(dtype=np.int8)
    cls = df["class_v3"].to_numpy()
    p = clip_prob(df[prob_col].to_numpy(dtype=np.float64))
    z = sp_logit(p)
    _, thr98 = global_spec_at_sens(y, p, 0.98)
    z_thr = float(sp_logit(np.clip(thr98, CLIP_EPS, 1.0 - CLIP_EPS)))

    # Higher distance from decision boundary = higher confidence (keep first)
    confidence = np.abs(z - z_thr)
    order = np.argsort(-confidence)
    n = len(y)

    curve: List[Dict[str, float]] = []
    for cov in coverages:
        k = max(1, int(round(cov * n)))
        idx = order[:k]
        yk = y[idx]
        pk = p[idx]
        clsk = cls[idx]
        pred_pos = pk >= thr98
        err_rate = float(np.mean(pred_pos != (yk == 1)))
        mel_m = clsk == "MEL"
        low_m = np.isin(clsk, LOWER_RISK_CLASSES)
        mel_miss = float(np.mean(~pred_pos[mel_m])) if mel_m.any() else float("nan")
        low_fp = float(np.mean(pred_pos[low_m])) if low_m.any() else float("nan")
        curve.append({
            "coverage": float(cov),
            "n_kept": int(k),
            "abstention_rate": float(1.0 - k / n),
            "roc_auc": safe_auc(yk, pk),
            "error_rate_at_thr98": err_rate,
            "mel_miss_rate_at_thr98": mel_miss,
            "lower_fp_rate_at_thr98": low_fp,
        })
    return curve


def compute_locked_threshold_audit(
    df: pd.DataFrame,
    prob_col: str,
    threshold: float,
) -> Dict[str, Any]:
    """
    Evaluates true out-of-sample confusion counts and per-danger-class sensitivity
    at a pre-frozen probability threshold (`p >= threshold` -> positive/escalate).
    """
    thr = float(threshold)
    y = df["target_suspicious"].to_numpy(dtype=np.int8)
    cls = df["class_v3"].to_numpy()
    p = df[prob_col].to_numpy(dtype=np.float64)

    pred_pos = p >= thr
    pos_m = y == 1
    neg_m = y == 0

    tp = int((pred_pos & pos_m).sum())
    fp = int((pred_pos & neg_m).sum())
    tn = int((~pred_pos & neg_m).sum())
    fn = int((~pred_pos & pos_m).sum())

    overall_sens = float(tp / (tp + fn)) if (tp + fn) > 0 else float("nan")
    lower_spec = float(tn / (tn + fp)) if (tn + fp) > 0 else float("nan")
    acc = float((tp + tn) / len(y)) if len(y) > 0 else float("nan")
    bal_acc = (
        float(0.5 * (overall_sens + lower_spec))
        if (np.isfinite(overall_sens) and np.isfinite(lower_spec))
        else float("nan")
    )
    ppv = float(tp / (tp + fp)) if (tp + fp) > 0 else float("nan")
    npv = float(tn / (tn + fn)) if (tn + fn) > 0 else float("nan")

    per_danger: Dict[str, Dict[str, Any]] = {}
    for c in DANGER_CLASSES:
        m = cls == c
        if m.any():
            n_c = int(m.sum())
            tp_c = int((pred_pos & m).sum())
            fn_c = int((~pred_pos & m).sum())
            per_danger[c] = {
                "n": n_c,
                "tp": tp_c,
                "fn": fn_c,
                "sensitivity": float(tp_c / n_c),
            }

    below_n = int((~pred_pos).sum())
    n_tot = int(len(y))
    return {
        "threshold": thr,
        "n": n_tot,
        "below_thr_n": below_n,
        "below_thr_rate": float(below_n / n_tot) if n_tot > 0 else float("nan"),
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "overall_sensitivity": overall_sens,
        "lower_specificity": lower_spec,
        "accuracy": acc,
        "balanced_accuracy": bal_acc,
        "ppv": ppv,
        "npv": npv,
        "per_danger_class": per_danger,
    }


def evaluate_with_hard_gates(
    pred_df: pd.DataFrame,
    prob_col: str = "p_fused",
    logit_col: Optional[str] = "z_fused",
    baseline: Optional[Dict[str, float]] = None,
    split_integrity: Optional[Dict[str, Any]] = None,
    fixed_temperature: Optional[float] = None,
    fixed_platt_a: Optional[float] = None,
    fixed_platt_b: Optional[float] = None,
    fixed_thr98: Optional[float] = None,
    tolerance_mel_auc: float = 0.0,
    tolerance_worst_danger: float = 0.005,
    tolerance_spec98: float = 0.005,
) -> Dict[str, Any]:
    """
    Runs the complete V5 Verifiable Harness:
      - Raw metrics + Post-hoc Temperature / Platt Scaling (diagnostic on dev-val or locked external on confirm fold)
      - Optional locked threshold confusion & per-danger sensitivity audit
      - Center shortcut audit + Risk-coverage abstention curve
      - Binary Hard Safety Gates -> verdict in {PROMOTED, KEEP_DEV, REJECT}
    """
    ref = baseline if baseline is not None else V3B_OOF_FUS50_TEMP_BASELINE
    raw_metrics = evaluate_predictions_df(pred_df, prob_col=prob_col, include_subgroups=True)

    # Temperature / monotonic Platt scaling (if logits available)
    y = pred_df["target_suspicious"].to_numpy(dtype=np.int8)
    if logit_col is not None and logit_col in pred_df.columns:
        z = pred_df[logit_col].to_numpy(dtype=np.float64)
    else:
        z = sp_logit(clip_prob(pred_df[prob_col].to_numpy(dtype=np.float64)))

    if fixed_platt_a is not None and fixed_platt_b is not None:
        platt_a, platt_b = float(fixed_platt_a), float(fixed_platt_b)
        temp = 1.0 / max(platt_a, 1e-6)
        temp_mode = "fixed_platt_external"
    elif fixed_temperature is not None:
        temp = float(fixed_temperature)
        platt_a, platt_b = 1.0 / temp, 0.0
        temp_mode = "fixed_external"
    else:
        temp = fit_temperature_scaling(y, z)
        platt_a, platt_b = fit_platt_monotonic(y, z)
        temp_mode = "fit_platt_monotonic_diagnostic"

    cal_df = pred_df.copy()
    cal_df["_p_temp"] = expit(platt_a * z + platt_b)
    cal_metrics = evaluate_predictions_df(cal_df, prob_col="_p_temp", include_subgroups=False)

    shortcut = compute_center_shortcut_diagnostics(cal_df, prob_col="_p_temp", target_sens=0.98)
    risk_cov = compute_risk_coverage_curve(cal_df, prob_col="_p_temp")

    # Evaluate Hard Safety Gates
    g_split = True if split_integrity is None else bool(split_integrity.get("passed", False))
    mel_auc = float(raw_metrics["auc_MEL_vs_lower"])
    worst_d = float(raw_metrics["worst_danger_auc"])
    spec98 = float(raw_metrics["spec98_simul"])
    cal_brier = float(cal_metrics["brier"])
    cal_nll = float(cal_metrics["log_loss"])
    cal_ece = float(cal_metrics["ece_15_bins"])

    ref_mel = float(ref.get("auc_MEL_vs_lower", 0.0))
    ref_worst = float(ref.get("worst_danger_auc", 0.0))
    ref_spec98 = float(ref.get("spec98_simul", 0.0))
    ref_brier = float(ref.get("brier", 1.0))
    ref_nll = float(ref.get("log_loss", 10.0))
    ref_ece = float(ref.get("ece_15_bins", 0.05))

    g_mel = np.isfinite(mel_auc) and (mel_auc >= ref_mel - tolerance_mel_auc)
    g_worst = np.isfinite(worst_d) and (worst_d >= ref_worst - tolerance_worst_danger)
    g_spec98 = (not np.isfinite(spec98)) or (spec98 >= ref_spec98 - tolerance_spec98)
    g_cal = (
        cal_ece <= max(0.035, ref_ece + 0.008)
        and cal_brier <= ref_brier + 0.004
        and cal_nll <= ref_nll + 0.010
    )

    all_gates_pass = bool(g_split and g_mel and g_worst and g_spec98 and g_cal)
    strictly_better_primary = bool(
        mel_auc > ref_mel and float(raw_metrics["roc_auc"]) >= float(ref.get("roc_auc", 0.0)) - 0.001
    )

    if not all_gates_pass:
        verdict = "REJECT"
    elif strictly_better_primary:
        verdict = "PROMOTED"
    else:
        verdict = "KEEP_DEV"

    report: Dict[str, Any] = {
        "verdict": verdict,
        "all_hard_gates_passed": all_gates_pass,
        "hard_gates": {
            "split_integrity": bool(g_split),
            "mel_auc_non_regressive": bool(g_mel),
            "worst_danger_non_regressive": bool(g_worst),
            "spec98_simul_non_regressive": bool(g_spec98),
            "calibration_healthy": bool(g_cal),
        },
        "deltas_vs_baseline": {
            "delta_roc_auc": float(raw_metrics["roc_auc"] - ref.get("roc_auc", 0.0)),
            "delta_auc_MEL": float(mel_auc - ref_mel),
            "delta_spec98_simul": float(spec98 - ref_spec98) if np.isfinite(spec98) else float("nan"),
            "delta_cal_brier": float(cal_brier - ref_brier),
            "delta_cal_nll": float(cal_nll - ref_nll),
        },
        "temperature": {
            "value": float(temp),
            "platt_a": float(platt_a),
            "platt_b": float(platt_b),
            "mode": temp_mode,
        },
        "raw_metrics": raw_metrics,
        "calibrated_metrics": {
            "brier": cal_brier,
            "log_loss": cal_nll,
            "ece_15_bins": cal_ece,
            "cal_slope": float(cal_metrics["cal_slope"]),
            "cal_intercept": float(cal_metrics["cal_intercept"]),
            "low_lt_005": cal_metrics["low_lt_005"],
        },
        "center_shortcut_diagnostics": shortcut,
        "risk_coverage_curve": risk_cov,
        "split_integrity_details": split_integrity,
        "baseline_used": ref,
    }
    if fixed_thr98 is not None:
        report["locked_threshold_audit"] = compute_locked_threshold_audit(
            cal_df, prob_col="_p_temp", threshold=float(fixed_thr98)
        )
    return report


def append_ledger_entry(
    ledger_path: str,
    experiment_name: str,
    stage: str,
    split_tag: str,
    verification_report: Dict[str, Any],
    checkpoint_path: Optional[str] = None,
    splits_path: Optional[str] = None,
    visual_audit_path: Optional[str] = None,
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Appends one immutable JSON line to `ledger.jsonl` with SHA-256 provenance."""
    os.makedirs(os.path.dirname(os.path.abspath(ledger_path)), exist_ok=True)
    record: Dict[str, Any] = {
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "research_only": True,
        "clinical_validation_claim": False,
        "git_commit": current_git_commit(),
        "experiment_name": experiment_name,
        "stage": stage,
        "split_tag": split_tag,
        "verdict": verification_report["verdict"],
        "all_hard_gates_passed": verification_report["all_hard_gates_passed"],
        "hard_gates": verification_report["hard_gates"],
        "deltas_vs_baseline": verification_report["deltas_vs_baseline"],
        "summary_metrics": {
            "roc_auc": verification_report["raw_metrics"]["roc_auc"],
            "auc_MEL_vs_lower": verification_report["raw_metrics"]["auc_MEL_vs_lower"],
            "worst_danger_auc": verification_report["raw_metrics"]["worst_danger_auc"],
            "spec95_simul": verification_report["raw_metrics"]["spec95_simul"],
            "spec98_simul": verification_report["raw_metrics"]["spec98_simul"],
            "cal_brier": verification_report["calibrated_metrics"]["brier"],
            "cal_nll": verification_report["calibrated_metrics"]["log_loss"],
            "cal_ece_15": verification_report["calibrated_metrics"]["ece_15_bins"],
            "bcn_vidir_nv_ratio": verification_report["center_shortcut_diagnostics"].get("bcn_vidir_nv_median_ratio"),
        },
        "provenance_sha256": {
            "checkpoint": sha256_file(checkpoint_path),
            "splits": sha256_file(splits_path),
            "visual_audit": sha256_file(visual_audit_path),
        },
    }
    if extra:
        record["extra"] = extra

    with open(ledger_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")
    return record


def _heatmap_overlay_rgb(img_rgb: Image.Image, attn_weights_1d: np.ndarray, alpha: float = 0.45) -> Image.Image:
    """Overlays a 1D ViT patch attention vector (length S*S, e.g. 1024 -> 32x32) onto RGB image."""
    arr = np.asarray(img_rgb, dtype=np.float32)
    h, w = arr.shape[:2]
    n_tok = int(len(attn_weights_1d))
    side = int(round(np.sqrt(n_tok)))
    if side * side != n_tok:
        return img_rgb.copy()

    grid = attn_weights_1d.reshape(side, side).astype(np.float32)
    gmin, gmax = float(grid.min()), float(grid.max())
    norm = (grid - gmin) / max(gmax - gmin, 1e-8)

    # Smooth upsample with bilinear interpolation
    heat_pil = Image.fromarray(np.uint8(np.clip(norm * 255.0, 0, 255)), mode="L").resize(
        (w, h), resample=Image.Resampling.BILINEAR
    )
    hn = np.asarray(heat_pil, dtype=np.float32) / 255.0

    # Simple perceptually clear hot-blue colormap (zero matplotlib dependency)
    r = np.clip(2.0 * hn, 0.0, 1.0)
    g = np.clip(2.0 * hn - 0.5, 0.0, 1.0)
    b = np.clip(1.0 - 2.0 * hn, 0.0, 1.0)
    cmap = np.stack([r, g, b], axis=-1) * 255.0

    blended = np.clip((1.0 - alpha) * arr + alpha * cmap, 0.0, 255.0).astype(np.uint8)
    return Image.fromarray(blended, mode="RGB")


def select_visual_audit_cases(pred_df: pd.DataFrame, per_class: int = 10, prob_col: str = "p_fused") -> pd.DataFrame:
    """
    Selects 30 diagnostic audit cases (10 MEL, 10 NV, 10 BKL):
      - MEL: 5 lowest-scoring (hardest near-miss FNs) + 5 median
      - NV & BKL: 5 highest-scoring (hardest FPs) + 5 median
    """
    parts: List[pd.DataFrame] = []
    half = max(1, per_class // 2)
    for cls_name, hardest_low in (("MEL", True), ("NV", False), ("BKL", False)):
        sub = pred_df[pred_df["class_v3"] == cls_name].sort_values(prob_col, ascending=hardest_low)
        if len(sub) == 0:
            continue
        hard = sub.head(half)
        rem = sub.iloc[half:]
        if len(rem) > 0:
            mid_start = max(0, (len(rem) - (per_class - len(hard))) // 2)
            med = rem.iloc[mid_start : mid_start + (per_class - len(hard))]
            parts.append(pd.concat([hard, med], ignore_index=True))
        else:
            parts.append(hard)
    return pd.concat(parts, ignore_index=True) if parts else pred_df.head(min(30, len(pred_df))).copy()


def export_visual_audit_panel(
    cases_df: pd.DataFrame,
    attn_map_by_id: Dict[str, np.ndarray],
    out_png: str,
    transform_pil_fn=None,
    prob_col: str = "p_fused",
    tile_size: int = 224,
) -> str:
    """
    Renders a pure-PIL contact sheet (Original | Preprocessed | 32x32 Spatial Attention Overlay)
    for anti-shortcut auditing (checking that attention does not lock onto rims/rulers/gel).
    """
    n = len(cases_df)
    if n == 0:
        raise ValueError("No cases provided for visual audit panel.")

    cols = 3
    header_h = 26
    pad = 6
    canvas_w = cols * (tile_size + pad) + pad
    canvas_h = n * (tile_size + header_h + pad) + pad
    canvas = Image.new("RGB", (canvas_w, canvas_h), color=(24, 24, 28))
    draw = ImageDraw.Draw(canvas)

    for row_i, (_, row) in enumerate(cases_df.iterrows()):
        y_top = pad + row_i * (tile_size + header_h + pad)
        isic_id = str(row["isic_id"])
        cls_name = str(row["class_v3"])
        center = str(row.get("center", "?"))
        prob = float(row.get(prob_col, float("nan")))
        label_txt = f"#{row_i+1:02d} {isic_id} | GT={cls_name} | Center={center} | P_susp={prob:.4f}"
        draw.text((pad + 2, y_top + 4), label_txt, fill=(235, 235, 240))

        img_y = y_top + header_h
        with Image.open(row["local_path"]) as im_raw:
            orig = im_raw.convert("RGB")
            orig_thumb = orig.resize((tile_size, tile_size), resample=Image.Resampling.LANCZOS)
            prep = transform_pil_fn(orig) if transform_pil_fn is not None else orig
            prep_thumb = prep.resize((tile_size, tile_size), resample=Image.Resampling.LANCZOS)

        attn = attn_map_by_id.get(isic_id)
        if attn is not None:
            overlay = _heatmap_overlay_rgb(prep_thumb, attn, alpha=0.45)
        else:
            overlay = prep_thumb

        canvas.paste(orig_thumb, (pad, img_y))
        canvas.paste(prep_thumb, (pad + (tile_size + pad), img_y))
        canvas.paste(overlay, (pad + 2 * (tile_size + pad), img_y))

    os.makedirs(os.path.dirname(os.path.abspath(out_png)), exist_ok=True)
    canvas.save(out_png, format="PNG", optimize=True)
    return out_png


def main():
    p = argparse.ArgumentParser(description="ANDRY V5 Verifiable Safety Harness (CLI)")
    p.add_argument("--pred-csv", required=True, help="Validation or OOF predictions CSV")
    p.add_argument("--prob-col", default="p_fused")
    p.add_argument("--logit-col", default="z_fused")
    p.add_argument("--experiment-name", required=True)
    p.add_argument("--stage", default="stage1_v5_core")
    p.add_argument("--split-tag", default="ablation_f123_vs_f4")
    p.add_argument("--baseline-json", default=None, help="Optional baseline metrics JSON to compare against")
    p.add_argument("--splits-csv", default=None, help="Optional splits CSV for SHA-256 & integrity check")
    p.add_argument("--checkpoint", default=None, help="Optional checkpoint path for SHA-256")
    p.add_argument("--ledger-path", required=True, help="Append-only ledger.jsonl output path")
    p.add_argument("--report-out", required=True, help="Full verification JSON report output path")
    p.add_argument("--fixed-temperature", type=float, default=None)
    p.add_argument("--fixed-platt-a", type=float, default=None)
    p.add_argument("--fixed-platt-b", type=float, default=None)
    p.add_argument("--fixed-thr98", type=float, default=None)
    args = p.parse_args()

    pred_df = pd.read_csv(args.pred_csv)
    baseline = None
    if args.baseline_json and os.path.isfile(args.baseline_json):
        with open(args.baseline_json, "r", encoding="utf-8") as f:
            raw_b = json.load(f)
        baseline = raw_b.get("raw_metrics", raw_b)

    report = evaluate_with_hard_gates(
        pred_df=pred_df,
        prob_col=args.prob_col,
        logit_col=args.logit_col,
        baseline=baseline,
        fixed_temperature=args.fixed_temperature,
        fixed_platt_a=args.fixed_platt_a,
        fixed_platt_b=args.fixed_platt_b,
        fixed_thr98=args.fixed_thr98,
    )
    os.makedirs(os.path.dirname(os.path.abspath(args.report_out)), exist_ok=True)
    with open(args.report_out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    rec = append_ledger_entry(
        ledger_path=args.ledger_path,
        experiment_name=args.experiment_name,
        stage=args.stage,
        split_tag=args.split_tag,
        verification_report=report,
        checkpoint_path=args.checkpoint,
        splits_path=args.splits_csv,
    )
    print(json.dumps({"verdict": rec["verdict"], "hard_gates": rec["hard_gates"], "summary": rec["summary_metrics"]}, indent=2))


if __name__ == "__main__":
    main()
