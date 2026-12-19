#!/usr/bin/env python3
"""
ANDRY / SkinScanner V5.5 — Cross-Architecture Ensemble Evaluator (ViT + Continuous CNN).

Research only. Not clinically validated. Not a medical device.

Fuses two aligned validation prediction CSVs (e.g. MedSigLIP-448 LoRA Physics ViT +
ConvNeXtV2-Base Physics CNN) in logit space, verifies Hard Safety Gates via verifier.py,
computes paired lesion-group bootstrap 95% CIs vs each individual expert, saves full
ensemble predictions + report, and logs cleanly to ledger.jsonl.
"""

import argparse
import json
import os
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from scipy.special import expit
import torch

from .config import CLASS_ORDER, DANGER_INDICES
from .losses import fused_suspicious_logit
from .metrics_and_calibration import evaluate_predictions_df, v5_selection_key
from .verifier import append_ledger_entry, evaluate_with_hard_gates, sha256_file


def blend_predictions_df(
    df_a: pd.DataFrame,
    df_b: pd.DataFrame,
    weight_a: float = 0.60,
    aux_alpha: float = 0.50,
) -> pd.DataFrame:
    """Aligns two prediction DataFrames by isic_id and blends binary + 8-class logits in FP32."""
    wa = float(weight_a)
    wb = 1.0 - wa
    a = df_a.sort_values("isic_id").reset_index(drop=True)
    b = df_b.sort_values("isic_id").reset_index(drop=True)
    assert len(a) == len(b) and (a["isic_id"].astype(str).to_numpy() == b["isic_id"].astype(str).to_numpy()).all(), (
        "Prediction CSVs do not share identical aligned isic_id sets!"
    )

    out = a.copy()
    z_bin = wa * a["z_binary"].to_numpy(dtype=np.float64) + wb * b["z_binary"].to_numpy(dtype=np.float64)
    z_aux = np.stack(
        [
            wa * a[f"z_class_{c}"].to_numpy(dtype=np.float64)
            + wb * b[f"z_class_{c}"].to_numpy(dtype=np.float64)
            for c in CLASS_ORDER
        ],
        axis=1,
    )
    a_t = torch.from_numpy(z_aux)
    b_t = torch.from_numpy(z_bin)
    q_aux = torch.softmax(a_t, dim=1).numpy()
    z_fus = fused_suspicious_logit(b_t, a_t, aux_alpha=aux_alpha).numpy()

    out["z_binary"] = z_bin
    out["p_binary"] = expit(z_bin)
    out["s_aux"] = q_aux[:, list(DANGER_INDICES)].sum(axis=1)
    out["z_fused"] = z_fus
    out["p_fused"] = expit(z_fus)
    out["pred_class"] = np.argmax(q_aux, axis=1)
    for i, c in enumerate(CLASS_ORDER):
        out[f"z_class_{c}"] = z_aux[:, i]
        out[f"p_class_{c}"] = q_aux[:, i]
    return out


def paired_group_bootstrap_delta(
    df_ens: pd.DataFrame,
    df_ref: pd.DataFrame,
    n_boot: int = 500,
    seed: int = 20261219,
) -> Dict[str, Dict[str, float]]:
    """Paired lesion-group bootstrap 95% CI for (Ensemble - Reference) on AUC, MEL AUC, Brier, NLL."""
    from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

    rng = np.random.default_rng(seed)
    groups = df_ens["v5_group_id"].astype(str).to_numpy()
    uniq_g = np.unique(groups)
    g_to_idx: Dict[str, np.ndarray] = {g: np.where(groups == g)[0] for g in uniq_g}
    idx_lists = [g_to_idx[g] for g in uniq_g]
    n_g = len(idx_lists)

    y_bin = df_ens["target_suspicious"].to_numpy(dtype=int)
    cls = df_ens["class_v3"].astype(str).to_numpy()
    p_e = np.clip(df_ens["p_fused"].to_numpy(dtype=np.float64), 1e-6, 1.0 - 1e-6)
    p_r = np.clip(df_ref["p_fused"].to_numpy(dtype=np.float64), 1e-6, 1.0 - 1e-6)

    d_auc, d_mel, d_brier, d_nll = [], [], [], []
    for _ in range(int(n_boot)):
        draw = rng.integers(0, n_g, size=n_g)
        sel = np.concatenate([idx_lists[i] for i in draw])
        yb = y_bin[sel]
        if yb.min() == yb.max():
            continue
        pe, pr = p_e[sel], p_r[sel]
        d_auc.append(float(roc_auc_score(yb, pe) - roc_auc_score(yb, pr)))
        d_brier.append(float(brier_score_loss(yb, pe) - brier_score_loss(yb, pr)))
        d_nll.append(float(log_loss(yb, pe) - log_loss(yb, pr)))

        csel = cls[sel]
        m_mask = (csel == "MEL") | (yb == 0)
        ym = (csel[m_mask] == "MEL").astype(int)
        if ym.min() != ym.max():
            d_mel.append(float(roc_auc_score(ym, pe[m_mask]) - roc_auc_score(ym, pr[m_mask])))

    def _summ(arr: List[float]) -> Dict[str, float]:
        a = np.asarray(arr, dtype=np.float64)
        return {
            "mean": float(a.mean()),
            "ci_low_95": float(np.percentile(a, 2.5)),
            "ci_high_95": float(np.percentile(a, 97.5)),
            "prob_gt_0": float((a > 0).mean()),
        }

    return {
        "delta_roc_auc": _summ(d_auc),
        "delta_auc_MEL": _summ(d_mel),
        "delta_brier": _summ(d_brier),
        "delta_nll": _summ(d_nll),
    }


def main():
    p = argparse.ArgumentParser(description="ANDRY V5.5 Cross-Architecture Ensemble Evaluator (ViT + CNN)")
    p.add_argument("--pred-a", required=True, help="Expert A predictions CSV (e.g. ViT v5_physics_lora)")
    p.add_argument("--pred-b", required=True, help="Expert B predictions CSV (e.g. CNN v5_physics_convnext)")
    p.add_argument("--name-a", default="vit_physics_lora")
    p.add_argument("--name-b", default="cnn_physics_convnext")
    p.add_argument("--weights", default="0.50,0.60,0.65,0.70,0.75", help="Comma-separated weights for Expert A")
    p.add_argument("--fixed-weight-a", type=float, default=None, help="Optional single pre-frozen weight for lockbox eval")
    p.add_argument("--split-tag", default="ablation_f123_vs_f4")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--baseline-json", default=None)
    p.add_argument("--ledger-path", default=None)
    p.add_argument("--n-boot", type=int, default=500)
    args = p.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    df_a = pd.read_csv(args.pred_a).sort_values("isic_id").reset_index(drop=True)
    df_b = pd.read_csv(args.pred_b).sort_values("isic_id").reset_index(drop=True)

    corr = float(np.corrcoef(df_a["z_fused"].to_numpy(dtype=np.float64), df_b["z_fused"].to_numpy(dtype=np.float64))[0, 1])
    print(f"Ensemble alignment verified (n={len(df_a)}) | logit corr({args.name_a}, {args.name_b}) = {corr:.5f}")

    baseline = None
    if args.baseline_json and os.path.isfile(args.baseline_json):
        with open(args.baseline_json, "r", encoding="utf-8") as f:
            rb = json.load(f)
        baseline = rb.get("raw_metrics", rb)

    w_list = [float(args.fixed_weight_a)] if args.fixed_weight_a is not None else [float(x) for x in args.weights.split(",")]

    sweep = []
    best_w = None
    best_key = None
    best_df = None
    best_rep = None

    print(f"{'w_A':>6} | {'AUC':>7} | {'MEL':>7} | {'BCC':>7} | {'Sp95S':>6} | {'Sp98S':>6} | {'Brier':>7} | {'NLL':>7} | {'BCN/VID':>7}")
    print("-" * 82)
    for wa in [0.0] + w_list + [1.0]:
        bdf = blend_predictions_df(df_a, df_b, weight_a=wa)
        m = evaluate_predictions_df(bdf, prob_col="p_fused", include_subgroups=True)
        rep = evaluate_with_hard_gates(bdf, prob_col="p_fused", logit_col="z_fused", baseline=baseline)
        ratio = rep["center_shortcut_diagnostics"].get("bcn_vidir_nv_median_ratio", float("nan"))
        print(
            f"{wa:6.2f} | {m['roc_auc']:7.5f} | {m['auc_MEL_vs_lower']:7.5f} | {m['auc_BCC_vs_lower']:7.5f} | "
            f"{m['spec95_simul']*100:5.2f}% | {m['spec98_simul']*100:5.2f}% | {m['brier']:7.5f} | {m['log_loss']:7.5f} | {ratio:6.2f}x"
        )
        if wa in w_list:
            sweep.append({"weight_a": wa, "raw_metrics": m, "verdict": rep["verdict"]})
            k = v5_selection_key(m)
            if best_key is None or k > best_key:
                best_key = k
                best_w = wa
                best_df = bdf
                best_rep = rep

    assert best_df is not None and best_rep is not None and best_w is not None
    boot_vs_a = paired_group_bootstrap_delta(best_df, df_a, n_boot=args.n_boot)
    boot_vs_b = paired_group_bootstrap_delta(best_df, df_b, n_boot=args.n_boot)

    best_csv = os.path.join(args.out_dir, "ensemble_best_predictions.csv")
    best_df.to_csv(best_csv, index=False)

    summary = {
        "name_a": args.name_a,
        "name_b": args.name_b,
        "pred_a_sha256": sha256_file(args.pred_a),
        "pred_b_sha256": sha256_file(args.pred_b),
        "logit_correlation": corr,
        "best_weight_a": best_w,
        "best_verification_report": best_rep,
        "bootstrap_vs_expert_a": boot_vs_a,
        "bootstrap_vs_expert_b": boot_vs_b,
        "sweep": sweep,
    }
    out_json = os.path.join(args.out_dir, "ensemble_verification_report.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    if args.ledger_path:
        append_ledger_entry(
            ledger_path=args.ledger_path,
            experiment_name=f"ensemble_{args.name_a}_plus_{args.name_b}_w{int(round(best_w*100))}",
            stage="stage3_vit_cnn_ensemble",
            split_tag=args.split_tag,
            verification_report=best_rep,
            extra={
                "weight_a": best_w,
                "logit_correlation": corr,
                "bootstrap_vs_a_mel": boot_vs_a["delta_auc_MEL"],
                "bootstrap_vs_b_mel": boot_vs_b["delta_auc_MEL"],
            },
        )
    print(f"\n[ENSEMBLE BEST w_A={best_w:.2f} | Verdict={best_rep['verdict']}] saved -> {out_json}")
    print("Bootstrap vs Expert A (dMEL):", json.dumps(boot_vs_a["delta_auc_MEL"]))
    print("Bootstrap vs Expert B (dMEL):", json.dumps(boot_vs_b["delta_auc_MEL"]))


if __name__ == "__main__":
    main()
