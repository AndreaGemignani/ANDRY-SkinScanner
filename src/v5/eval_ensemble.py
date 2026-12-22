#!/usr/bin/env python3
"""
ANDRY / SkinScanner V5.7 — Cross-Architecture Ensemble Evaluator (ViT + Continuous CNN).

Research only. Not clinically validated. Not a medical device.

Fuses two aligned validation prediction CSVs (e.g. MedSigLIP-448 LoRA ViT + ConvNeXtV2-Base CNN)
in logit space and/or probability space, verifies Hard Safety Gates via verifier.py, computes
paired lesion-group bootstrap 95% CIs vs each individual expert, evaluates disagreement-guided
selective abstention (`|p_A - p_B|`), saves full ensemble predictions + report, and logs to ledger.jsonl.
"""

import argparse
import json
import os
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
from scipy.special import expit, logit as sp_logit
import torch

from .config import CLASS_ORDER, DANGER_INDICES, LOWER_RISK_CLASSES
from .losses import fused_suspicious_logit
from .metrics_and_calibration import (
    CLIP_EPS,
    clip_prob,
    evaluate_predictions_df,
    global_spec_at_sens,
    safe_auc,
    v5_selection_key,
)
from .verifier import (
    V56_LOCO_VIDIR_CONVNEXT_BASELINE,
    append_ledger_entry,
    evaluate_with_hard_gates,
    sha256_file,
)


def blend_predictions_df(
    df_a: pd.DataFrame,
    df_b: pd.DataFrame,
    weight_a: float = 0.55,
    aux_alpha: float = 0.50,
    fusion_mode: str = "logit",
) -> pd.DataFrame:
    """
    Aligns two prediction DataFrames by isic_id and blends predictions in FP32.
    - fusion_mode="logit": blends binary + 8-class logits linearly in log-odds space.
    - fusion_mode="prob": blends calibrated/raw probabilities linearly (`wa*p_A + wb*p_B`),
      preventing a single overconfident false-negative logit from vetoing the orthogonal expert.
    Also blends `z_primary`/`p_primary` and `z_secondary`/`p_secondary` when present in both inputs
    and exports `p_expert_a`, `p_expert_b`, and `expert_disagreement = |p_A - p_B|`.
    """
    wa = float(weight_a)
    wb = 1.0 - wa
    a = df_a.sort_values("isic_id").reset_index(drop=True)
    b = df_b.sort_values("isic_id").reset_index(drop=True)
    assert len(a) == len(b) and (a["isic_id"].astype(str).to_numpy() == b["isic_id"].astype(str).to_numpy()).all(), (
        "Prediction CSVs do not share identical aligned isic_id sets!"
    )

    out = a.copy()
    p_a_fus = a["p_fused"].to_numpy(dtype=np.float64) if "p_fused" in a.columns else expit(a["z_binary"].to_numpy(dtype=np.float64))
    p_b_fus = b["p_fused"].to_numpy(dtype=np.float64) if "p_fused" in b.columns else expit(b["z_binary"].to_numpy(dtype=np.float64))

    if fusion_mode == "logit":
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
        p_bin = expit(z_bin)
        p_fus = expit(z_fus)
    elif fusion_mode == "prob":
        p_bin_a = a["p_binary"].to_numpy(dtype=np.float64) if "p_binary" in a.columns else expit(a["z_binary"].to_numpy(dtype=np.float64))
        p_bin_b = b["p_binary"].to_numpy(dtype=np.float64) if "p_binary" in b.columns else expit(b["z_binary"].to_numpy(dtype=np.float64))
        p_bin = clip_prob(wa * p_bin_a + wb * p_bin_b)
        z_bin = sp_logit(p_bin)

        if all(f"p_class_{c}" in a.columns and f"p_class_{c}" in b.columns for c in CLASS_ORDER):
            q_a = np.stack([a[f"p_class_{c}"].to_numpy(dtype=np.float64) for c in CLASS_ORDER], axis=1)
            q_b = np.stack([b[f"p_class_{c}"].to_numpy(dtype=np.float64) for c in CLASS_ORDER], axis=1)
        else:
            za_a = np.stack([a[f"z_class_{c}"].to_numpy(dtype=np.float64) for c in CLASS_ORDER], axis=1)
            za_b = np.stack([b[f"z_class_{c}"].to_numpy(dtype=np.float64) for c in CLASS_ORDER], axis=1)
            q_a = torch.softmax(torch.from_numpy(za_a), dim=1).numpy()
            q_b = torch.softmax(torch.from_numpy(za_b), dim=1).numpy()
        q_aux = wa * q_a + wb * q_b
        q_aux = np.clip(q_aux, CLIP_EPS, 1.0)
        q_aux = q_aux / q_aux.sum(axis=1, keepdims=True)
        z_aux = np.log(q_aux)

        p_fus = clip_prob(wa * p_a_fus + wb * p_b_fus)
        z_fus = sp_logit(p_fus)
    else:
        raise ValueError(f"Unknown fusion_mode: {fusion_mode}")

    out["z_binary"] = z_bin
    out["p_binary"] = p_bin
    out["s_aux"] = q_aux[:, list(DANGER_INDICES)].sum(axis=1)
    out["z_fused"] = z_fus
    out["p_fused"] = p_fus
    out["pred_class"] = np.argmax(q_aux, axis=1)
    for i, c in enumerate(CLASS_ORDER):
        out[f"z_class_{c}"] = z_aux[:, i]
        out[f"p_class_{c}"] = q_aux[:, i]

    # Fix V5.6 CSV artifact: properly blend primary/secondary TTA views when present in both CSVs
    for stem in ("primary", "secondary"):
        zc, pc = f"z_{stem}", f"p_{stem}"
        if zc in a.columns and zc in b.columns:
            if fusion_mode == "logit":
                zv = wa * a[zc].to_numpy(dtype=np.float64) + wb * b[zc].to_numpy(dtype=np.float64)
                out[zc] = zv
                out[pc] = expit(zv)
            else:
                pa_s = a[pc].to_numpy(dtype=np.float64) if pc in a.columns else expit(a[zc].to_numpy(dtype=np.float64))
                pb_s = b[pc].to_numpy(dtype=np.float64) if pc in b.columns else expit(b[zc].to_numpy(dtype=np.float64))
                pv = clip_prob(wa * pa_s + wb * pb_s)
                out[pc] = pv
                out[zc] = sp_logit(pv)

    out["p_expert_a"] = p_a_fus
    out["p_expert_b"] = p_b_fus
    z_a_fus = a["z_fused"].to_numpy(dtype=np.float64) if "z_fused" in a.columns else sp_logit(clip_prob(p_a_fus))
    z_b_fus = b["z_fused"].to_numpy(dtype=np.float64) if "z_fused" in b.columns else sp_logit(clip_prob(p_b_fus))
    out["z_expert_a"] = z_a_fus
    out["z_expert_b"] = z_b_fus
    out["expert_disagreement"] = np.abs(p_a_fus - p_b_fus)
    out["expert_logit_disagreement"] = np.abs(z_a_fus - z_b_fus)
    return out


def compute_disagreement_risk_coverage_curve(
    df: pd.DataFrame,
    prob_col: str = "p_fused",
    disagreement_col: str = "expert_logit_disagreement",
    coverages: Sequence[float] = (1.0, 0.95, 0.90, 0.85, 0.80, 0.70),
) -> List[Dict[str, float]]:
    """
    Selective abstention curve guided jointly by proximity to the 98%-sensitivity log-odds boundary
    and inter-architecture log-odds disagreement (`|z_A - z_B|`):
        uncertainty = (1.0 + 0.35 * |z_A - z_B|) / (1.0 + |z - z_thr|)
    Using logit-space disagreement localized around `z_thr` avoids abstaining on unanimously
    high-probability suspicious lesions (where `|p_A - p_B|` can be large far from `thr98`)
    while catching borderline lesions where ViT and CNN strongly disagree across the safety margin.
    """
    if disagreement_col in df.columns:
        z_dis = df[disagreement_col].to_numpy(dtype=np.float64)
    elif "z_expert_a" in df.columns and "z_expert_b" in df.columns:
        z_dis = np.abs(df["z_expert_a"].to_numpy(dtype=np.float64) - df["z_expert_b"].to_numpy(dtype=np.float64))
    elif "p_expert_a" in df.columns and "p_expert_b" in df.columns:
        za = sp_logit(clip_prob(df["p_expert_a"].to_numpy(dtype=np.float64)))
        zb = sp_logit(clip_prob(df["p_expert_b"].to_numpy(dtype=np.float64)))
        z_dis = np.abs(za - zb)
    elif "expert_disagreement" in df.columns:
        z_dis = df["expert_disagreement"].to_numpy(dtype=np.float64)
    else:
        return []
    y = df["target_suspicious"].to_numpy(dtype=np.int8)
    cls = df["class_v3"].to_numpy()
    p = clip_prob(df[prob_col].to_numpy(dtype=np.float64))
    z = sp_logit(p)
    _, thr98 = global_spec_at_sens(y, p, 0.98)
    z_thr = float(sp_logit(np.clip(thr98, CLIP_EPS, 1.0 - CLIP_EPS)))

    # Higher = more uncertain (abstain first): boundary proximity amplified by inter-backbone logit disagreement
    margin = np.abs(z - z_thr)
    uncertainty = (1.0 + 0.35 * np.maximum(z_dis, 0.0)) / (1.0 + margin)
    order = np.argsort(uncertainty)  # keep lowest uncertainty first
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
    p = argparse.ArgumentParser(description="ANDRY V5.7 Cross-Architecture Ensemble Evaluator (ViT + CNN)")
    p.add_argument("--pred-a", required=True, help="Expert A predictions CSV (e.g. ViT v57_lora)")
    p.add_argument("--pred-b", required=True, help="Expert B predictions CSV (e.g. CNN v57_convnext)")
    p.add_argument("--name-a", default="vit_lora")
    p.add_argument("--name-b", default="cnn_convnext")
    p.add_argument("--weights", default="0.35,0.40,0.45,0.50,0.55,0.60,0.65", help="Comma-separated weights for Expert A")
    p.add_argument("--fixed-weight-a", type=float, default=None, help="Optional single pre-frozen weight for lockbox eval")
    p.add_argument("--fusion-mode", default="both", choices=["logit", "prob", "both"],
                   help="Fusion space: logit, prob, or both (evaluates both and picks best by v5_selection_key)")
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
    elif args.split_tag == "loco_test_VIDIR":
        baseline = V56_LOCO_VIDIR_CONVNEXT_BASELINE

    w_list = [float(args.fixed_weight_a)] if args.fixed_weight_a is not None else [float(x) for x in args.weights.split(",")]
    modes = ["logit", "prob"] if args.fusion_mode == "both" else [args.fusion_mode]

    sweep: List[Dict[str, Any]] = []
    best_by_mode: Dict[str, Dict[str, Any]] = {}
    best_overall: Optional[Dict[str, Any]] = None

    for fmode in modes:
        print(f"\n--- Fusion mode: {fmode.upper()} ---")
        print(f"{'w_A':>6} | {'AUC':>7} | {'MEL':>7} | {'BCC':>7} | {'Sp95S':>6} | {'Sp98S':>6} | {'Brier':>7} | {'NLL':>7} | {'BCN/VID':>7}")
        print("-" * 82)
        mode_best = None
        for wa in [0.0] + w_list + [1.0]:
            bdf = blend_predictions_df(df_a, df_b, weight_a=wa, fusion_mode=fmode)
            m = evaluate_predictions_df(bdf, prob_col="p_fused", include_subgroups=True)
            rep = evaluate_with_hard_gates(bdf, prob_col="p_fused", logit_col="z_fused", baseline=baseline)
            ratio = rep["center_shortcut_diagnostics"].get("bcn_vidir_nv_median_ratio", float("nan"))
            print(
                f"{wa:6.2f} | {m['roc_auc']:7.5f} | {m['auc_MEL_vs_lower']:7.5f} | {m['auc_BCC_vs_lower']:7.5f} | "
                f"{m['spec95_simul']*100:5.2f}% | {m['spec98_simul']*100:5.2f}% | {m['brier']:7.5f} | {m['log_loss']:7.5f} | {ratio:6.2f}x"
            )
            if wa in w_list:
                entry = {"fusion_mode": fmode, "weight_a": wa, "raw_metrics": m, "verdict": rep["verdict"]}
                sweep.append(entry)
                k = v5_selection_key(m)
                cand = {"key": k, "fusion_mode": fmode, "weight_a": wa, "df": bdf, "rep": rep, "metrics": m}
                if mode_best is None or k > mode_best["key"]:
                    mode_best = cand
                if best_overall is None or k > best_overall["key"]:
                    best_overall = cand
        if mode_best is not None:
            best_by_mode[fmode] = {
                "weight_a": mode_best["weight_a"],
                "verdict": mode_best["rep"]["verdict"],
                "roc_auc": mode_best["metrics"]["roc_auc"],
                "auc_MEL_vs_lower": mode_best["metrics"]["auc_MEL_vs_lower"],
                "spec95_simul": mode_best["metrics"]["spec95_simul"],
                "spec98_simul": mode_best["metrics"]["spec98_simul"],
                "brier": mode_best["metrics"]["brier"],
                "log_loss": mode_best["metrics"]["log_loss"],
                "disagreement_risk_coverage_curve": compute_disagreement_risk_coverage_curve(mode_best["df"]),
            }

    assert best_overall is not None
    best_df = best_overall["df"]
    best_rep = best_overall["rep"]
    best_w = best_overall["weight_a"]
    best_fmode = best_overall["fusion_mode"]

    dis_curve = compute_disagreement_risk_coverage_curve(best_df)
    best_rep["disagreement_risk_coverage_curve"] = dis_curve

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
        "best_fusion_mode": best_fmode,
        "best_weight_a": best_w,
        "best_by_fusion_mode": best_by_mode,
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
            experiment_name=f"ensemble_{args.name_a}_plus_{args.name_b}_{best_fmode}_w{int(round(best_w*100))}",
            stage="stage3_vit_cnn_ensemble",
            split_tag=args.split_tag,
            verification_report=best_rep,
            extra={
                "fusion_mode": best_fmode,
                "weight_a": best_w,
                "logit_correlation": corr,
                "best_by_fusion_mode": {
                    k: {kk: vv for kk, vv in v.items() if kk != "disagreement_risk_coverage_curve"}
                    for k, v in best_by_mode.items()
                },
                "bootstrap_vs_a_mel": boot_vs_a["delta_auc_MEL"],
                "bootstrap_vs_b_mel": boot_vs_b["delta_auc_MEL"],
            },
        )
    print(f"\n[ENSEMBLE BEST mode={best_fmode} w_A={best_w:.2f} | Verdict={best_rep['verdict']}] saved -> {out_json}")
    print("Bootstrap vs Expert A (dMEL):", json.dumps(boot_vs_a["delta_auc_MEL"]))
    print("Bootstrap vs Expert B (dMEL):", json.dumps(boot_vs_b["delta_auc_MEL"]))


if __name__ == "__main__":
    main()
