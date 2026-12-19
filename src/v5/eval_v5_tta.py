#!/usr/bin/env python3
"""
ANDRY / SkinScanner V5 — Single-Pass 10-View Zero-Training TTA Matrix Evaluator.

Research only. Not clinically validated. Not a medical device.

Runs ONE forward pass over `d4_8_ms8020` (8 full D4 symmetries + 2 center 0.78x zoom
views = 10 views/image) on any trained ANDRYV5Model checkpoint (`best_v5_model.pt`),
then evaluates all 6 deterministic TTA weighting policies at zero extra GPU cost:
  1. none            ([0])
  2. d4_4            ([0..3], 0.25 each)
  3. d4_8            ([0..7], 0.125 each)
  4. d4_4_multiscale ([0..3, 8, 9], 1/6 each)
  5. d4_4_ms8020     ([0..3] x 0.20 + [8, 9] x 0.10 -> 80/20 global/zoom)
  6. d4_8_ms8020     ([0..7] x 0.10 + [8, 9] x 0.10 -> 80/20 global/zoom)
"""

import argparse
import json
import os
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.special import expit
import torch
from torch.utils.data import DataLoader
from transformers import AutoModel

from .config import CLASS_ORDER, DANGER_INDICES, ImagePipelineConfig, LossConfig, ModelConfig
from .image_pipeline import DermoscopicTransform, get_tta_view_weights
from .losses import fused_suspicious_logit
from .metrics_and_calibration import v5_selection_key
from .model import build_v5_model
from .train_v5 import (
    DermoscopyDataset,
    detect_precision,
    load_split_frames,
    resolve_image_paths,
    save_atomic_json,
)
from .verifier import (
    evaluate_with_hard_gates,
    sha256_file,
    verify_split_disjointness,
)


TTA_VIEW_INDICES: Dict[str, List[int]] = {
    "none": [0],
    "d4_4": [0, 1, 2, 3],
    "d4_8": list(range(8)),
    "d4_4_multiscale": [0, 1, 2, 3, 8, 9],
    "d4_4_ms8020": [0, 1, 2, 3, 8, 9],
    "d4_8_ms8020": list(range(10)),
    "d4_4_roi8020": [0, 1, 2, 3, 8, 9],
    "d4_8_roi8020": list(range(10)),
}


def _build_pred_df_from_view_logits(
    val_df: pd.DataFrame,
    all_bin_10: np.ndarray,
    all_aux_10: np.ndarray,
    tta_mode: str,
    aux_alpha: float,
) -> pd.DataFrame:
    indices = TTA_VIEW_INDICES[tta_mode]
    weights = np.asarray(get_tta_view_weights(tta_mode), dtype=np.float64)
    assert len(indices) == len(weights), f"Index/weight mismatch for {tta_mode}"
    weights = weights / weights.sum()

    b_agg = np.tensordot(all_bin_10[:, indices], weights, axes=([1], [0]))  # (N,)
    a_agg = np.tensordot(all_aux_10[:, indices, :], weights, axes=([1], [0]))  # (N, 8)

    a_t = torch.from_numpy(a_agg)
    b_t = torch.from_numpy(b_agg)
    q_aux = torch.softmax(a_t, dim=1).numpy()
    p_bin = expit(b_agg)
    s_aux = q_aux[:, list(DANGER_INDICES)].sum(axis=1)
    z_fused = fused_suspicious_logit(b_t, a_t, aux_alpha=aux_alpha).numpy()
    p_fused = expit(z_fused)
    pred_cls = np.argmax(q_aux, axis=1)

    pred_df = val_df.reset_index(drop=True).copy()
    pred_df["y_class"] = pred_df["class_index"].astype(int)
    pred_df["z_binary"] = b_agg
    pred_df["p_binary"] = p_bin
    pred_df["s_aux"] = s_aux
    pred_df["z_fused"] = z_fused
    pred_df["p_fused"] = p_fused
    pred_df["pred_class"] = pred_cls
    for i, c in enumerate(CLASS_ORDER):
        pred_df[f"p_class_{c}"] = q_aux[:, i]
        pred_df[f"z_class_{c}"] = a_agg[:, i]
    return pred_df


@torch.no_grad()
def run_tta_matrix(
    ckpt_path: str,
    splits_csv: str,
    splits_npz: str,
    images_dir: str,
    out_dir: str,
    mode: str = "ablation",
    fold: int = 1,
    loco_center: str = "VIDIR",
    batch_size: int = 8,
    num_workers: int = 4,
    precision: str = "auto",
    prebaked_cache: bool = False,
    baseline_json: Optional[str] = None,
    secondary_view: str = "auto",
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    autocast_dtype, _ = detect_precision(precision, device)
    use_amp = device.type == "cuda" and autocast_dtype in (torch.float16, torch.bfloat16)

    ckpt_sha = sha256_file(ckpt_path)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    raw_cfg = ckpt["config"]
    img_cfg = ImagePipelineConfig(**raw_cfg["image"])
    mdl_cfg = ModelConfig(**raw_cfg["model"])
    loss_cfg = LossConfig(**raw_cfg["loss"])

    if prebaked_cache:
        rep_path = os.path.join(os.path.dirname(os.path.abspath(images_dir)), "fast_dataset_report.json")
        if os.path.isfile(rep_path):
            with open(rep_path, "r", encoding="utf-8") as rf:
                rep = json.load(rf)
            assert bool(rep.get("prebaked_border_crop", False)) == bool(img_cfg.enable_border_crop), (
                f"Prebaked cache border_crop mismatch: cache={rep.get('prebaked_border_crop')} "
                f"vs cfg={img_cfg.enable_border_crop}"
            )
            assert abs(float(rep.get("prebaked_color_constancy_alpha", 0.0)) - float(img_cfg.color_constancy_alpha)) < 1e-6, (
                f"Prebaked cache cc_alpha mismatch: cache={rep.get('prebaked_color_constancy_alpha')} "
                f"vs cfg={img_cfg.color_constancy_alpha}"
            )

    train_df, val_df, split_tag = load_split_frames(
        splits_csv, splits_npz, mode=mode, fold=fold, loco_center=loco_center
    )
    assert val_df is not None, "TTA evaluation requires a validation/test split (ablation, fold, or loco)."
    val_df = resolve_image_paths(val_df, images_dir)
    integrity = verify_split_disjointness(train_df, val_df)

    model = build_v5_model(mdl_cfg, autocast_dtype=autocast_dtype, device=device)
    model.load_trainable_state_dict(ckpt["trainable_state_dict"])
    model.set_eval_mode()

    use_roi = (
        secondary_view == "guided_roi"
        or (secondary_view == "auto" and ("roi" in img_cfg.eval_tta_mode or img_cfg.roi_train_prob > 0.0))
    )
    pass_mode = "d4_8_roi8020" if use_roi else "d4_8_ms8020"

    tf = DermoscopicTransform(img_cfg, is_train=False, skip_base_preprocess=prebaked_cache)
    ds = DermoscopyDataset(val_df, transform=tf, tta_mode=pass_mode)
    loader_kwargs: Dict[str, Any] = {
        "batch_size": max(1, int(batch_size)),
        "shuffle": False,
        "num_workers": num_workers,
        "pin_memory": (device.type == "cuda"),
    }
    if num_workers > 0:
        loader_kwargs["prefetch_factor"] = 2
    loader = DataLoader(ds, **loader_kwargs)

    n = len(val_df)
    all_bin_10 = np.empty((n, 10), dtype=np.float64)
    all_aux_10 = np.empty((n, 10, len(CLASS_ORDER)), dtype=np.float64)

    done = 0
    for step, batch in enumerate(loader, start=1):
        x = batch["pixel_values"].to(device, non_blocking=True)  # (B, 10, 3, 448, 448)
        row_idx = batch["row_index"].numpy()
        B, V, C, H, W = x.shape
        x_flat = x.view(B * V, C, H, W)
        with torch.autocast(device_type=device.type, dtype=autocast_dtype, enabled=use_amp):
            out = model(x_flat)
        all_bin_10[row_idx] = out["binary_logit"].float().view(B, V).cpu().numpy()
        all_aux_10[row_idx] = out["aux_logits"].float().view(B, V, len(CLASS_ORDER)).cpu().numpy()
        done += B
        if step == 1 or step % 100 == 0 or done == n:
            el = time.perf_counter() - t0
            print(f"[TTA 10-view pass ({pass_mode})] {done:5d}/{n} imgs ({done*10} views) | {done/max(el, 1e-3):.1f} img/s", flush=True)

    # First evaluate d4_4 as default reference baseline unless external --baseline-json is given
    external_baseline = None
    if baseline_json and os.path.isfile(baseline_json):
        with open(baseline_json, "r", encoding="utf-8") as bf:
            raw_b = json.load(bf)
        external_baseline = raw_b.get("raw_metrics", raw_b)

    pred_dfs: Dict[str, pd.DataFrame] = {}
    if use_roi:
        modes_order = ["none", "d4_4", "d4_8", "d4_4_roi8020", "d4_8_roi8020"]
    else:
        modes_order = ["none", "d4_4", "d4_8", "d4_4_multiscale", "d4_4_ms8020", "d4_8_ms8020"]
    for tmode in modes_order:
        pred_dfs[tmode] = _build_pred_df_from_view_logits(
            val_df, all_bin_10, all_aux_10, tmode, aux_alpha=loss_cfg.inference_aux_fusion_alpha
        )

    if external_baseline is None:
        d4_rep = evaluate_with_hard_gates(
            pred_df=pred_dfs["d4_4"],
            prob_col="p_fused",
            logit_col="z_fused",
            split_integrity=integrity,
        )
        ref_baseline = d4_rep["raw_metrics"]
    else:
        ref_baseline = external_baseline

    reports: Dict[str, Dict[str, Any]] = {}
    summary_rows: List[Dict[str, Any]] = []
    best_mode = None
    best_key = None

    print("\n" + "=" * 96)
    print(f"{'Mode':<18} | {'AUC':>7} | {'MEL':>7} | {'BCC':>7} | {'Sp95S':>6} | {'Sp98S':>6} | {'Brier':>7} | {'NLL':>7} | {'BCN/VID':>7}")
    print("-" * 96)

    for tmode in modes_order:
        rep = evaluate_with_hard_gates(
            pred_df=pred_dfs[tmode],
            prob_col="p_fused",
            logit_col="z_fused",
            baseline=ref_baseline,
            split_integrity=integrity,
        )
        reports[tmode] = rep
        rm = rep["raw_metrics"]
        sc = rep["center_shortcut_diagnostics"]
        ratio = sc.get("bcn_vidir_nv_median_ratio", float("nan"))
        row = {
            "tta_mode": tmode,
            "n_views": len(TTA_VIEW_INDICES[tmode]),
            "roc_auc": rm["roc_auc"],
            "auc_MEL_vs_lower": rm["auc_MEL_vs_lower"],
            "auc_BCC_vs_lower": rm["auc_BCC_vs_lower"],
            "spec95_simul": rm["spec95_simul"],
            "spec98_simul": rm["spec98_simul"],
            "brier": rm["brier"],
            "log_loss": rm["log_loss"],
            "ece_15_bins": rm["ece_15_bins"],
            "cal_brier": rep["calibrated_metrics"]["brier"],
            "cal_nll": rep["calibrated_metrics"]["log_loss"],
            "bcn_vidir_nv_ratio": ratio,
            "verdict_vs_ref": rep["verdict"],
        }
        summary_rows.append(row)
        print(
            f"{tmode:<18} | {rm['roc_auc']:7.5f} | {rm['auc_MEL_vs_lower']:7.5f} | "
            f"{rm['auc_BCC_vs_lower']:7.5f} | {rm['spec95_simul']*100:5.2f}% | "
            f"{rm['spec98_simul']*100:5.2f}% | {rm['brier']:7.5f} | {rm['log_loss']:7.5f} | {ratio:6.2f}x"
        )
        key = v5_selection_key(rm)
        if best_key is None or key > best_key:
            best_key = key
            best_mode = tmode

    print("=" * 96)
    assert best_mode is not None
    print(f"[BEST TTA POLICY ON {split_tag}] -> {best_mode} (verdict vs baseline: {reports[best_mode]['verdict']})")

    os.makedirs(out_dir, exist_ok=True)
    best_pred_path = os.path.join(out_dir, "best_tta_val_predictions.csv")
    best_ver_path = os.path.join(out_dir, "best_tta_verification_report.json")
    matrix_path = os.path.join(out_dir, "tta_matrix_report.json")

    pred_dfs[best_mode].to_csv(best_pred_path, index=False)
    save_atomic_json(reports[best_mode], best_ver_path)

    matrix_report = {
        "research_only": True,
        "clinical_validation_claim": False,
        "checkpoint": os.path.abspath(ckpt_path),
        "checkpoint_sha256": ckpt_sha,
        "split_tag": split_tag,
        "n_eval": int(n),
        "best_tta_mode": best_mode,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "summary_table": summary_rows,
        "reports_by_mode": reports,
    }
    save_atomic_json(matrix_report, matrix_path)
    print(f"Saved TTA matrix report: {matrix_path}")
    return matrix_report


def parse_args():
    p = argparse.ArgumentParser(description="ANDRY V5 Single-Pass 10-View TTA Matrix Evaluator")
    p.add_argument("--ckpt", required=True, help="Path to trained Stage-1 best_v5_model.pt")
    p.add_argument("--splits-csv", required=True)
    p.add_argument("--splits-npz", required=True)
    p.add_argument("--images-dir", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--mode", default="ablation", choices=["ablation", "fold", "loco"])
    p.add_argument("--fold", type=int, default=1)
    p.add_argument("--loco-center", default="VIDIR", choices=["BCN", "VIDIR", "MSK"])
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--precision", default="auto", choices=["auto", "bf16", "fp16", "fp32"])
    p.add_argument("--prebaked-cache", action="store_true")
    p.add_argument("--baseline-json", default=None, help="Optional verification_report.json to compare against")
    p.add_argument("--secondary-view", default="auto", choices=["auto", "center_zoom", "guided_roi"])
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_tta_matrix(
        ckpt_path=args.ckpt,
        splits_csv=args.splits_csv,
        splits_npz=args.splits_npz,
        images_dir=args.images_dir,
        out_dir=args.out_dir,
        mode=args.mode,
        fold=args.fold,
        loco_center=args.loco_center,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        precision=args.precision,
        prebaked_cache=args.prebaked_cache,
        baseline_json=args.baseline_json,
        secondary_view=args.secondary_view,
    )
