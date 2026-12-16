#!/usr/bin/env python3
"""
ANDRY / SkinScanner V5 — Test 0 (Zero-Training Preprocessing, Color & TTA Benchmark on V3B).

Runs in ~5-10 minutes on a single T4/L4 GPU with ZERO training.
Evaluates the already-published frozen `V3B_SOURCE_FINAL_V1.pt` checkpoint under a
clean matrix of image-processing and TTA choices in strict FP32 head precision:
  1. squash_v3b + 1-view (exact V3B baseline verification)
  2. aspect_crop + 1-view (removes 4:3 -> 1:1 distortion)
  3. aspect_crop + safe_border_crop + 1-view
  4. aspect_crop + safe_border_crop + Shades-of-Gray (alpha=0.50) + 1-view
  5. aspect_crop + safe_border_crop + D4-4 TTA
  6. aspect_crop + safe_border_crop + D4-8 TTA
  7. aspect_crop + safe_border_crop + D4-4 + Multiscale Detail Zoom TTA
Comparing p_binary, s_dw (de-weighted aux), and fus50 across every configuration.
"""

import argparse
import json
import os
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd
from PIL import Image
from scipy.special import expit, logit as sp_logit
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from transformers import AutoModel

from .config import BASE_MODEL_ID, BASE_MODEL_REVISION, CLASS_ORDER, DANGER_INDICES, ImagePipelineConfig
from .image_pipeline import DermoscopicTransform
from .metrics_and_calibration import evaluate_predictions_df, clip_prob
from .train_v5 import DermoscopyDataset, resolve_image_paths


# Exact Stage-13 full ISIC2019 inverse-sqrt clipped aux class weights for V3B_SOURCE_FINAL_V1
V3B_FULL_ISIC_COUNTS = np.array([4522, 12875, 3323, 867, 2624, 239, 253, 628], dtype=np.float64)
_w = np.sqrt(V3B_FULL_ISIC_COUNTS.max() / V3B_FULL_ISIC_COUNTS)
V3B_AUX_WEIGHTS = np.clip(_w / _w.mean(), 0.50, 4.00)


class LegacyV3BSafetyHead(nn.Module):
    def __init__(self, dim: int = 1152, dropout: float = 0.25):
        super().__init__()
        self.binary = nn.Sequential(nn.LayerNorm(dim), nn.Dropout(dropout), nn.Linear(dim, 1))
        self.aux = nn.Sequential(nn.LayerNorm(dim), nn.Dropout(dropout), nn.Linear(dim, len(CLASS_ORDER)))

    def forward(self, x: torch.Tensor):
        return self.binary(x).squeeze(-1), self.aux(x)


def load_v3b_checkpoint(ckpt_path: str, device: torch.device):
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = AutoModel.from_pretrained(BASE_MODEL_ID, revision=BASE_MODEL_REVISION, dtype=torch.float16).to(device)
    vision = model.vision_model
    layers = vision.encoder.layers
    for layer in layers[-6:]:
        layer.float()

    # Load trainable encoder weights
    state = ckpt.get("trainable_model_state_dict") or ckpt.get("model_state_dict")
    cur = model.state_dict()
    cur.update(state)
    model.load_state_dict(cur, strict=False)
    vision.eval()

    head = LegacyV3BSafetyHead(dim=1152, dropout=0.25).to(device).float()
    head.load_state_dict(ckpt["head_state_dict"])
    head.eval()
    return vision, head


@torch.no_grad()
def eval_v3b_config(
    vision: nn.Module,
    head: nn.Module,
    df: pd.DataFrame,
    img_cfg: ImagePipelineConfig,
    tta_mode: str,
    device: torch.device,
    batch_size: int = 16,
    num_workers: int = 2,
) -> Dict:
    tf = DermoscopicTransform(img_cfg, is_train=False)
    ds = DermoscopyDataset(df, transform=tf, tta_mode=tta_mode)
    n_views = {"none": 1, "d4_4": 4, "d4_8": 8, "d4_4_multiscale": 6}[tta_mode]
    eff_bs = max(1, batch_size // max(1, min(n_views, 4)))
    loader = DataLoader(ds, batch_size=eff_bs, shuffle=False, num_workers=num_workers, pin_memory=(device.type == "cuda"))

    n = len(df)
    all_b = np.empty(n, dtype=np.float64)
    all_a = np.empty((n, len(CLASS_ORDER)), dtype=np.float64)

    for batch in loader:
        x = batch["pixel_values"].to(device, non_blocking=True)
        idx = batch["row_index"].numpy()
        B, V, C, H, W = x.shape
        x_flat = x.view(B * V, C, H, W)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=(device.type == "cuda")):
            out = vision(pixel_values=x_flat, return_dict=True)
            pooled = out.pooler_output
        # Strict FP32 head outside autocast
        b_log, a_log = head(pooled.float())
        all_b[idx] = b_log.float().view(B, V).mean(dim=1).cpu().numpy()
        all_a[idx] = a_log.float().view(B, V, len(CLASS_ORDER)).mean(dim=1).cpu().numpy()

    p_bin = expit(all_b)
    q_raw = torch.softmax(torch.from_numpy(all_a), dim=1).numpy()
    q_div = q_raw / V3B_AUX_WEIGHTS[None, :]
    q_dw = q_div / np.maximum(q_div.sum(axis=1, keepdims=True), 1e-12)
    s_dw = q_dw[:, list(DANGER_INDICES)].sum(axis=1)
    p_fus50 = expit(0.5 * sp_logit(clip_prob(p_bin)) + 0.5 * sp_logit(clip_prob(s_dw)))

    edf = df.reset_index(drop=True).copy()
    edf["y_class"] = edf["class_index"].astype(int)
    edf["pred_class"] = np.argmax(q_raw, axis=1)
    edf["p_binary"] = p_bin
    edf["s_dw"] = s_dw
    edf["p_fus50"] = p_fus50

    return {
        "p_binary": evaluate_predictions_df(edf, "p_binary", include_subgroups=False),
        "s_dw": evaluate_predictions_df(edf, "s_dw", include_subgroups=False),
        "p_fus50": evaluate_predictions_df(edf, "p_fus50", include_subgroups=False),
    }


def main():
    p = argparse.ArgumentParser(description="ANDRY V5 Test-0 Zero-Training Preprocessing & TTA Matrix on V3B")
    p.add_argument("--v3b-ckpt", required=True, help="Path to V3B_SOURCE_FINAL_V1.pt")
    p.add_argument("--manifest-csv", required=True, help="CSV with isic_id, class_v3, class_index, target_suspicious")
    p.add_argument("--images-dir", required=True)
    p.add_argument("--out-json", required=True)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--num-workers", type=int, default=2)
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    df = pd.read_csv(args.manifest_csv)
    if "class_index" not in df.columns:
        df["class_index"] = df["class_v3"].map({c: i for i, c in enumerate(CLASS_ORDER)}).astype(int)
    df = resolve_image_paths(df, args.images_dir)

    vision, head = load_v3b_checkpoint(args.v3b_ckpt, device)

    matrix = [
        ("01_v3b_squash_1view", ImagePipelineConfig(geometry_mode="squash_v3b", enable_border_crop=False, color_constancy_alpha=0.0), "none"),
        ("02_aspect_crop_1view", ImagePipelineConfig(geometry_mode="aspect_crop", enable_border_crop=False, color_constancy_alpha=0.0), "none"),
        ("03_aspect_crop_border_1view", ImagePipelineConfig(geometry_mode="aspect_crop", enable_border_crop=True, color_constancy_alpha=0.0), "none"),
        ("04_aspect_border_sog05_1view", ImagePipelineConfig(geometry_mode="aspect_crop", enable_border_crop=True, color_constancy_alpha=0.50), "none"),
        ("05_aspect_border_d4_4", ImagePipelineConfig(geometry_mode="aspect_crop", enable_border_crop=True, color_constancy_alpha=0.0), "d4_4"),
        ("06_aspect_border_d4_8", ImagePipelineConfig(geometry_mode="aspect_crop", enable_border_crop=True, color_constancy_alpha=0.0), "d4_8"),
        ("07_aspect_border_d4_multiscale", ImagePipelineConfig(geometry_mode="aspect_crop", enable_border_crop=True, color_constancy_alpha=0.0), "d4_4_multiscale"),
    ]

    results = {}
    print(f"\n{'Config':<32} | {'Bin AUC':>8} {'Bin MEL':>8} | {'s_dw AUC':>8} {'s_dw MEL':>8} | {'Fus50 AUC':>9} {'Fus50 MEL':>9}")
    print("-" * 102)
    for name, icfg, tta in matrix:
        res = eval_v3b_config(vision, head, df, icfg, tta, device, args.batch_size, args.num_workers)
        results[name] = res
        b, s, f = res["p_binary"], res["s_dw"], res["p_fus50"]
        print(
            f"{name:<32} | {b['roc_auc']:8.5f} {b['auc_MEL_vs_lower']:8.5f} | "
            f"{s['roc_auc']:8.5f} {s['auc_MEL_vs_lower']:8.5f} | "
            f"{f['roc_auc']:9.5f} {f['auc_MEL_vs_lower']:9.5f}"
        )

    os.makedirs(os.path.dirname(args.out_json) or ".", exist_ok=True)
    with open(args.out_json, "w", encoding="utf-8") as fp:
        json.dump(results, fp, indent=2)
    print(f"\nSaved Test-0 matrix to {args.out_json}")


if __name__ == "__main__":
    main()
