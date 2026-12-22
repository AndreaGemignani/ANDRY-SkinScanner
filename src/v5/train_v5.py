#!/usr/bin/env python3
"""
ANDRY / SkinScanner V5 — Dermoscopy-Only Resume-Safe Trainer (Kaggle 2xT4 & Colab L4/A100).

Research only. Not clinically validated. Not a medical device.
Enforces strict domain separation: ISIC2019 dermoscopy ONLY (PAD=0, ISIC2018_val=0).

Supports:
  - Single-GPU (Colab L4/A100 with native bf16; T4 with fp16 + GradScaler)
  - Multi-GPU DDP via `torchrun --nproc_per_node=2 -m src.v5.train_v5 ...` (Kaggle 2xT4)
  - Modes: `ablation` (train f1-3, val f4, f5 locked), `fold` (outer fold K), `loco` (BCN/VIDIR/MSK), `final_source`
  - Atomic epoch-boundary resume checkpoints + lightweight ModelEMA + D4 TTA evaluation
"""

import argparse
import hashlib
import json
import math
import os
import random
import shutil
import time
from datetime import timedelta
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from PIL import Image
from scipy.special import expit

import torch
import torch.distributed as dist
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import Dataset, DataLoader, DistributedSampler, WeightedRandomSampler

from .config import (
    CENTER_TO_INDEX,
    CLASS_ORDER,
    CONVNEXTV2_MODEL_ID,
    CONVNEXTV2_MODEL_REVISION,
    DANGER_INDICES,
    SUBDOMAIN_ORDER,
    SUBDOMAIN_TO_INDEX,
    ImagePipelineConfig,
    LossConfig,
    ModelConfig,
    TrainConfig,
    V5ExperimentConfig,
)
from .image_pipeline import DermoscopicTransform, aspect_preserving_square, get_tta_view_weights
from .losses import (
    ANDRYV5Loss,
    compute_center_prior_deltas,
    compute_class_priors,
    confirm_flag_from_meta,
    fused_suspicious_logit,
    subdomain_name_from_meta,
)
from .metrics_and_calibration import evaluate_predictions_df, v5_selection_key
from .model import ANDRYV5Model, ModelEMA, build_v5_model, build_v5_optimizer_param_groups
from .verifier import (
    V56_LOCO_VIDIR_CONVNEXT_BASELINE,
    append_ledger_entry,
    evaluate_with_hard_gates,
    export_visual_audit_panel,
    select_visual_audit_cases,
    verify_split_disjointness,
)


def get_preset_config(preset: str) -> V5ExperimentConfig:
    cfg = V5ExperimentConfig(experiment_name=preset)
    if preset == "v5_flagship_ccla":
        # HIGHEST-IMPACT V5 FLAGSHIP STAGE-1 CONFIGURATION:
        # 1. Unfreezes vision.head (15.24M) + post_layernorm + last 6 blocks + GatedSpatialAttentionPool (2304-d)
        # 2. Clean dermoscopic geometry (border crop + aspect_crop + D4) + adaptive Shades-of-Gray (alpha=0.50)
        # 3. Center-Conditional Logit Adjustment (site_prior_tau=0.75) + Within-Center MEL Ranking
        #    -> mathematically cancels BCN 55.1% vs VIDIR 19.5% center-prevalence shortcut!
        # 4. Hard-pair focus on MEL vs BKL/DF (weight=1.35) + strict FP32 head + LLRD + EMA + D4 TTA
        cfg.image.geometry_mode = "aspect_crop"
        cfg.image.enable_border_crop = True
        cfg.image.color_constancy_alpha = 0.50
        cfg.image.eval_tta_mode = "d4_4"
        cfg.model.last_n_blocks = 6
        cfg.model.unfreeze_vision_pooler = True
        cfg.model.pool_mode = "map_gated_spatial"
        cfg.loss.use_logit_adjustment = True
        cfg.loss.logit_adjust_tau = 0.50
        cfg.loss.site_prior_tau = 0.75
        cfg.loss.mel_rank_weight = 0.20
        cfg.loss.mel_bkl_pair_weight = 1.35
        cfg.loss.within_center_mel_rank = True
        cfg.loss.within_center_rank_mix = 0.75
        return cfg
    if preset == "v5_flagship_ccla_lora":
        # Same flagship configuration + rank-8 LoRA across frozen prefix blocks (best on Colab A100/L4)
        cfg = get_preset_config("v5_flagship_ccla")
        cfg.experiment_name = preset
        cfg.model.lora_rank = 8
        cfg.model.lora_alpha = 16.0
        cfg.model.gradient_checkpointing = True
        return cfg
    if preset == "v5_physics_circle_only":
        # Pure optical-standardization ablation on top of 7B LoRA:
        # tight optical diaphragm crop + BCN-format standardization (native circles untouched, others -> inscribed circle) + guided ROI 2nd opinion at inference only
        cfg = get_preset_config("v5_flagship_ccla_lora")
        cfg.experiment_name = preset
        cfg.image.enable_tight_optical_fov = True
        cfg.image.enable_canonical_circle_mask = True
        cfg.image.canonical_circle_inner_r = 0.985
        cfg.image.canonical_circle_outer_r = 1.0
        cfg.image.roi_train_prob = 0.0  # ROI only as inference-time 2nd opinion (d4_4_roi8020)
        cfg.image.eval_tta_mode = "d4_4_roi8020"
        cfg.train.epochs = 5
        return cfg
    if preset == "v5_physics_lora":
        # V5.5 FULL PHYSICS VIT FLAGSHIP (MedSigLIP-448 + LoRA rank-8):
        # 1) Tight optical diaphragm crop (fixes BCN >60% black frames) + Canonical Soft Circular Mask (0% BCN border bias)
        # 2) Guided Lesion ROI secondary opinion (20% train multi-scale + d4_4_roi8020 / d4_8_roi8020 eval)
        # 3) Parallel 4-channel Beer-Lambert Chromophore & Micro-Texture CNN Branch (Melanin, Hemoglobin, Blue-White, DoG)
        # 4) CCLA + Within-Center MEL vs BKL Ranking + strict FP32 head + ModelEMA
        cfg = get_preset_config("v5_physics_circle_only")
        cfg.experiment_name = preset
        cfg.model.enable_chromophore_branch = True
        cfg.model.chromophore_dim = 256
        cfg.model.chromophore_input_size = 224
        cfg.model.chromophore_inner_r = 0.97
        cfg.model.chromophore_init_gate = 0.25
        cfg.train.epochs = 5
        return cfg
    if preset == "v5_physics_convnext":
        # V5.5 CONTINUOUS CNN EXPERT (ConvNeXtV2-Base-22k-384 at 448x448, ZERO 14x14 ViT patch cuts!):
        # Identical V5.5 Optical Circle + Guided ROI + 4-channel Physical Chromophore Branch + CCLA,
        # designed for both standalone evaluation and ViT + CNN cross-architecture ensemble.
        cfg = get_preset_config("v5_physics_lora")
        cfg.experiment_name = preset
        cfg.model.backbone_family = "convnextv2"
        cfg.model.base_model_id = CONVNEXTV2_MODEL_ID
        cfg.model.base_model_revision = CONVNEXTV2_MODEL_REVISION
        cfg.model.lora_rank = 0
        cfg.model.convnext_unfreeze_stages = 4
        cfg.model.gradient_checkpointing = True
        cfg.train.vision_top_lr = 1e-4
        cfg.train.pooler_lr = 2e-4
        cfg.train.head_lr = 3e-4
        cfg.train.chromophore_lr = 3e-4
        cfg.train.llrd_decay = 0.75
        cfg.train.epochs = 6
        return cfg
    if preset == "v56_clean_lora":
        # V5.6 CLEAN PHYSICS VIT (MedSigLIP-448 LoRA rank-8):
        # Keeps tight_optical_fov (fixes dead black BCN small circles) + 4ch Beer-Lambert Chromophore
        # & DoG branch over FULL square (inner_r=1.45 -> 0% corner clipping on BCN nails/acral!) +
        # inference-only ROI 2nd opinion (d4_4_roi8020) + 4-epoch cosine schedule + DDP-gathered MEL rank.
        # Disables artificial canonical circle mask (proven -0.08..-0.11 regression on BCN site=MISSING).
        cfg = get_preset_config("v5_flagship_ccla_lora")
        cfg.experiment_name = preset
        cfg.image.enable_tight_optical_fov = True
        cfg.image.enable_canonical_circle_mask = False
        cfg.image.roi_train_prob = 0.0
        cfg.image.eval_tta_mode = "d4_4_roi8020"
        cfg.model.enable_chromophore_branch = True
        cfg.model.chromophore_dim = 256
        cfg.model.chromophore_input_size = 224
        cfg.model.chromophore_inner_r = 1.45  # > sqrt(2): full square; bright_tissue still excludes black BCN rims
        cfg.model.chromophore_init_gate = 0.25
        cfg.train.epochs = 4
        return cfg
    if preset == "v56_clean_convnext":
        # V5.6 CLEAN CONTINUOUS CNN (ConvNeXtV2-Base-22k-384 at 448x448, ZERO 14x14 ViT patch cuts):
        # Removes artificial circle mask that cost -0.105 on BCN site=MISSING (nails/acral) in Run 2,
        # while keeping tight_optical_fov, full-square 4ch Chromophore branch, inference-only ROI 2nd
        # opinion, 4-epoch cosine schedule (avoids Ep 5-6 overfitting), and DDP-gathered MEL ranking.
        cfg = get_preset_config("v56_clean_lora")
        cfg.experiment_name = preset
        cfg.model.backbone_family = "convnextv2"
        cfg.model.base_model_id = CONVNEXTV2_MODEL_ID
        cfg.model.base_model_revision = CONVNEXTV2_MODEL_REVISION
        cfg.model.lora_rank = 0
        cfg.model.convnext_unfreeze_stages = 4
        cfg.model.gradient_checkpointing = True
        cfg.train.vision_top_lr = 1e-4
        cfg.train.pooler_lr = 2e-4
        cfg.train.head_lr = 3e-4
        cfg.train.chromophore_lr = 3e-4
        cfg.train.llrd_decay = 0.75
        cfg.train.epochs = 4
        return cfg
    if preset == "v57_lora":
        # V5.7 OOD-HARDENED VIT (MedSigLIP-448 LoRA rank-8):
        # Grounded in V5.6 Run 2 mechanistic audit:
        # 1) Sub-domain CCLA (center x histo vs non-histo, clip=1.15) fixes VIDIR_HISTO upward logit bias
        #    and focuses within-center MEL ranking 3x more on biopsied NV/BKL vs MoleMax serial NV.
        # 2) Training-only synthetic dermoscopic artifacts (rulers, soft corners, hairs) + stronger
        #    physical illuminant jitter break ViT ruler fixation and improve OOD MEL_vs_BKL transfer.
        # 3) Soft border attention penalty (0.05) discourages perimeter/corner attention sinks.
        cfg = get_preset_config("v56_clean_lora")
        cfg.experiment_name = preset
        cfg.image.enable_artifact_aug = True
        cfg.image.artifact_ruler_p = 0.30
        cfg.image.artifact_corner_vignette_p = 0.25
        cfg.image.artifact_hair_p = 0.20
        cfg.image.illuminant_jitter_p = 0.70
        cfg.image.illuminant_channel_gain_delta = 0.05
        cfg.image.illuminant_gamma_delta = 0.09
        cfg.image.illuminant_contrast_delta = 0.09
        cfg.loss.use_subdomain_ccla = True
        cfg.loss.subdomain_delta_clip = 1.15
        cfg.loss.histo_neg_rank_weight = 1.50
        cfg.loss.serial_neg_rank_weight = 0.50
        cfg.loss.border_attn_penalty_weight = 0.05
        cfg.train.epochs = 4
        return cfg
    if preset == "v57_convnext":
        # V5.7 OOD-HARDENED CONTINUOUS CNN (ConvNeXtV2-Base-22k-384 at 448x448):
        # Directly addresses V5.6 ConvNeXtV2 Ep 2->4 overfitting (LOCO MEL 0.8809->0.8534),
        # 4-corner attention sinks, and MoleMax sub-domain confounding:
        # 1) Freeze embeddings + stage 0 (`convnext_unfreeze_stages=3`) + DropPath 0.25 + lower LRs
        #    (vision_top=5e-5, llrd=0.70, wd=0.08, head_dropout=0.30) to prevent hospital overfitting.
        # 2) Stronger physical illuminant/contrast jitter + synthetic ruler/corner/hair immunization.
        # 3) Sub-domain CCLA + 3x histopathology-weighted within-center MEL rank + border attn penalty.
        cfg = get_preset_config("v57_lora")
        cfg.experiment_name = preset
        cfg.model.backbone_family = "convnextv2"
        cfg.model.base_model_id = CONVNEXTV2_MODEL_ID
        cfg.model.base_model_revision = CONVNEXTV2_MODEL_REVISION
        cfg.model.lora_rank = 0
        cfg.model.convnext_unfreeze_stages = 3
        cfg.model.convnext_drop_path_rate = 0.25
        cfg.model.head_dropout = 0.30
        cfg.model.gradient_checkpointing = True
        cfg.image.illuminant_jitter_p = 0.70
        cfg.image.illuminant_channel_gain_delta = 0.06
        cfg.image.illuminant_gamma_delta = 0.10
        cfg.image.illuminant_contrast_delta = 0.10
        cfg.train.vision_top_lr = 5e-5
        cfg.train.pooler_lr = 1e-4
        cfg.train.head_lr = 2e-4
        cfg.train.chromophore_lr = 2e-4
        cfg.train.llrd_decay = 0.70
        cfg.train.weight_decay_2d = 0.08
        cfg.train.epochs = 4
        return cfg
    if preset == "v57b_lora":
        # V5.7b SURGICAL REFINEMENT — VIT (MedSigLIP-448 LoRA rank-8):
        # Grounded in V5.7 full 6-stage audit (Fold 4 + LOCO VIDIR):
        # - Keeps all V5.7 wins: sub-domain CCLA (clip=1.15), 3x histo-weighted MEL rank, border attn penalty
        #   (b_attn 0.122 -> 0.006), ruler/corner immunization (eliminated ruler fixation).
        # - Fixes MEL_vs_BKL regression (Fold 4 0.8451 -> 0.8327): disables synthetic dark hairs (`hair_p=0.0`),
        #   softens contrast/gamma jitter (0.07/0.07, p=0.55) to preserve fine BKL/MEL micro-contrast
        #   (milia-like cysts, comedo openings), and raises hard-pair `mel_bkl_pair_weight` 1.35 -> 1.75.
        cfg = get_preset_config("v57_lora")
        cfg.experiment_name = preset
        cfg.image.artifact_ruler_p = 0.30
        cfg.image.artifact_corner_vignette_p = 0.25
        cfg.image.artifact_hair_p = 0.0
        cfg.image.illuminant_jitter_p = 0.55
        cfg.image.illuminant_channel_gain_delta = 0.04
        cfg.image.illuminant_gamma_delta = 0.07
        cfg.image.illuminant_contrast_delta = 0.07
        cfg.loss.mel_bkl_pair_weight = 1.75
        cfg.train.epochs = 4
        return cfg
    if preset == "v57b_convnext":
        # V5.7b SURGICAL REFINEMENT — CONTINUOUS CNN (ConvNeXtV2-Base-22k-384 at 448x448):
        # Grounded in V5.7 audit: V5.7 cured Ep 2->4 overfitting (b_attn 0.267 -> 0.027, Fold 4 HistoMEL +0.0098)
        # but over-constrained ConvNeXtV2 on LOCO VIDIR (`train_loss=0.770`, monotonic rising Ep 1->4,
        # LOCO MEL 0.8840 -> 0.8749). Middle-ground capacity & regularization:
        # - Unfreezes all 4 stages (`convnext_unfreeze_stages=4`) with LLRD=0.72 so stage_0 adapts gently.
        # - Balanced DropPath=0.15, head_dropout=0.25, wd=0.06, vision_top_lr=6e-5, 5 epochs.
        # - Inherits V5.7b hair_p=0.0, milder illuminant/contrast jitter, and `mel_bkl_pair_weight=1.75`.
        cfg = get_preset_config("v57b_lora")
        cfg.experiment_name = preset
        cfg.model.backbone_family = "convnextv2"
        cfg.model.base_model_id = CONVNEXTV2_MODEL_ID
        cfg.model.base_model_revision = CONVNEXTV2_MODEL_REVISION
        cfg.model.lora_rank = 0
        cfg.model.convnext_unfreeze_stages = 4
        cfg.model.convnext_drop_path_rate = 0.15
        cfg.model.head_dropout = 0.25
        cfg.model.gradient_checkpointing = True
        cfg.train.vision_top_lr = 6e-5
        cfg.train.pooler_lr = 1.2e-4
        cfg.train.head_lr = 2.5e-4
        cfg.train.chromophore_lr = 2.5e-4
        cfg.train.llrd_decay = 0.72
        cfg.train.weight_decay_2d = 0.06
        cfg.train.epochs = 5
        return cfg
    if preset == "v5_baseline_pooler":
        # Core V5 upgrade: unfreeze vision.head + gated spatial pool + LLRD + EMA + LogitAdj + MEL Rank + D4 + aspect_crop
        return cfg
    if preset == "v5_color_constancy":
        cfg.image.color_constancy_alpha = 0.50
        return cfg
    if preset == "v5_color_constancy_full":
        cfg.image.color_constancy_alpha = 1.00
        return cfg
    if preset == "v5_pad_edge_geo":
        cfg.image.geometry_mode = "aspect_pad_edge"
        return cfg
    if preset == "v5_squash_control":
        # Exact V3B geometry control (no border crop, squash resize) to isolate geometry impact
        cfg.image.geometry_mode = "squash_v3b"
        cfg.image.enable_border_crop = False
        return cfg
    if preset == "v5_center_balanced":
        cfg.train.center_balance_mode = "center_sqrt"
        cfg.loss.mel_bkl_pair_weight = 1.50
        return cfg
    if preset == "v5_lora_all27":
        cfg.model.lora_rank = 16
        cfg.model.lora_alpha = 32.0
        cfg.model.last_n_blocks = 6
        return cfg
    if preset == "v5_last8_pooler":
        cfg.model.last_n_blocks = 8
        cfg.model.gradient_checkpointing = True
        return cfg
    raise ValueError(f"Unknown preset: {preset}")


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def init_distributed() -> Tuple[bool, int, int, int]:
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        # 120-min collective timeout: rank 0 alone validates (10k imgs on LOCO ~15-25 min) while
        # other ranks wait at the barrier; default 10 min killed the LOCO run on Kaggle.
        init_kwargs = {"backend": backend, "timeout": timedelta(minutes=120)}
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
            import inspect
            if "device_id" in inspect.signature(dist.init_process_group).parameters:
                init_kwargs["device_id"] = torch.device(f"cuda:{local_rank}")
        dist.init_process_group(**init_kwargs)
        return True, rank, world_size, local_rank
    return False, 0, 1, 0


def detect_precision(req: str, device: torch.device) -> Tuple[torch.dtype, bool]:
    """Returns (autocast_dtype, use_grad_scaler)."""
    if device.type != "cuda":
        return torch.float32, False
    if req == "bf16":
        return torch.bfloat16, False
    if req == "fp16":
        return torch.float16, True
    if req == "fp32":
        return torch.float32, False
    # Auto: native bf16 on Ampere/Ada/Hopper (compute capability >= 8.0: A100, L4, 3090, 4090, 5090)
    major, _ = torch.cuda.get_device_capability(device)
    if major >= 8 and torch.cuda.is_bf16_supported():
        return torch.bfloat16, False
    return torch.float16, True


def resolve_image_paths(df: pd.DataFrame, images_dir: str) -> pd.DataFrame:
    """Maps each isic_id to its image file (.jpg, .jpeg, .png, or .webp) inside images_dir."""
    index: Dict[str, str] = {}
    for root, _, files in os.walk(images_dir):
        for fn in files:
            low = fn.lower()
            if low.endswith((".jpg", ".jpeg", ".png", ".webp")):
                stem = Path(fn).stem
                index[stem] = os.path.join(root, fn)
    paths = [index.get(str(i), "") for i in df["isic_id"].astype(str)]
    missing = [df.iloc[k]["isic_id"] for k, p in enumerate(paths) if not p]
    if missing:
        raise FileNotFoundError(f"{len(missing)} images missing in {images_dir}. First 5: {missing[:5]}")
    out = df.copy()
    out["local_path"] = paths
    return out


class DermoscopyDataset(Dataset):
    def __init__(self, df: pd.DataFrame, transform: DermoscopicTransform, tta_mode: Optional[str] = None):
        self.df = df.reset_index(drop=True)
        self.transform = transform
        self.tta_mode = tta_mode

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> Dict:
        row = self.df.iloc[idx]
        with Image.open(row["local_path"]) as im:
            im = im.convert("RGB")
            if self.tta_mode is not None:
                views = self.transform.build_tta_views(im, tta_mode=self.tta_mode)
                pixel_values = torch.stack(views, dim=0)  # (V, 3, H, W)
            else:
                pixel_values = self.transform(im)  # (3, H, W)

        c_name = str(row["center"]) if "center" in self.df.columns else ""
        c_idx = CENTER_TO_INDEX.get(c_name, -1)
        ct_raw = ""
        if "diagnosis_confirm_type" in self.df.columns:
            val_ct = row["diagnosis_confirm_type"]
            ct_raw = "" if pd.isna(val_ct) else str(val_ct)
        sd_idx = SUBDOMAIN_TO_INDEX.get(subdomain_name_from_meta(c_name, ct_raw), -1)
        c_flag = confirm_flag_from_meta(ct_raw)
        return {
            "pixel_values": pixel_values,
            "target_suspicious": torch.tensor(int(row["target_suspicious"]), dtype=torch.float32),
            "class_index": torch.tensor(int(row["class_index"]), dtype=torch.long),
            "center_index": torch.tensor(int(c_idx), dtype=torch.long),
            "subdomain_index": torch.tensor(int(sd_idx), dtype=torch.long),
            "confirm_flag": torch.tensor(int(c_flag), dtype=torch.long),
            "row_index": int(idx),
        }


def make_scheduler(optimizer, total_steps: int, warmup_fraction: float, final_mult: float):
    warmup_steps = max(1, int(round(total_steps * warmup_fraction)))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return max(1e-8, (step + 1) / float(warmup_steps))
        denom = max(1, total_steps - warmup_steps)
        progress = min(1.0, (step - warmup_steps) / float(denom))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return final_mult + (1.0 - final_mult) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)


def build_center_sample_weights(df: pd.DataFrame, mode: str) -> Optional[np.ndarray]:
    if mode == "none":
        return None
    # Joint (center, class_v3) inverse or inverse-sqrt weight to neutralize center-prevalence shortcut
    keys = (df["center"].astype(str) + "__" + df["class_v3"].astype(str)).to_numpy()
    uniq, counts = np.unique(keys, return_counts=True)
    cnt_map = dict(zip(uniq, counts))
    c_counts = np.array([cnt_map[k] for k in keys], dtype=np.float64)
    if mode == "center_sqrt":
        # Reweight only by center prevalence ratio (sqrt), keeping class ratios intact for logit adjustment
        cc_map = df["center"].value_counts().to_dict()
        # Balance P(suspicious | center) mildly via inverse sqrt of (center, target_suspicious) cell count
        cs_keys = (df["center"].astype(str) + "__" + df["target_suspicious"].astype(str)).to_numpy()
        u2, n2 = np.unique(cs_keys, return_counts=True)
        m2 = dict(zip(u2, n2))
        w = np.sqrt(max(n2) / np.array([m2[k] for k in cs_keys], dtype=np.float64))
        return w / w.mean()
    if mode == "center_equal":
        cs_keys = (df["center"].astype(str) + "__" + df["target_suspicious"].astype(str)).to_numpy()
        u2, n2 = np.unique(cs_keys, return_counts=True)
        m2 = dict(zip(u2, n2))
        w = 1.0 / np.array([m2[k] for k in cs_keys], dtype=np.float64)
        return w / w.mean()
    raise ValueError(f"Unknown center_balance_mode: {mode}")


def save_atomic_json(obj: Dict, path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)
    os.replace(tmp, path)


def save_atomic_torch(obj: Dict, path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(16 * 1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


@torch.no_grad()
def evaluate_model(
    model: ANDRYV5Model,
    val_df: pd.DataFrame,
    img_cfg: ImagePipelineConfig,
    loss_cfg: LossConfig,
    device: torch.device,
    autocast_dtype: torch.dtype,
    batch_size: int,
    num_workers: int,
    tta_mode: str = "none",
    skip_base_preprocess: bool = False,
) -> Tuple[Dict, pd.DataFrame]:
    model.set_eval_mode()
    tf = DermoscopicTransform(img_cfg, is_train=False, skip_base_preprocess=skip_base_preprocess)
    ds = DermoscopyDataset(val_df, transform=tf, tta_mode=tta_mode)
    view_weights = get_tta_view_weights(tta_mode)
    n_views = len(view_weights)
    w_t = torch.tensor(view_weights, dtype=torch.float32, device=device)
    w_t = w_t / torch.clamp(w_t.sum(), min=1e-8)
    # Reduce batch size for multi-view TTA to avoid VRAM spikes
    eff_bs = max(1, batch_size // max(1, min(n_views, 4)))
    loader = DataLoader(
        ds,
        batch_size=eff_bs,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
    )

    n = len(val_df)
    all_bin_logits = np.empty(n, dtype=np.float64)
    all_aux_logits = np.empty((n, len(CLASS_ORDER)), dtype=np.float64)
    has_secondary = tta_mode in ("d4_4_multiscale", "d4_4_ms8020", "d4_8_ms8020", "d4_4_roi8020", "d4_8_roi8020")
    all_pri_bin = np.empty(n, dtype=np.float64) if has_secondary else None
    all_pri_aux = np.empty((n, len(CLASS_ORDER)), dtype=np.float64) if has_secondary else None
    all_sec_bin = np.empty(n, dtype=np.float64) if has_secondary else None
    all_sec_aux = np.empty((n, len(CLASS_ORDER)), dtype=np.float64) if has_secondary else None

    use_amp = device.type == "cuda" and autocast_dtype in (torch.float16, torch.bfloat16)
    for batch in loader:
        x = batch["pixel_values"].to(device, non_blocking=True)  # (B, V, 3, H, W)
        row_idx = batch["row_index"].numpy()
        B, V, C, H, W = x.shape
        x_flat = x.view(B * V, C, H, W)

        with torch.autocast(device_type=device.type, dtype=autocast_dtype, enabled=use_amp):
            out = model(x_flat)

        b_views = out["binary_logit"].float().view(B, V)
        a_views = out["aux_logits"].float().view(B, V, len(CLASS_ORDER))
        # Weighted logit aggregation across TTA views in strict FP32
        b_log = (b_views * w_t.view(1, V)).sum(dim=1).cpu().numpy()
        a_log = (a_views * w_t.view(1, V, 1)).sum(dim=1).cpu().numpy()
        all_bin_logits[row_idx] = b_log
        all_aux_logits[row_idx] = a_log
        if has_secondary and V >= 3:
            all_pri_bin[row_idx] = b_views[:, :-2].mean(dim=1).cpu().numpy()
            all_pri_aux[row_idx] = a_views[:, :-2, :].mean(dim=1).cpu().numpy()
            all_sec_bin[row_idx] = b_views[:, -2:].mean(dim=1).cpu().numpy()
            all_sec_aux[row_idx] = a_views[:, -2:, :].mean(dim=1).cpu().numpy()

    # Compute exact probabilities & fused score in FP32
    a_t = torch.from_numpy(all_aux_logits)
    b_t = torch.from_numpy(all_bin_logits)
    q_aux = torch.softmax(a_t, dim=1).numpy()
    p_bin = expit(all_bin_logits)
    s_aux = q_aux[:, list(DANGER_INDICES)].sum(axis=1)
    z_fused = fused_suspicious_logit(b_t, a_t, aux_alpha=loss_cfg.inference_aux_fusion_alpha).numpy()
    p_fused = expit(z_fused)
    pred_cls = np.argmax(q_aux, axis=1)

    pred_df = val_df.reset_index(drop=True).copy()
    pred_df["y_class"] = pred_df["class_index"].astype(int)
    pred_df["z_binary"] = all_bin_logits
    pred_df["p_binary"] = p_bin
    pred_df["s_aux"] = s_aux
    pred_df["z_fused"] = z_fused
    pred_df["p_fused"] = p_fused
    if has_secondary and all_pri_bin is not None:
        z_pri = fused_suspicious_logit(
            torch.from_numpy(all_pri_bin), torch.from_numpy(all_pri_aux), aux_alpha=loss_cfg.inference_aux_fusion_alpha
        ).numpy()
        z_sec = fused_suspicious_logit(
            torch.from_numpy(all_sec_bin), torch.from_numpy(all_sec_aux), aux_alpha=loss_cfg.inference_aux_fusion_alpha
        ).numpy()
        pred_df["z_primary"] = z_pri
        pred_df["p_primary"] = expit(z_pri)
        pred_df["z_secondary"] = z_sec
        pred_df["p_secondary"] = expit(z_sec)
    pred_df["pred_class"] = pred_cls
    for i, c in enumerate(CLASS_ORDER):
        pred_df[f"p_class_{c}"] = q_aux[:, i]
        pred_df[f"z_class_{c}"] = all_aux_logits[:, i]

    metrics_fused = evaluate_predictions_df(pred_df, prob_col="p_fused", include_subgroups=True)
    metrics_bin = evaluate_predictions_df(pred_df, prob_col="p_binary", include_subgroups=False)
    metrics_aux = evaluate_predictions_df(pred_df, prob_col="s_aux", include_subgroups=False)
    metrics_fused["binary_head_roc_auc"] = metrics_bin["roc_auc"]
    metrics_fused["binary_head_auc_MEL"] = metrics_bin["auc_MEL_vs_lower"]
    metrics_fused["aux_head_roc_auc"] = metrics_aux["roc_auc"]
    metrics_fused["aux_head_auc_MEL"] = metrics_aux["auc_MEL_vs_lower"]
    metrics_fused["tta_mode"] = tta_mode
    return metrics_fused, pred_df


def load_split_frames(
    splits_csv: str,
    splits_npz: str,
    mode: str,
    fold: int = 1,
    loco_center: str = "BCN",
) -> Tuple[pd.DataFrame, Optional[pd.DataFrame], str]:
    df = pd.read_csv(splits_csv)
    # Enforce domain governance lock: dermoscopy ISIC2019 only!
    assert len(df) == 25331, f"Expected 25,331 ISIC2019 dermoscopy rows, got {len(df)}"
    assert not df["isic_id"].astype(str).str.contains("PAT_", regex=False).any(), "PAD rows forbidden in V5 source training!"

    if mode == "ablation":
        tr = df[df["v5_ablation_role"] == "ablation_train"].reset_index(drop=True)
        va = df[df["v5_ablation_role"] == "ablation_val"].reset_index(drop=True)
        assert len(set(tr["v5_group_id"]) & set(va["v5_group_id"])) == 0
        return tr, va, "ablation_f123_vs_f4"

    if mode == "fold":
        sp = np.load(splits_npz)
        tr = df.iloc[sp[f"train_{fold}"]].reset_index(drop=True)
        va = df.iloc[sp[f"test_{fold}"]].reset_index(drop=True)
        assert len(set(tr["v5_group_id"]) & set(va["v5_group_id"])) == 0
        return tr, va, f"outer_fold_{fold}"

    if mode == "loco":
        sp = np.load(splits_npz)
        tr = df.iloc[sp[f"loco_train_not_{loco_center}"]].reset_index(drop=True)
        va = df.iloc[sp[f"loco_test_{loco_center}"]].reset_index(drop=True)
        assert len(set(tr["v5_group_id"]) & set(va["v5_group_id"])) == 0
        return tr, va, f"loco_test_{loco_center}"

    if mode == "final_source":
        return df.reset_index(drop=True), None, "final_source_all_25331"

    raise ValueError(f"Unknown mode: {mode}")


def run_training(args):
    is_ddp, rank, world_size, local_rank = init_distributed()
    is_main = (rank == 0)
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")

    cfg = get_preset_config(args.preset)
    if args.epochs is not None:
        cfg.train.epochs = args.epochs
    if args.micro_batch is not None:
        cfg.train.micro_batch_size = args.micro_batch
    if args.grad_accum is not None:
        cfg.train.grad_accum_steps = args.grad_accum
    if args.seed is not None:
        cfg.train.seed = args.seed
    if args.tta_mode is not None:
        cfg.image.eval_tta_mode = args.tta_mode
    if args.num_workers is not None:
        cfg.train.num_workers = args.num_workers
    if args.color_constancy_alpha is not None:
        cfg.image.color_constancy_alpha = args.color_constancy_alpha
    if args.pool_mode is not None:
        cfg.model.pool_mode = args.pool_mode
    if args.site_prior_tau is not None:
        cfg.loss.site_prior_tau = args.site_prior_tau
    if args.within_center_rank:
        cfg.loss.within_center_mel_rank = True

    assert not cfg.train.allow_pad_training, "Governance violation: PAD training forbidden in V5 dermoscopy expert."
    assert not cfg.train.allow_isic2018_val_training, "Governance violation: ISIC2018 val forbidden in training."

    seed_everything(cfg.train.seed + rank)
    autocast_dtype, use_scaler = detect_precision(cfg.train.precision, device)

    train_df, val_df, split_tag = load_split_frames(
        args.splits_csv, args.splits_npz, args.mode, fold=args.fold, loco_center=args.loco_center
    )
    train_df = resolve_image_paths(train_df, args.images_dir)
    if val_df is not None:
        val_df = resolve_image_paths(val_df, args.images_dir)

    run_dir = os.path.join(args.out_dir, f"{cfg.experiment_name}__{split_tag}__seed{cfg.train.seed}")
    if is_main:
        os.makedirs(run_dir, exist_ok=True)
        print("=" * 78)
        print(f"ANDRY V5 TRAINING | {cfg.experiment_name} | {split_tag} | seed={cfg.train.seed}")
        print(f"Device={device} | DDP={is_ddp} (world={world_size}) | autocast={autocast_dtype} | scaler={use_scaler}")
        print(f"Train n={len(train_df)} | Val n={len(val_df) if val_df is not None else 0}")
        print("=" * 78)

    # Load pinned foundation backbone (MedSigLIP-448 ViT or ConvNeXtV2-Base continuous CNN)
    model = build_v5_model(cfg.model, autocast_dtype=autocast_dtype, device=device)

    if is_main:
        paudit = model.parameter_audit()
        print("Parameter audit:", json.dumps(paudit, indent=2))
        assert (not cfg.model.unfreeze_vision_pooler) or paudit["trainable_pooler_params"] > 0, \
            "CRITICAL: vision pooler / post_layernorm failed to unfreeze!"

    priors = compute_class_priors(train_df["class_index"].to_numpy()).to(device)
    if cfg.loss.use_subdomain_ccla:
        has_ct = "diagnosis_confirm_type" in train_df.columns
        ct_vals = train_df["diagnosis_confirm_type"].fillna("").astype(str).tolist() if has_ct else [""] * len(train_df)
        sd_idx_train = np.array(
            [SUBDOMAIN_TO_INDEX.get(subdomain_name_from_meta(c, ct), -1) for c, ct in zip(train_df["center"], ct_vals)],
            dtype=np.int64,
        )
        center_deltas = compute_center_prior_deltas(
            train_df["target_suspicious"].to_numpy(),
            sd_idx_train,
            num_centers=len(SUBDOMAIN_ORDER),
            delta_clip=cfg.loss.subdomain_delta_clip,
        ).to(device)
        if is_main and cfg.loss.site_prior_tau > 0.0:
            print(
                f"Sub-domain CCLA active (site_prior_tau={cfg.loss.site_prior_tau:.2f}, "
                f"clip={cfg.loss.subdomain_delta_clip:.2f}, within_center_rank={cfg.loss.within_center_mel_rank}, "
                f"histo_w={cfg.loss.histo_neg_rank_weight:.2f}, serial_w={cfg.loss.serial_neg_rank_weight:.2f}) | "
                f"deltas({','.join(SUBDOMAIN_ORDER)})={center_deltas.detach().cpu().numpy().round(3).tolist()}"
            )
    else:
        c_idx_train = np.array([CENTER_TO_INDEX.get(str(c), -1) for c in train_df["center"]], dtype=np.int64)
        center_deltas = compute_center_prior_deltas(train_df["target_suspicious"].to_numpy(), c_idx_train).to(device)
        if is_main and cfg.loss.site_prior_tau > 0.0:
            print(
                f"CCLA active (site_prior_tau={cfg.loss.site_prior_tau:.2f}, "
                f"within_center_rank={cfg.loss.within_center_mel_rank}) | "
                f"center_deltas(BCN,VIDIR,MSK)={center_deltas.detach().cpu().numpy().round(3).tolist()}"
            )
    criterion = ANDRYV5Loss(cfg.loss, class_priors=priors, center_prior_deltas=center_deltas).to(device)
    ema = ModelEMA(model, decay=cfg.train.ema_decay) if cfg.train.use_ema else None

    param_groups = build_v5_optimizer_param_groups(model, cfg.train)
    use_fused = (device.type == "cuda")
    optimizer = torch.optim.AdamW(param_groups, fused=use_fused)

    # Effective optimizer steps per epoch (accounting for DDP world_size and grad_accum)
    eff_per_step = cfg.train.micro_batch_size * world_size * cfg.train.grad_accum_steps
    steps_per_epoch = max(1, math.ceil(len(train_df) / eff_per_step))
    total_opt_steps = cfg.train.epochs * steps_per_epoch
    scheduler = make_scheduler(optimizer, total_opt_steps, cfg.train.warmup_fraction, cfg.train.final_lr_multiplier)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    ddp_model = DDP(model, device_ids=[local_rank], find_unused_parameters=False) if is_ddp else model

    resume_path = os.path.join(run_dir, "resume_last_epoch.pt")
    best_path = os.path.join(run_dir, "best_v5_model.pt")
    history_csv = os.path.join(run_dir, "epoch_history.csv")

    start_epoch = 1
    history: List[Dict] = []
    best_key = None
    best_epoch = None

    if os.path.isfile(resume_path):
        ckpt = torch.load(resume_path, map_location="cpu", weights_only=False)
        model.load_trainable_state_dict(ckpt["trainable_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        if use_scaler and "scaler_state_dict" in ckpt:
            scaler.load_state_dict(ckpt["scaler_state_dict"])
        if ema is not None and ckpt.get("ema_state_dict") is not None:
            ema.load_state_dict(ckpt["ema_state_dict"], device=device)
        start_epoch = int(ckpt["epoch_completed"]) + 1
        if os.path.isfile(history_csv):
            history = pd.read_csv(history_csv).to_dict("records")
        best_key = tuple(ckpt["best_key"]) if ckpt.get("best_key") is not None else None
        best_epoch = ckpt.get("best_epoch")
        if is_main:
            print(f"Resumed cleanly from epoch {start_epoch - 1} -> starting epoch {start_epoch}/{cfg.train.epochs}")

    if is_main:
        save_atomic_json(
            {
                "config": cfg.to_dict(),
                "split_tag": split_tag,
                "train_n": int(len(train_df)),
                "val_n": int(len(val_df)) if val_df is not None else 0,
                "parameter_audit": model.parameter_audit(),
                "autocast_dtype": str(autocast_dtype),
                "world_size": world_size,
            },
            os.path.join(run_dir, "run_config.json"),
        )

    skip_base = bool(args.prebaked_cache)
    if skip_base:
        rep_path = os.path.join(os.path.dirname(os.path.abspath(args.images_dir)), "fast_dataset_report.json")
        if os.path.isfile(rep_path):
            with open(rep_path, "r", encoding="utf-8") as rf:
                rep = json.load(rf)
            assert bool(rep.get("prebaked_border_crop", False)) == bool(cfg.image.enable_border_crop), \
                f"Prebaked cache border_crop mismatch: cache={rep.get('prebaked_border_crop')} vs cfg={cfg.image.enable_border_crop}"
            assert abs(float(rep.get("prebaked_color_constancy_alpha", 0.0)) - float(cfg.image.color_constancy_alpha)) < 1e-6, \
                f"Prebaked cache cc_alpha mismatch: cache={rep.get('prebaked_color_constancy_alpha')} vs cfg={cfg.image.color_constancy_alpha}"
            if is_main:
                print(
                    f"Verified prebaked fast cache ({rep.get('max_short_side')}px, "
                    f"border_crop={rep.get('prebaked_border_crop')}, cc_alpha={rep.get('prebaked_color_constancy_alpha')}) -> skipping redundant CPU base preprocessing!"
                )

    train_tf = DermoscopicTransform(cfg.image, is_train=True, skip_base_preprocess=skip_base)
    train_ds = DermoscopyDataset(train_df, transform=train_tf, tta_mode=None)
    sample_weights = build_center_sample_weights(train_df, cfg.train.center_balance_mode)
    use_amp = device.type == "cuda" and autocast_dtype in (torch.float16, torch.bfloat16)
    heartbeat_path = os.path.join(run_dir, "live_heartbeat.json")
    need_train_attn = (cfg.loss.border_attn_penalty_weight > 0.0) and (model.spatial_pooler is not None)

    for epoch in range(start_epoch, cfg.train.epochs + 1):
        t_ep = time.perf_counter()
        if is_ddp:
            sampler = DistributedSampler(train_ds, num_replicas=world_size, rank=rank, shuffle=True, seed=cfg.train.seed + epoch * 100)
            sampler.set_epoch(epoch)
            shuffle = False
        elif sample_weights is not None:
            gen = torch.Generator().manual_seed(cfg.train.seed + epoch * 100)
            sampler = WeightedRandomSampler(torch.from_numpy(sample_weights).double(), num_samples=len(train_ds), replacement=True, generator=gen)
            shuffle = False
        else:
            sampler = None
            shuffle = True

        train_loader = DataLoader(
            train_ds,
            batch_size=cfg.train.micro_batch_size,
            shuffle=shuffle,
            sampler=sampler,
            num_workers=cfg.train.num_workers,
            pin_memory=(device.type == "cuda"),
            drop_last=False,
            persistent_workers=False,
        )

        model.set_train_mode()
        optimizer.zero_grad(set_to_none=True)

        loss_sum = 0.0
        aux_sum = 0.0
        bin_sum = 0.0
        rank_sum = 0.0
        battn_sum = 0.0
        seen = 0
        accum = cfg.train.grad_accum_steps

        for step, batch in enumerate(train_loader, start=1):
            x = batch["pixel_values"].to(device, non_blocking=True)
            yb = batch["target_suspicious"].to(device, non_blocking=True)
            yc = batch["class_index"].to(device, non_blocking=True)
            ci = batch["center_index"].to(device, non_blocking=True)
            sdi = batch["subdomain_index"].to(device, non_blocking=True)
            cf = batch["confirm_flag"].to(device, non_blocking=True)

            is_update_step = (step % accum == 0) or (step == len(train_loader))
            sync_ctx = ddp_model.no_sync() if (is_ddp and not is_update_step) else torch.enable_grad()

            with sync_ctx:
                with torch.autocast(device_type=device.type, dtype=autocast_dtype, enabled=use_amp):
                    out = ddp_model(x, return_attention=need_train_attn)
                losses = criterion(
                    out["binary_logit"],
                    out["aux_logits"],
                    yb,
                    yc,
                    center_index=ci,
                    subdomain_index=sdi,
                    confirm_flag=cf,
                    spatial_attention=out.get("spatial_attention"),
                )
                scaled_loss = losses["loss"] / float(accum)

                if use_scaler:
                    scaler.scale(scaled_loss).backward()
                else:
                    scaled_loss.backward()

            if is_update_step:
                if use_scaler:
                    scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad],
                    cfg.train.grad_clip_norm,
                )
                if use_scaler:
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
                if ema is not None:
                    ema.update(model)

            bs = int(x.shape[0])
            seen += bs
            loss_sum += float(losses["loss"].detach().item()) * bs
            aux_sum += float(losses["aux_loss"].item()) * bs
            bin_sum += float(losses["binary_loss"].item()) * bs
            rank_sum += float(losses["rank_loss"].item()) * bs
            battn_sum += float(losses["border_attn_loss"].item()) * bs

            if is_main and (step == 1 or step % 100 == 0 or step == len(train_loader)):
                el = time.perf_counter() - t_ep
                ips = (seen * world_size) / max(el, 1e-3)
                rem_steps = max(0, len(train_loader) - step)
                eta_ep = (el / max(step, 1)) * rem_steps
                peak_gb = (torch.cuda.max_memory_allocated(device) / (1024 ** 3)) if device.type == "cuda" else 0.0
                battn_str = f" b_attn={battn_sum/seen:.3f}" if need_train_attn else ""
                print(
                    f"Ep {epoch}/{cfg.train.epochs} step {step:4d}/{len(train_loader)} | "
                    f"{ips:.1f} img/s | ETA_ep={eta_ep/60:.1f}m | VRAM={peak_gb:.1f}GB | "
                    f"loss={loss_sum/seen:.4f} (aux={aux_sum/seen:.4f} bin={bin_sum/seen:.4f} rank={rank_sum/seen:.4f}{battn_str})",
                    flush=True,
                )
                save_atomic_json(
                    {
                        "epoch": epoch,
                        "total_epochs": cfg.train.epochs,
                        "step": step,
                        "total_steps": len(train_loader),
                        "img_per_sec": round(ips, 2),
                        "eta_epoch_min": round(eta_ep / 60.0, 2),
                        "peak_gpu_gb": round(peak_gb, 2),
                        "loss": round(loss_sum / seen, 5),
                        "aux_loss": round(aux_sum / seen, 5),
                        "bin_loss": round(bin_sum / seen, 5),
                        "rank_loss": round(rank_sum / seen, 5),
                        "elapsed_epoch_sec": round(el, 1),
                    },
                    heartbeat_path,
                )

        del train_loader
        import gc
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

        if is_ddp:
            dist.barrier()

        train_sec = time.perf_counter() - t_ep
        row = {
            "epoch": epoch,
            "train_sec": round(train_sec, 2),
            "train_loss": loss_sum / max(seen, 1),
            "train_aux_loss": aux_sum / max(seen, 1),
            "train_bin_loss": bin_sum / max(seen, 1),
            "train_rank_loss": rank_sum / max(seen, 1),
            "lr_head": optimizer.param_groups[0]["lr"],
        }

        if is_main and val_df is not None:
            # Evaluate single-view on EMA (if enabled) for fast epoch selection
            if ema is not None:
                ema.apply_to(model)
            val_m, val_pred_df = evaluate_model(
                model, val_df, cfg.image, cfg.loss, device, autocast_dtype,
                batch_size=cfg.train.micro_batch_size * 2, num_workers=cfg.train.num_workers,
                tta_mode="none", skip_base_preprocess=skip_base,
            )
            if ema is not None:
                ema.restore(model)

            row.update({
                "val_roc_auc": val_m["roc_auc"],
                "val_ap": val_m["average_precision"],
                "val_auc_MEL": val_m["auc_MEL_vs_lower"],
                "val_worst_danger_auc": val_m["worst_danger_auc"],
                "val_spec95_sim": val_m["spec95_simul"],
                "val_spec98_sim": val_m["spec98_simul"],
                "val_brier": val_m["brier"],
                "val_nll": val_m["log_loss"],
                "val_aux_macro_f1": val_m.get("aux_macro_f1", float("nan")),
                "val_bin_auc_MEL": val_m["binary_head_auc_MEL"],
                "val_aux_auc_MEL": val_m["aux_head_auc_MEL"],
            })
            print(
                f"  [VAL Ep {epoch} EMA 1-view] AUC={val_m['roc_auc']:.5f} MEL={val_m['auc_MEL_vs_lower']:.5f} "
                f"(bin={val_m['binary_head_auc_MEL']:.5f} aux={val_m['aux_head_auc_MEL']:.5f}) "
                f"Sp98S={val_m['spec98_simul']:.4f} Brier={val_m['brier']:.5f} NLL={val_m['log_loss']:.5f} F1={val_m.get('aux_macro_f1', 0):.4f}"
            )

            cur_key = v5_selection_key(val_m)
            if best_key is None or cur_key > best_key:
                best_key = cur_key
                best_epoch = epoch
                if ema is not None:
                    ema.apply_to(model)
                save_atomic_torch(
                    {
                        "version": "ANDRY_V5",
                        "experiment_name": cfg.experiment_name,
                        "split_tag": split_tag,
                        "epoch": epoch,
                        "used_ema": ema is not None,
                        "config": cfg.to_dict(),
                        "trainable_state_dict": model.trainable_state_dict(),
                        "val_metrics_1view": val_m,
                    },
                    best_path,
                )
                if ema is not None:
                    ema.restore(model)
                val_pred_df.to_csv(os.path.join(run_dir, "best_val_predictions_1view.csv"), index=False)
                save_atomic_json(val_m, os.path.join(run_dir, "best_val_metrics_1view.json"))

        if is_main:
            history.append(row)
            pd.DataFrame(history).to_csv(history_csv, index=False)
            save_atomic_torch(
                {
                    "epoch_completed": epoch,
                    "trainable_state_dict": model.trainable_state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "scheduler_state_dict": scheduler.state_dict(),
                    "scaler_state_dict": scaler.state_dict() if use_scaler else None,
                    "ema_state_dict": ema.state_dict() if ema is not None else None,
                    "best_key": list(best_key) if best_key is not None else None,
                    "best_epoch": best_epoch,
                },
                resume_path,
            )

        if is_ddp:
            dist.barrier()

    # Close DDP IMMEDIATELY after training: the final TTA/audit below is rank-0 only and takes
    # ~25 min; leaving other ranks parked in a collective triggers the 480s NCCL watchdog abort.
    if is_ddp:
        dist.barrier()
        dist.destroy_process_group()
        is_ddp = False
    if not is_main:
        return

    # Final TTA evaluation + Verifiable Safety Harness + Visual Audit on best checkpoint (rank 0)
    if is_main:
        if val_df is not None and os.path.isfile(best_path):
            best_ckpt = torch.load(best_path, map_location="cpu", weights_only=False)
            model.load_trainable_state_dict(best_ckpt["trainable_state_dict"])
            tta_m, tta_pred_df = evaluate_model(
                model, val_df, cfg.image, cfg.loss, device, autocast_dtype,
                batch_size=cfg.train.micro_batch_size * 2, num_workers=cfg.train.num_workers,
                tta_mode=cfg.image.eval_tta_mode, skip_base_preprocess=skip_base,
            )
            tta_pred_df.to_csv(os.path.join(run_dir, f"best_val_predictions_{cfg.image.eval_tta_mode}.csv"), index=False)
            save_atomic_json(tta_m, os.path.join(run_dir, f"best_val_metrics_{cfg.image.eval_tta_mode}.json"))

            # Verifiable Safety Harness (Hard Gates + Temp Scaling + Center Shortcut Ratio + Risk-Coverage)
            integrity = verify_split_disjointness(train_df, val_df)
            eval_baseline = (
                V56_LOCO_VIDIR_CONVNEXT_BASELINE
                if (args.mode == "loco" and args.loco_center == "VIDIR")
                else None
            )
            ver_report = evaluate_with_hard_gates(
                pred_df=tta_pred_df,
                prob_col="p_fused",
                logit_col="z_fused",
                baseline=eval_baseline,
                split_integrity=integrity,
                fixed_platt_a=args.fixed_platt_a,
                fixed_platt_b=args.fixed_platt_b,
                fixed_thr98=args.fixed_thr98,
            )
            save_atomic_json(ver_report, os.path.join(run_dir, "verification_report.json"))

            # 30-case Visual Attention Audit Panel (10 MEL, 10 NV, 10 BKL)
            vis_png = None
            if not args.no_visual_audit and model.spatial_pooler is not None:
                try:
                    cases_df = select_visual_audit_cases(tta_pred_df, per_class=10, prob_col="p_fused")
                    eval_tf = DermoscopicTransform(cfg.image, is_train=False, skip_base_preprocess=skip_base)
                    attn_map_by_id: Dict[str, np.ndarray] = {}
                    model.set_eval_mode()
                    with torch.no_grad():
                        for _, crow in cases_df.iterrows():
                            with Image.open(crow["local_path"]) as cim:
                                x_one = eval_tf(cim.convert("RGB")).unsqueeze(0).to(device)
                            with torch.autocast(device_type=device.type, dtype=autocast_dtype, enabled=use_amp):
                                out_one = model(x_one, return_attention=True)
                            if "spatial_attention" in out_one:
                                attn_map_by_id[str(crow["isic_id"])] = out_one["spatial_attention"][0].float().cpu().numpy()

                    def _prep_pil(im: Image.Image) -> Image.Image:
                        return eval_tf.preprocess_for_visual_audit(im)

                    vis_png = export_visual_audit_panel(
                        cases_df=cases_df,
                        attn_map_by_id=attn_map_by_id,
                        out_png=os.path.join(run_dir, "visual_attention_audit_30cases.png"),
                        transform_pil_fn=_prep_pil,
                        prob_col="p_fused",
                    )
                    print(f"Saved 30-case visual attention audit panel: {vis_png}")
                except Exception as exc:
                    print(f"[WARN] Visual audit export skipped: {exc}")

            extra_meta = {
                "best_epoch": best_epoch,
                "tta_mode": cfg.image.eval_tta_mode,
                "backbone_family": cfg.model.backbone_family,
                "canonical_circle_mask": bool(cfg.image.enable_canonical_circle_mask),
                "chromophore_branch": bool(cfg.model.enable_chromophore_branch),
                "subdomain_ccla": bool(cfg.loss.use_subdomain_ccla),
                "artifact_aug": bool(cfg.image.enable_artifact_aug),
                "border_attn_penalty": float(cfg.loss.border_attn_penalty_weight),
            }
            if getattr(model, "chromophore_branch", None) is not None:
                extra_meta["chromophore_gate"] = float(model.chromophore_branch.gate.detach().cpu().item())

            ledger_out = args.ledger_path or os.path.join(args.out_dir, "ledger.jsonl")
            append_ledger_entry(
                ledger_path=ledger_out,
                experiment_name=f"{cfg.experiment_name}__seed{cfg.train.seed}",
                stage="stage1_v5_core",
                split_tag=split_tag,
                verification_report=ver_report,
                checkpoint_path=best_path,
                splits_path=args.splits_csv,
                visual_audit_path=vis_png,
                extra=extra_meta,
            )

            print("=" * 78)
            print(f"[FINAL BEST Ep {best_epoch} | TTA={cfg.image.eval_tta_mode} | Verdict={ver_report['verdict']}]")
            print(
                f"AUC={tta_m['roc_auc']:.6f} | AP={tta_m['average_precision']:.6f} | "
                f"MEL={tta_m['auc_MEL_vs_lower']:.6f} | Sp95S={tta_m['spec95_simul']:.4f} | "
                f"Sp98S={tta_m['spec98_simul']:.4f} | Brier={tta_m['brier']:.5f} | NLL={tta_m['log_loss']:.5f}"
            )
            if "chromophore_gate" in extra_meta:
                print(f"PhysicalChromophoreBranch learned gate = {extra_meta['chromophore_gate']:.4f}")
            cal_m = ver_report["calibrated_metrics"]
            sc_m = ver_report["center_shortcut_diagnostics"]
            print(
                f"TempCal ({ver_report['temperature']['mode']} T={ver_report['temperature']['value']:.3f}): "
                f"Brier={cal_m['brier']:.5f} | NLL={cal_m['log_loss']:.5f} | ECE={cal_m['ece_15_bins']:.4f} | "
                f"BCN/VIDIR NV ratio={sc_m.get('bcn_vidir_nv_median_ratio', float('nan')):.2f}x "
                f"(histo-only={sc_m.get('bcn_vidir_nv_histo_median_ratio', float('nan')):.2f}x)"
            )
            print("Hard Gates:", json.dumps(ver_report["hard_gates"]))
            if "locked_threshold_audit" in ver_report:
                print("Locked Threshold Audit:", json.dumps(ver_report["locked_threshold_audit"], indent=2))
            print("Subgroups:", json.dumps(tta_m.get("subgroups", {}), indent=2))
            print("=" * 78)
        elif args.mode == "final_source":
            if ema is not None:
                ema.apply_to(model)
            final_pt = os.path.join(run_dir, "V5_SOURCE_FINAL.pt")
            save_atomic_torch(
                {
                    "version": "ANDRY_V5_SOURCE_FINAL",
                    "experiment_name": cfg.experiment_name,
                    "epochs": cfg.train.epochs,
                    "used_ema": ema is not None,
                    "config": cfg.to_dict(),
                    "trainable_state_dict": model.trainable_state_dict(),
                    "pad_training_n": 0,
                    "isic2018_val_training_n": 0,
                    "clinical_safety_claim": False,
                },
                final_pt,
            )
            sha = sha256_file(final_pt)
            save_atomic_json({"file": "V5_SOURCE_FINAL.pt", "sha256": sha}, os.path.join(run_dir, "V5_SOURCE_FINAL_sha256.json"))
            print(f"Saved frozen final V5 source checkpoint: {final_pt} | SHA-256={sha}")

    if is_ddp:
        dist.destroy_process_group()


def parse_args():
    p = argparse.ArgumentParser(description="ANDRY V5/V5.7 Dermoscopy-Only Trainer")
    p.add_argument("--preset", default="v5_flagship_ccla",
                   choices=["v5_flagship_ccla", "v5_flagship_ccla_lora",
                            "v57b_lora", "v57b_convnext",
                            "v57_lora", "v57_convnext",
                            "v56_clean_lora", "v56_clean_convnext",
                            "v5_physics_lora", "v5_physics_convnext", "v5_physics_circle_only",
                            "v5_baseline_pooler", "v5_color_constancy", "v5_color_constancy_full",
                            "v5_pad_edge_geo", "v5_squash_control", "v5_center_balanced",
                            "v5_lora_all27", "v5_last8_pooler"])
    p.add_argument("--mode", default="ablation", choices=["ablation", "fold", "loco", "final_source"])
    p.add_argument("--fold", type=int, default=1)
    p.add_argument("--loco-center", default="BCN", choices=["BCN", "VIDIR", "MSK"])
    p.add_argument("--splits-csv", required=True)
    p.add_argument("--splits-npz", required=True)
    p.add_argument("--images-dir", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--micro-batch", type=int, default=None)
    p.add_argument("--grad-accum", type=int, default=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument(
        "--tta-mode",
        default=None,
        choices=[
            "none", "d4_4", "d4_8",
            "d4_4_multiscale", "d4_4_ms8020", "d4_8_ms8020",
            "d4_4_roi8020", "d4_8_roi8020",
        ],
    )
    p.add_argument("--num-workers", type=int, default=None)
    p.add_argument("--color-constancy-alpha", type=float, default=None)
    p.add_argument("--pool-mode", default=None, choices=["map_gated_spatial", "map_only"])
    p.add_argument("--site-prior-tau", type=float, default=None)
    p.add_argument("--within-center-rank", action="store_true")
    p.add_argument("--ledger-path", default=None)
    p.add_argument("--no-visual-audit", action="store_true")
    p.add_argument("--prebaked-cache", action="store_true",
                   help="Skip border-crop & Shades-of-Gray at runtime when verified pre-baked in fast cache")
    p.add_argument("--fixed-platt-a", type=float, default=None,
                   help="Optional pre-frozen Platt slope (a) for out-of-sample lockbox calibration")
    p.add_argument("--fixed-platt-b", type=float, default=None,
                   help="Optional pre-frozen Platt intercept (b) for out-of-sample lockbox calibration")
    p.add_argument("--fixed-thr98", type=float, default=None,
                   help="Optional pre-frozen calibrated probability threshold for out-of-sample confusion audit")
    return p.parse_args()


if __name__ == "__main__":
    run_training(parse_args())
