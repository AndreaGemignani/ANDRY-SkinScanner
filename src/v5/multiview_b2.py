#!/usr/bin/env python3
"""
ANDRY / SkinScanner V5 — Stage-2 Gated Multi-View High-Resolution Tiling (Module B2).

Research only. Not clinically validated. Not a medical device.

Architecture & Compute Efficiency (2-Stage Feature-Level Multi-View):
  1. `extract`: Uses a trained, frozen Stage-1 V5 backbone (`ANDRYV5Model`) to extract
     full 2304-d representations (`pooler_output || GatedSpatialAttentionPool`) + Stage-1
     logits across 6 deterministic native-resolution views per image:
       - v0_global: aspect-preserved global view (full lesion + perilesional skin)
       - v1_center_zoom: tight center crop (0.65x short side -> lesion core/borders)
       - v2..v5: 2x2 overlapping high-res quadrant tiles extracted at native resolution
     Cached ONCE (~15 min on Colab L4/A100 -> ~670 MB float16 for 25,331 images).
  2. `train`: Trains an inspectable `GatedMultiViewAggregator` with Ilse et al. gated
     softmax attention weights `g_m` over the 6 views + residual global anchor +
     view dropout + CCLA/Logit-Adjusted/Within-Center MEL Ranking Loss in < 2 min!
     Exports:
       - Per-class mean ± std attention weight table `view_attention_by_class.json`
         (proves quantitatively which sections/scales drive MEL vs NV vs BKL)
       - Verifiable Safety Harness report & immutable `ledger.jsonl` entry.
"""

import argparse
import hashlib
import json
import os
import random
import shutil
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from PIL import Image
from scipy.special import expit

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from .config import (
    CENTER_ORDER,
    CENTER_TO_INDEX,
    CLASS_ORDER,
    DANGER_INDICES,
    ImagePipelineConfig,
    LossConfig,
    ModelConfig,
)
from .image_pipeline import MULTIVIEW_B2_NAMES, DermoscopicTransform
from .losses import ANDRYV5Loss, compute_center_prior_deltas, compute_class_priors, fused_suspicious_logit
from .metrics_and_calibration import evaluate_predictions_df, v5_selection_key
from .model import ANDRYV5Model, ModelEMA, V5SafetyHead
from .train_v5 import detect_precision, load_split_frames, resolve_image_paths, save_atomic_json, save_atomic_torch, seed_everything
from .verifier import (
    V3B_OOF_FUS50_TEMP_BASELINE,
    append_ledger_entry,
    evaluate_with_hard_gates,
    sha256_file,
    verify_split_disjointness,
)


def _save_atomic_npz(path: str, **arrays: Any) -> None:
    """Writes an uncompressed .npz atomically via an open file handle (avoids numpy auto-appending .npz)."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp_path = f"{path}.tmp.{os.getpid()}"
    try:
        with open(tmp_path, "wb") as f:
            np.savez(f, **arrays)
            f.flush()
            try:
                os.fsync(f.fileno())
            except OSError:
                pass
        os.replace(tmp_path, path)
    finally:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass


def _isic_ids_sha256(ids: List[str]) -> str:
    h = hashlib.sha256()
    for cid in ids:
        h.update(cid.encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()


class MultiViewExtractDataset(Dataset):
    def __init__(self, df: pd.DataFrame, transform: DermoscopicTransform):
        self.df = df.reset_index(drop=True)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        row = self.df.iloc[idx]
        with Image.open(row["local_path"]) as im:
            im = im.convert("RGB")
            views = self.transform.build_multiview_b2_views(im)  # List of 6 (3, 448, 448)
        return {
            "pixel_values": torch.stack(views, dim=0),  # (6, 3, 448, 448)
            "row_index": int(idx),
        }


@torch.no_grad()
def extract_multiview_features(
    stage1_ckpt_path: str,
    splits_csv: str,
    splits_npz: str,
    images_dir: str,
    out_npz: str,
    mode: str = "ablation",
    fold: int = 1,
    loco_center: str = "BCN",
    batch_size: int = 8,
    num_workers: int = 4,
    precision: str = "auto",
    include_locked_f5: bool = False,
    prebaked_cache: bool = False,
    resume_dir: Optional[str] = None,
    chunk_size: int = 2000,
    keep_chunks: bool = False,
) -> Dict[str, Any]:
    """
    Extracts 6-view native high-res Stage-1 features for the specified split subset.
    In `ablation` mode, extracts folds 1..4 ONLY by default (keeping Fold 5 strictly locked).
    Resume-safe: saves atomic chunks every `chunk_size` images into `resume_dir` so Colab
    disconnects never lose more than one chunk, and skips automatically if `out_npz` is already valid.
    """
    from transformers import AutoModel

    t0 = time.perf_counter()
    ckpt_sha = sha256_file(stage1_ckpt_path)

    df_all = pd.read_csv(splits_csv)
    assert len(df_all) == 25331, f"Expected 25,331 ISIC2019 rows, got {len(df_all)}"
    assert not df_all["isic_id"].astype(str).str.contains("PAT_", regex=False).any()

    if mode == "ablation" and not include_locked_f5:
        df_sub = df_all[df_all["v5_ablation_role"].isin(["ablation_train", "ablation_val"])].reset_index(drop=True)
    elif mode in ("ablation", "fold", "loco", "all"):
        df_sub = df_all.reset_index(drop=True)
    else:
        raise ValueError(f"Unsupported extract mode: {mode}")

    n = len(df_sub)
    n_views = len(MULTIVIEW_B2_NAMES)
    expected_ids = df_sub["isic_id"].astype(str).tolist()
    ids_sha = _isic_ids_sha256(expected_ids)

    ckpt = torch.load(stage1_ckpt_path, map_location="cpu", weights_only=False)
    raw_cfg = ckpt["config"]
    img_cfg = ImagePipelineConfig(**raw_cfg["image"])
    mdl_cfg = ModelConfig(**raw_cfg["model"])
    feat_dim = 2304 if mdl_cfg.pool_mode == "map_gated_spatial" else 1152

    meta_path = out_npz.replace(".npz", "_meta.json")
    if os.path.isfile(out_npz) and os.path.isfile(meta_path):
        try:
            with open(meta_path, "r", encoding="utf-8") as mf:
                existing_meta = json.load(mf)
            if (
                existing_meta.get("stage1_ckpt_sha256") == ckpt_sha
                and int(existing_meta.get("n_images", -1)) == n
                and int(existing_meta.get("feature_dim", -1)) == feat_dim
                and bool(existing_meta.get("include_locked_f5", False)) == bool(include_locked_f5)
                and (existing_meta.get("isic_ids_sha256") in (None, ids_sha))
            ):
                with np.load(out_npz, allow_pickle=False) as existing_data:
                    if (
                        len(existing_data["isic_ids"]) == n
                        and tuple(existing_data["features"].shape) == (n, n_views, feat_dim)
                    ):
                        print(
                            f"[Extract B2] Verified existing complete features: {out_npz} "
                            f"({os.path.getsize(out_npz)/1024**2:.1f} MiB, n={n}) -> skipping extraction!",
                            flush=True,
                        )
                        return existing_meta
        except Exception as exc:
            print(f"[Extract B2] Existing {out_npz} failed validation ({exc}) -> will rebuild.", flush=True)

    if prebaked_cache:
        rep_path = os.path.join(os.path.dirname(os.path.abspath(images_dir)), "fast_dataset_report.json")
        if os.path.isfile(rep_path):
            with open(rep_path, "r", encoding="utf-8") as rf:
                rep = json.load(rf)
            assert bool(rep.get("prebaked_border_crop", False)) == bool(img_cfg.enable_border_crop), \
                f"Prebaked cache border_crop mismatch: cache={rep.get('prebaked_border_crop')} vs cfg={img_cfg.enable_border_crop}"
            assert abs(float(rep.get("prebaked_color_constancy_alpha", 0.0)) - float(img_cfg.color_constancy_alpha)) < 1e-6, \
                f"Prebaked cache cc_alpha mismatch: cache={rep.get('prebaked_color_constancy_alpha')} vs cfg={img_cfg.color_constancy_alpha}"

    df_sub = resolve_image_paths(df_sub, images_dir)

    chunk_size = max(1, int(chunk_size))
    if resume_dir is None:
        base_no_ext = out_npz[:-4] if out_npz.endswith(".npz") else out_npz
        resume_dir = f"{base_no_ext}_chunks"
    os.makedirs(resume_dir, exist_ok=True)

    expected_manifest = {
        "stage1_ckpt_sha256": ckpt_sha,
        "isic_ids_sha256": ids_sha,
        "n_images": int(n),
        "n_views": int(n_views),
        "feature_dim": int(feat_dim),
        "include_locked_f5": bool(include_locked_f5),
        "mode": str(mode),
        "chunk_size": int(chunk_size),
    }
    manifest_path = os.path.join(resume_dir, "manifest.json")
    if os.path.isfile(manifest_path):
        try:
            with open(manifest_path, "r", encoding="utf-8") as mf:
                old_manifest = json.load(mf)
        except Exception:
            old_manifest = None
        if old_manifest != expected_manifest:
            print(f"[Extract B2] Resume manifest mismatch in {resume_dir} -> clearing stale chunks.", flush=True)
            for fn in os.listdir(resume_dir):
                if fn.startswith("chunk_") and fn.endswith(".npz"):
                    try:
                        os.remove(os.path.join(resume_dir, fn))
                    except OSError:
                        pass
            save_atomic_json(expected_manifest, manifest_path)
    else:
        save_atomic_json(expected_manifest, manifest_path)

    all_feats = np.empty((n, n_views, feat_dim), dtype=np.float16)
    all_bin = np.empty((n, n_views), dtype=np.float32)
    all_aux = np.empty((n, n_views, len(CLASS_ORDER)), dtype=np.float32)

    chunk_ranges: List[Tuple[int, int]] = [(s, min(s + chunk_size, n)) for s in range(0, n, chunk_size)]
    pending_chunks: List[Tuple[int, int, str]] = []
    resumed_imgs = 0
    resumed_chunks = 0

    for c_start, c_end in chunk_ranges:
        c_len = c_end - c_start
        c_path = os.path.join(resume_dir, f"chunk_{c_start:06d}_{c_end:06d}.npz")
        loaded_ok = False
        if os.path.isfile(c_path):
            try:
                with np.load(c_path, allow_pickle=False) as cd:
                    c_ids = cd["isic_ids"].astype(str).tolist()
                    c_feats = cd["features"]
                    c_bin = cd["view_bin_logits"]
                    c_aux = cd["view_aux_logits"]
                    if (
                        c_ids == expected_ids[c_start:c_end]
                        and tuple(c_feats.shape) == (c_len, n_views, feat_dim)
                        and tuple(c_bin.shape) == (c_len, n_views)
                        and tuple(c_aux.shape) == (c_len, n_views, len(CLASS_ORDER))
                    ):
                        all_feats[c_start:c_end] = c_feats
                        all_bin[c_start:c_end] = c_bin
                        all_aux[c_start:c_end] = c_aux
                        loaded_ok = True
                        resumed_imgs += c_len
                        resumed_chunks += 1
            except Exception as exc:
                print(f"[Extract B2] Corrupted chunk {os.path.basename(c_path)} ({exc}) -> will recompute.", flush=True)
                try:
                    os.remove(c_path)
                except OSError:
                    pass
        if not loaded_ok:
            pending_chunks.append((c_start, c_end, c_path))

    if resumed_chunks > 0:
        print(
            f"[Extract B2] Resumed cleanly: {resumed_chunks}/{len(chunk_ranges)} chunks "
            f"({resumed_imgs}/{n} imgs, {resumed_imgs/n*100:.1f}%) loaded from {resume_dir}",
            flush=True,
        )

    if pending_chunks:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        autocast_dtype, _ = detect_precision(precision, device)
        use_amp = device.type == "cuda" and autocast_dtype in (torch.float16, torch.bfloat16)

        hf_backbone = AutoModel.from_pretrained(
            mdl_cfg.base_model_id,
            revision=mdl_cfg.base_model_revision,
            dtype=autocast_dtype if device.type == "cuda" else torch.float32,
        )
        model = ANDRYV5Model(hf_backbone, mdl_cfg, hidden_dim=1152).to(device)
        if device.type == "cuda" and autocast_dtype in (torch.float16, torch.bfloat16):
            model.cast_frozen_prefix(autocast_dtype)
        model.load_trainable_state_dict(ckpt["trainable_state_dict"])
        model.set_eval_mode()

        tf = DermoscopicTransform(img_cfg, is_train=False, skip_base_preprocess=prebaked_cache)
        t_extract = time.perf_counter()
        newly_done = 0
        total_done = resumed_imgs
        log_every_steps = max(1, 400 // max(1, int(batch_size)))

        for c_idx, (c_start, c_end, c_path) in enumerate(pending_chunks, start=1):
            c_len = c_end - c_start
            c_df = df_sub.iloc[c_start:c_end].reset_index(drop=True)
            ds = MultiViewExtractDataset(c_df, transform=tf)
            loader_kwargs: Dict[str, Any] = {
                "batch_size": batch_size,
                "shuffle": False,
                "num_workers": num_workers,
                "pin_memory": (device.type == "cuda"),
            }
            if num_workers > 0:
                loader_kwargs["prefetch_factor"] = 2
            loader = DataLoader(ds, **loader_kwargs)

            c_feats = np.empty((c_len, n_views, feat_dim), dtype=np.float16)
            c_bin = np.empty((c_len, n_views), dtype=np.float32)
            c_aux = np.empty((c_len, n_views, len(CLASS_ORDER)), dtype=np.float32)

            for step, batch in enumerate(loader, start=1):
                x = batch["pixel_values"].to(device, non_blocking=True)  # (B, 6, 3, 448, 448)
                local_idx = batch["row_index"].numpy()
                B, V, C, H, W = x.shape
                x_flat = x.view(B * V, C, H, W)

                with torch.autocast(device_type=device.type, dtype=autocast_dtype, enabled=use_amp):
                    out = model(x_flat)

                c_feats[local_idx] = out["fused_feature"].float().view(B, V, feat_dim).cpu().numpy().astype(np.float16)
                c_bin[local_idx] = out["binary_logit"].float().view(B, V).cpu().numpy()
                c_aux[local_idx] = out["aux_logits"].float().view(B, V, len(CLASS_ORDER)).cpu().numpy()

                newly_done += B
                total_done += B
                if (c_idx == 1 and step == 1) or step % log_every_steps == 0 or step == len(loader):
                    el = time.perf_counter() - t_extract
                    rate = newly_done / max(el, 1e-3)
                    rem_min = ((n - total_done) / max(rate, 1e-3)) / 60.0
                    print(
                        f"[Extract B2] {total_done:5d}/{n} imgs ({total_done*V} views, {total_done/n*100:5.1f}%) | "
                        f"{rate:.1f} img/s | ETA={rem_min:.1f}m",
                        flush=True,
                    )

            _save_atomic_npz(
                c_path,
                isic_ids=np.asarray(expected_ids[c_start:c_end], dtype="U32"),
                features=c_feats,
                view_bin_logits=c_bin,
                view_aux_logits=c_aux,
            )
            all_feats[c_start:c_end] = c_feats
            all_bin[c_start:c_end] = c_bin
            all_aux[c_start:c_end] = c_aux
            print(
                f"[Extract B2] Saved chunk {c_start:06d}..{c_end:06d} "
                f"({os.path.getsize(c_path)/1024**2:.1f} MiB) -> {c_path}",
                flush=True,
            )

    _save_atomic_npz(
        out_npz,
        isic_ids=np.asarray(expected_ids, dtype="U32"),
        features=all_feats,
        view_bin_logits=all_bin,
        view_aux_logits=all_aux,
        view_names=np.asarray(list(MULTIVIEW_B2_NAMES), dtype="U32"),
    )

    meta = {
        "stage1_ckpt": os.path.abspath(stage1_ckpt_path),
        "stage1_ckpt_sha256": ckpt_sha,
        "isic_ids_sha256": ids_sha,
        "n_images": int(n),
        "n_views": int(n_views),
        "feature_dim": int(feat_dim),
        "view_names": list(MULTIVIEW_B2_NAMES),
        "include_locked_f5": bool(include_locked_f5),
        "resumed_chunks": int(resumed_chunks),
        "total_chunks": int(len(chunk_ranges)),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "stage1_config": raw_cfg,
    }
    save_atomic_json(meta, meta_path)
    print(f"Saved 6-view B2 features: {out_npz} ({os.path.getsize(out_npz)/1024**2:.1f} MiB)", flush=True)

    if (not keep_chunks) and os.path.isdir(resume_dir):
        try:
            shutil.rmtree(resume_dir)
            print(f"[Extract B2] Cleaned up temporary chunk dir: {resume_dir}", flush=True)
        except OSError as exc:
            print(f"[Extract B2] Warning cleaning chunk dir {resume_dir}: {exc}", flush=True)

    return meta


class GatedMultiViewAggregator(nn.Module):
    """
    Inspectable Stage-2 Multi-View Tiling Aggregator (Module B2):
      - Projects per-view Stage-1 features (B, M, D) + learnable view-type embedding
      - Computes Ilse et al. gated attention weights `g_m = softmax(...)` over M=6 views
      - Applies View Dropout during training (always keeping v0_global intact)
      - Anchors residually on v0_global + optional residual logit blend with Stage-1 v0
    """

    def __init__(
        self,
        in_dim: int = 2304,
        n_views: int = len(MULTIVIEW_B2_NAMES),
        proj_dim: int = 512,
        attn_hidden: int = 128,
        dropout: float = 0.25,
        view_drop_p: float = 0.15,
        use_stage1_logit_residual: bool = True,
    ):
        super().__init__()
        self.in_dim = int(in_dim)
        self.n_views = int(n_views)
        self.proj_dim = int(proj_dim)
        self.view_drop_p = float(view_drop_p)
        self.use_stage1_logit_residual = bool(use_stage1_logit_residual)

        self.in_norm = nn.LayerNorm(in_dim)
        self.proj = nn.Sequential(
            nn.Linear(in_dim, proj_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.LayerNorm(proj_dim),
        )
        self.view_pos_emb = nn.Parameter(torch.zeros(1, n_views, proj_dim))
        nn.init.normal_(self.view_pos_emb, mean=0.0, std=0.02)

        # Ilse et al. gated attention across the M views
        self.attn_v = nn.Linear(proj_dim, attn_hidden)
        self.attn_u = nn.Linear(proj_dim, attn_hidden)
        self.attn_drop = nn.Dropout(dropout * 0.5)
        self.attn_w = nn.Linear(attn_hidden, 1)

        # Learnable residual gate scaling tile aggregation onto global context
        self.res_scale = nn.Parameter(torch.tensor(0.25, dtype=torch.float32))
        self.out_norm = nn.LayerNorm(proj_dim)
        self.safety_head = V5SafetyHead(in_dim=proj_dim, num_classes=len(CLASS_ORDER), dropout=dropout)

        # Optional residual blend with Stage-1 global logits (starts small so head trains cleanly)
        if self.use_stage1_logit_residual:
            self.raw_logit_blend = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))  # sigmoid(0)=0.5

    def forward(
        self,
        view_features: torch.Tensor,
        stage1_v0_bin_logit: Optional[torch.Tensor] = None,
        stage1_v0_aux_logits: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        # view_features: (B, M, D) in FP32
        B, M, _ = view_features.shape
        x = self.in_norm(view_features.float())
        h = self.proj(x) + self.view_pos_emb[:, :M, :]  # (B, M, P)

        gated = torch.tanh(self.attn_v(h)) * torch.sigmoid(self.attn_u(h))
        scores = self.attn_w(self.attn_drop(gated)).squeeze(-1)  # (B, M)

        # View dropout during training on detail views (v1..v5), never dropping v0_global
        if self.training and self.view_drop_p > 0.0 and M > 1:
            drop_mask = torch.rand((B, M), device=h.device) < self.view_drop_p
            drop_mask[:, 0] = False
            scores = scores.masked_fill(drop_mask, -1e4)

        view_weights = torch.softmax(scores, dim=1)  # (B, M) strictly positive, sum=1
        pooled_mv = torch.bmm(view_weights.unsqueeze(1), h).squeeze(1)  # (B, P)

        # Residual anchor on global view v0
        fused = self.out_norm(h[:, 0, :] + self.res_scale * pooled_mv)
        b_logit, a_logits = self.safety_head(fused)

        if self.use_stage1_logit_residual and stage1_v0_bin_logit is not None and stage1_v0_aux_logits is not None:
            alpha_s1 = torch.sigmoid(self.raw_logit_blend)
            b_logit = (1.0 - alpha_s1) * b_logit + alpha_s1 * stage1_v0_bin_logit.float()
            a_logits = (1.0 - alpha_s1) * a_logits + alpha_s1 * stage1_v0_aux_logits.float()

        return {
            "binary_logit": b_logit,
            "aux_logits": a_logits,
            "view_weights": view_weights,
        }


class CachedMultiViewDataset(Dataset):
    def __init__(
        self,
        df: pd.DataFrame,
        id_to_pos: Dict[str, int],
        features: np.ndarray,
        view_bin_logits: np.ndarray,
        view_aux_logits: np.ndarray,
    ):
        self.df = df.reset_index(drop=True)
        self.pos = np.array([id_to_pos[str(i)] for i in self.df["isic_id"].astype(str)], dtype=np.int64)
        self.features = features
        self.view_bin_logits = view_bin_logits
        self.view_aux_logits = view_aux_logits

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        p = int(self.pos[idx])
        row = self.df.iloc[idx]
        c_name = str(row["center"]) if "center" in self.df.columns else ""
        return {
            "view_features": torch.from_numpy(self.features[p].astype(np.float32)),
            "s1_v0_bin": torch.tensor(float(self.view_bin_logits[p, 0]), dtype=torch.float32),
            "s1_v0_aux": torch.from_numpy(self.view_aux_logits[p, 0].astype(np.float32)),
            "target_suspicious": torch.tensor(int(row["target_suspicious"]), dtype=torch.float32),
            "class_index": torch.tensor(int(row["class_index"]), dtype=torch.long),
            "center_index": torch.tensor(int(CENTER_TO_INDEX.get(c_name, -1)), dtype=torch.long),
            "row_index": int(idx),
        }


def summarize_view_attention_by_class(
    pred_df: pd.DataFrame,
    view_weights: np.ndarray,
    view_names: Tuple[str, ...] = MULTIVIEW_B2_NAMES,
) -> Dict[str, Dict[str, Dict[str, float]]]:
    """Computes inspectable mean & std of softmax view gate weights g_m per diagnostic class."""
    summary: Dict[str, Dict[str, Dict[str, float]]] = {}
    cls_arr = pred_df["class_v3"].to_numpy()

    def _stats(mask: np.ndarray) -> Dict[str, Dict[str, float]]:
        sub = view_weights[mask]
        if len(sub) == 0:
            return {}
        return {
            vname: {
                "mean": float(sub[:, j].mean()),
                "std": float(sub[:, j].std()),
            }
            for j, vname in enumerate(view_names)
        }

    summary["ALL"] = _stats(np.ones(len(pred_df), dtype=bool))
    for c in CLASS_ORDER:
        m = cls_arr == c
        if m.any():
            summary[c] = _stats(m)
    return summary


@torch.no_grad()
def evaluate_multiview_aggregator(
    model: GatedMultiViewAggregator,
    loader: DataLoader,
    val_df: pd.DataFrame,
    device: torch.device,
    aux_alpha: float = 0.50,
) -> Tuple[Dict[str, Any], pd.DataFrame, np.ndarray]:
    model.eval()
    n = len(val_df)
    all_bin = np.empty(n, dtype=np.float64)
    all_aux = np.empty((n, len(CLASS_ORDER)), dtype=np.float64)
    all_w = np.empty((n, model.n_views), dtype=np.float64)

    for batch in loader:
        vf = batch["view_features"].to(device)
        s1_b = batch["s1_v0_bin"].to(device)
        s1_a = batch["s1_v0_aux"].to(device)
        idx = batch["row_index"].numpy()
        out = model(vf, stage1_v0_bin_logit=s1_b, stage1_v0_aux_logits=s1_a)
        all_bin[idx] = out["binary_logit"].cpu().numpy()
        all_aux[idx] = out["aux_logits"].cpu().numpy()
        all_w[idx] = out["view_weights"].cpu().numpy()

    a_t = torch.from_numpy(all_aux)
    b_t = torch.from_numpy(all_bin)
    q_aux = torch.softmax(a_t, dim=1).numpy()
    p_bin = expit(all_bin)
    s_aux = q_aux[:, list(DANGER_INDICES)].sum(axis=1)
    z_fused = fused_suspicious_logit(b_t, a_t, aux_alpha=aux_alpha).numpy()
    p_fused = expit(z_fused)

    pred_df = val_df.reset_index(drop=True).copy()
    pred_df["y_class"] = pred_df["class_index"].astype(int)
    pred_df["z_binary"] = all_bin
    pred_df["p_binary"] = p_bin
    pred_df["s_aux"] = s_aux
    pred_df["z_fused"] = z_fused
    pred_df["p_fused"] = p_fused
    pred_df["pred_class"] = np.argmax(q_aux, axis=1)
    for i, c in enumerate(CLASS_ORDER):
        pred_df[f"p_class_{c}"] = q_aux[:, i]
    for j, vn in enumerate(MULTIVIEW_B2_NAMES[: model.n_views]):
        pred_df[f"gate_{vn}"] = all_w[:, j]

    metrics = evaluate_predictions_df(pred_df, prob_col="p_fused", include_subgroups=True)
    return metrics, pred_df, all_w


def train_multiview_b2(
    features_npz: str,
    splits_csv: str,
    splits_npz: str,
    out_dir: str,
    mode: str = "ablation",
    fold: int = 1,
    loco_center: str = "BCN",
    epochs: int = 25,
    batch_size: int = 128,
    lr: float = 1e-3,
    weight_decay: float = 0.05,
    proj_dim: int = 512,
    dropout: float = 0.25,
    view_drop_p: float = 0.15,
    site_prior_tau: float = 0.75,
    within_center_mel_rank: bool = True,
    seed: int = 20261216,
    baseline_json: Optional[str] = None,
    ledger_path: Optional[str] = None,
) -> Dict[str, Any]:
    seed_everything(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    data = np.load(features_npz, allow_pickle=False)
    isic_ids = data["isic_ids"].astype(str)
    features = data["features"]
    view_bin = data["view_bin_logits"]
    view_aux = data["view_aux_logits"]
    id_to_pos = {str(i): k for k, i in enumerate(isic_ids)}

    train_df, val_df, split_tag = load_split_frames(splits_csv, splits_npz, mode, fold=fold, loco_center=loco_center)
    assert val_df is not None, "Stage-2 B2 training requires a validation split (use ablation, fold, or loco)."
    integrity = verify_split_disjointness(train_df, val_df)
    if not integrity["passed"]:
        raise RuntimeError(f"Split integrity FAILED: {integrity}")

    run_dir = os.path.join(out_dir, f"V5_STAGE2_MULTIVIEW_B2__{split_tag}__seed{seed}")
    os.makedirs(run_dir, exist_ok=True)

    tr_ds = CachedMultiViewDataset(train_df, id_to_pos, features, view_bin, view_aux)
    va_ds = CachedMultiViewDataset(val_df, id_to_pos, features, view_bin, view_aux)
    tr_loader = DataLoader(tr_ds, batch_size=batch_size, shuffle=True, drop_last=False)
    va_loader = DataLoader(va_ds, batch_size=batch_size * 2, shuffle=False, drop_last=False)

    in_dim = int(features.shape[2])
    n_views = int(features.shape[1])
    model = GatedMultiViewAggregator(
        in_dim=in_dim,
        n_views=n_views,
        proj_dim=proj_dim,
        dropout=dropout,
        view_drop_p=view_drop_p,
        use_stage1_logit_residual=True,
    ).to(device)

    lcfg = LossConfig(
        use_logit_adjustment=True,
        logit_adjust_tau=0.50,
        label_smoothing=0.03,
        site_prior_tau=site_prior_tau,
        mel_rank_weight=0.20,
        mel_bkl_pair_weight=1.35,
        within_center_mel_rank=within_center_mel_rank,
        within_center_rank_mix=0.75,
    )
    priors = compute_class_priors(train_df["class_index"].to_numpy()).to(device)
    c_idx_train = np.array([CENTER_TO_INDEX.get(str(c), -1) for c in train_df["center"]], dtype=np.int64)
    center_deltas = compute_center_prior_deltas(train_df["target_suspicious"].to_numpy(), c_idx_train).to(device)
    criterion = ANDRYV5Loss(lcfg, class_priors=priors, center_prior_deltas=center_deltas).to(device)

    decay_p, no_decay_p = [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim < 2 or "bias" in n.lower() or "norm" in n.lower() or "pos_emb" in n.lower():
            no_decay_p.append(p)
        else:
            decay_p.append(p)

    optimizer = torch.optim.AdamW(
        [{"params": decay_p, "weight_decay": weight_decay}, {"params": no_decay_p, "weight_decay": 0.0}],
        lr=lr,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs), eta_min=lr * 0.02)
    ema = ModelEMA(model, decay=0.985)

    best_key = None
    best_epoch = 0
    best_path = os.path.join(run_dir, "best_multiview_b2.pt")
    history: List[Dict[str, Any]] = []

    for ep in range(1, epochs + 1):
        model.train()
        loss_sum = 0.0
        seen = 0
        for batch in tr_loader:
            vf = batch["view_features"].to(device)
            s1_b = batch["s1_v0_bin"].to(device)
            s1_a = batch["s1_v0_aux"].to(device)
            yb = batch["target_suspicious"].to(device)
            yc = batch["class_index"].to(device)
            ci = batch["center_index"].to(device)

            optimizer.zero_grad(set_to_none=True)
            out = model(vf, stage1_v0_bin_logit=s1_b, stage1_v0_aux_logits=s1_a)
            losses = criterion(out["binary_logit"], out["aux_logits"], yb, yc, center_index=ci)
            losses["loss"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            ema.update(model)

            bs = int(vf.shape[0])
            loss_sum += float(losses["loss"].detach().item()) * bs
            seen += bs
        scheduler.step()

        ema.apply_to(model)
        val_m, val_pred_df, val_w = evaluate_multiview_aggregator(model, va_loader, val_df, device, aux_alpha=lcfg.inference_aux_fusion_alpha)
        ema.restore(model)

        key = v5_selection_key(val_m)
        history.append({
            "epoch": ep,
            "train_loss": loss_sum / max(seen, 1),
            "val_roc_auc": val_m["roc_auc"],
            "val_auc_MEL": val_m["auc_MEL_vs_lower"],
            "val_spec98_sim": val_m["spec98_simul"],
            "val_brier": val_m["brier"],
            "val_nll": val_m["log_loss"],
        })
        if best_key is None or key > best_key:
            best_key = key
            best_epoch = ep
            ema.apply_to(model)
            save_atomic_torch(
                {
                    "version": "ANDRY_V5_STAGE2_B2",
                    "epoch": ep,
                    "split_tag": split_tag,
                    "in_dim": in_dim,
                    "n_views": n_views,
                    "proj_dim": proj_dim,
                    "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                    "val_metrics": val_m,
                },
                best_path,
            )
            ema.restore(model)
            val_pred_df.to_csv(os.path.join(run_dir, "best_b2_val_predictions.csv"), index=False)
            save_atomic_json(val_m, os.path.join(run_dir, "best_b2_val_metrics.json"))
            attn_summary = summarize_view_attention_by_class(val_pred_df, val_w)
            save_atomic_json(attn_summary, os.path.join(run_dir, "view_attention_by_class.json"))

    pd.DataFrame(history).to_csv(os.path.join(run_dir, "b2_epoch_history.csv"), index=False)

    # Final Verifiable Harness check
    best_pred_df = pd.read_csv(os.path.join(run_dir, "best_b2_val_predictions.csv"))
    baseline = V3B_OOF_FUS50_TEMP_BASELINE
    if baseline_json and os.path.isfile(baseline_json):
        with open(baseline_json, "r", encoding="utf-8") as f:
            raw_b = json.load(f)
        baseline = raw_b.get("raw_metrics", raw_b)

    ver_report = evaluate_with_hard_gates(
        pred_df=best_pred_df,
        prob_col="p_fused",
        logit_col="z_fused",
        baseline=baseline,
        split_integrity=integrity,
    )
    save_atomic_json(ver_report, os.path.join(run_dir, "verification_report_b2.json"))

    if ledger_path:
        append_ledger_entry(
            ledger_path=ledger_path,
            experiment_name=f"V5_STAGE2_MULTIVIEW_B2__seed{seed}",
            stage="stage2_multiview_b2",
            split_tag=split_tag,
            verification_report=ver_report,
            checkpoint_path=best_path,
            splits_path=splits_csv,
            extra={"best_epoch": best_epoch, "features_npz": os.path.basename(features_npz)},
        )

    print("=" * 78)
    print(f"[STAGE-2 GATED MULTI-VIEW B2 | Best Ep {best_epoch} | Verdict={ver_report['verdict']}]")
    m = ver_report["raw_metrics"]
    c = ver_report["calibrated_metrics"]
    print(
        f"AUC={m['roc_auc']:.6f} | MEL={m['auc_MEL_vs_lower']:.6f} | "
        f"Sp98S={m['spec98_simul']:.4f} | CalBrier={c['brier']:.5f} | CalNLL={c['log_loss']:.5f}"
    )
    print("Hard Gates:", json.dumps(ver_report["hard_gates"]))
    print("=" * 78)
    return ver_report


def main():
    p = argparse.ArgumentParser(description="ANDRY V5 Stage-2 Gated Multi-View High-Res Tiling (B2)")
    sub = p.add_subparsers(dest="cmd", required=True)

    pe = sub.add_parser("extract", help="Extract 6-view native high-res features with frozen Stage-1 V5")
    pe.add_argument("--stage1-ckpt", required=True)
    pe.add_argument("--splits-csv", required=True)
    pe.add_argument("--splits-npz", required=True)
    pe.add_argument("--images-dir", required=True)
    pe.add_argument("--out-npz", required=True)
    pe.add_argument("--mode", default="ablation", choices=["ablation", "fold", "loco", "all"])
    pe.add_argument("--fold", type=int, default=1)
    pe.add_argument("--loco-center", default="BCN", choices=["BCN", "VIDIR", "MSK"])
    pe.add_argument("--batch-size", type=int, default=8)
    pe.add_argument("--num-workers", type=int, default=4)
    pe.add_argument("--precision", default="auto", choices=["auto", "bf16", "fp16", "fp32"])
    pe.add_argument("--include-locked-f5", action="store_true")
    pe.add_argument("--prebaked-cache", action="store_true")
    pe.add_argument("--resume-dir", default=None, help="Directory for atomic chunk checkpoints (defaults to <out_npz>_chunks)")
    pe.add_argument("--chunk-size", type=int, default=2000, help="Images per atomic resume chunk (default: 2000)")
    pe.add_argument("--keep-chunks", action="store_true", help="Keep chunk files after final .npz is written")

    pt = sub.add_parser("train", help="Train GatedMultiViewAggregator on cached 6-view features")
    pt.add_argument("--features-npz", required=True)
    pt.add_argument("--splits-csv", required=True)
    pt.add_argument("--splits-npz", required=True)
    pt.add_argument("--out-dir", required=True)
    pt.add_argument("--mode", default="ablation", choices=["ablation", "fold", "loco"])
    pt.add_argument("--fold", type=int, default=1)
    pt.add_argument("--loco-center", default="BCN", choices=["BCN", "VIDIR", "MSK"])
    pt.add_argument("--epochs", type=int, default=25)
    pt.add_argument("--batch-size", type=int, default=128)
    pt.add_argument("--lr", type=float, default=1e-3)
    pt.add_argument("--weight-decay", type=float, default=0.05)
    pt.add_argument("--proj-dim", type=int, default=512)
    pt.add_argument("--dropout", type=float, default=0.25)
    pt.add_argument("--view-drop-p", type=float, default=0.15)
    pt.add_argument("--site-prior-tau", type=float, default=0.75)
    pt.add_argument("--no-within-center-rank", action="store_true")
    pt.add_argument("--seed", type=int, default=20261216)
    pt.add_argument("--baseline-json", default=None)
    pt.add_argument("--ledger-path", default=None)

    args = p.parse_args()
    if args.cmd == "extract":
        extract_multiview_features(
            stage1_ckpt_path=args.stage1_ckpt,
            splits_csv=args.splits_csv,
            splits_npz=args.splits_npz,
            images_dir=args.images_dir,
            out_npz=args.out_npz,
            mode=args.mode,
            fold=args.fold,
            loco_center=args.loco_center,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            precision=args.precision,
            include_locked_f5=args.include_locked_f5,
            prebaked_cache=args.prebaked_cache,
            resume_dir=args.resume_dir,
            chunk_size=args.chunk_size,
            keep_chunks=args.keep_chunks,
        )
    elif args.cmd == "train":
        train_multiview_b2(
            features_npz=args.features_npz,
            splits_csv=args.splits_csv,
            splits_npz=args.splits_npz,
            out_dir=args.out_dir,
            mode=args.mode,
            fold=args.fold,
            loco_center=args.loco_center,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            weight_decay=args.weight_decay,
            proj_dim=args.proj_dim,
            dropout=args.dropout,
            view_drop_p=args.view_drop_p,
            site_prior_tau=args.site_prior_tau,
            within_center_mel_rank=not args.no_within_center_rank,
            seed=args.seed,
            baseline_json=args.baseline_json,
            ledger_path=args.ledger_path,
        )


if __name__ == "__main__":
    main()
