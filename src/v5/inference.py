#!/usr/bin/env python3
"""
GEMI V5 (Frozen V5.7b Cross-Architecture Ensemble) — Standalone Research Inference Module.

Research only. Not clinically validated. Not a medical device. Not for diagnosis or treatment.

Implements the exact frozen 11-step dermoscopic inference pipeline:
  1. RGB decoding (zero hospital/patient/device metadata used)
  2. Tight Optical FOV crop (strips real black dermatoscope borders; never masks full rectangles)
  3. Shades-of-Gray color constancy (Minkowski p=6, alpha=0.50, ignores black border & specular glare)
  4. Deterministic 6-view TTA (`d4_4_roi8020`: 4 D4 rotations x 0.20 + 2 guided lesion ROI zooms x 0.10)
  5. Canonical linear tensor normalization to [-1, +1] float32
  6. Live FP32 4-channel Beer-Lambert & DoG physical chromophore extraction inside nn.Module
     (Melanin, Hemoglobin/Erythema, Blue-White Veil scattering, 7x7 Micro-Texture DoG)
  7. Depthwise-separable chromophore Mini-CNN with learned gating
  8. Parallel dual-backbone encoding: MedSigLIP-448 LoRA (ViT) + ConvNeXtV2-Base @448 (CNN)
  9. Strict FP32 dual heads (binary suspicious + auxiliary 8-class) + weighted 6-view TTA pooling
 10. Binary/auxiliary logit fusion (50/50) + cross-architecture logit-space ensemble (50/50)
 11. Calibrated probability + inter-architecture disagreement diagnostic (|z_lora - z_convnext|)

Example CLI usage:
  python3 -m src.v5.inference --image path/to/dermoscopy.jpg
  python3 -m src.v5.inference --image path/to/dermoscopy.jpg --lora-ckpt ... --convnext-ckpt ...
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from PIL import Image

from .config import CLASS_ORDER, DANGER_CLASSES, DANGER_INDICES, V5ExperimentConfig
from .image_pipeline import DermoscopicTransform, get_tta_view_weights
from .metrics_and_calibration import CLIP_EPS

DEFAULT_HF_REPO_ID = "AndreaGemignani/GEMI-V5-SkinScanner"
CANONICAL_CKPT_FILES = {
    "lora": "weights/gemi_v5_lora.pt",
    "convnext": "weights/gemi_v5_convnext.pt",
}
CANONICAL_SHA256 = {
    "lora": "520d4bec1de414b26a77fe70f7b174e71837cbeb32ba9b11d138afff15f6706b",
    "convnext": "48d8394585bc01a606853c149377fe738f6b7be11a396d6e0f78c725dc9d1890",
}
FROZEN_ENSEMBLE_PROTOCOL = {
    "release": "GEMI_V5_SOURCE_FINAL_V1",
    "internal_build": "ANDRY_V57b_SOURCE_FINAL_V1",
    "fusion_mode": "logit",
    "weight_lora": 0.50,
    "weight_convnext": 0.50,
    "tta_mode": "d4_4_roi8020",
    "aux_alpha": 0.50,
    # Reference Lockbox Fold 5 Platt diagnostic parameters (source-domain ISIC2019; NOT a clinical threshold)
    "lockbox_platt_a": 1.0472225992191755,
    "lockbox_platt_b": 0.017200444183577905,
}
RESEARCH_DISCLAIMER = (
    "Research only. GEMI V5 is not clinically validated, is not a medical device, "
    "and must not be used for diagnosis or treatment."
)


def compute_sha256(path: str, chunk_bytes: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            buf = f.read(chunk_bytes)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def verify_checkpoint_sha256(path: str, expected_sha256: Optional[str]) -> str:
    actual = compute_sha256(path)
    if expected_sha256 is not None and actual.lower() != expected_sha256.lower():
        raise ValueError(
            f"SHA-256 mismatch for {path}: expected {expected_sha256}, got {actual}"
        )
    return actual


def _sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def _softmax_1d(logits: np.ndarray) -> np.ndarray:
    x = np.asarray(logits, dtype=np.float64)
    x = x - np.max(x)
    ex = np.exp(x)
    return ex / np.sum(ex)


def combine_expert_logits(
    z_bin_lora: float,
    z_aux_lora: Sequence[float],
    z_bin_convnext: float,
    z_aux_convnext: Sequence[float],
    weight_lora: float = 0.50,
    aux_alpha: float = 0.50,
    apply_lockbox_platt: bool = False,
) -> Dict[str, object]:
    """Pure NumPy/math implementation of Step 10-11 frozen cross-architecture fusion."""
    w_a = float(weight_lora)
    w_b = 1.0 - w_a
    za_a = np.asarray(z_aux_lora, dtype=np.float64)
    za_b = np.asarray(z_aux_convnext, dtype=np.float64)
    if za_a.shape != (len(CLASS_ORDER),) or za_b.shape != (len(CLASS_ORDER),):
        raise ValueError(f"Expected 8-class auxiliary logits, got {za_a.shape} and {za_b.shape}")

    def _expert_fused(z_bin: float, z_aux: np.ndarray) -> Tuple[float, np.ndarray]:
        q = _softmax_1d(z_aux)
        p_danger = float(np.clip(q[list(DANGER_INDICES)].sum(), CLIP_EPS, 1.0 - CLIP_EPS))
        z_aux_danger = math.log(p_danger / (1.0 - p_danger))
        z_fus = (1.0 - aux_alpha) * float(z_bin) + aux_alpha * z_aux_danger
        return z_fus, q

    z_fus_lora, q_lora = _expert_fused(z_bin_lora, za_a)
    z_fus_convnext, q_convnext = _expert_fused(z_bin_convnext, za_b)

    # Frozen 50/50 logit-space cross-architecture ensemble
    z_ens = w_a * z_fus_lora + w_b * z_fus_convnext
    z_aux_ens = w_a * za_a + w_b * za_b
    q_ens = _softmax_1d(z_aux_ens)

    p_suspicious_raw = _sigmoid(z_ens)
    if apply_lockbox_platt:
        z_cal = (
            FROZEN_ENSEMBLE_PROTOCOL["lockbox_platt_a"] * z_ens
            + FROZEN_ENSEMBLE_PROTOCOL["lockbox_platt_b"]
        )
        p_suspicious = _sigmoid(z_cal)
    else:
        p_suspicious = p_suspicious_raw

    disagreement_logit = abs(z_fus_lora - z_fus_convnext)
    top_idx = int(np.argmax(q_ens))
    class_probs = {c: float(q_ens[i]) for i, c in enumerate(CLASS_ORDER)}
    danger_mass = float(sum(class_probs[c] for c in DANGER_CLASSES))

    return {
        "model": "GEMI V5",
        "research_only": True,
        "disclaimer": RESEARCH_DISCLAIMER,
        "suspicious_probability": float(p_suspicious),
        "suspicious_probability_raw": float(p_suspicious_raw),
        "ensemble_logit": float(z_ens),
        "top_class": CLASS_ORDER[top_idx],
        "danger_class_mass": danger_mass,
        "class_probabilities": class_probs,
        "experts": {
            "lora_medsiglip": {
                "z_binary": float(z_bin_lora),
                "z_fused": float(z_fus_lora),
                "p_fused": float(_sigmoid(z_fus_lora)),
            },
            "convnextv2": {
                "z_binary": float(z_bin_convnext),
                "z_fused": float(z_fus_convnext),
                "p_fused": float(_sigmoid(z_fus_convnext)),
            },
        },
        "uncertainty": {
            "expert_logit_disagreement": float(disagreement_logit),
            "note": (
                "Higher |z_lora - z_convnext| indicates stronger cross-architecture "
                "disagreement (useful research signal for deferral/review)."
            ),
        },
    }


@dataclass
class LoadedExpert:
    name: str
    model: object
    transform: DermoscopicTransform
    config: V5ExperimentConfig
    sha256: str


class GEMIV5Ensemble:
    """Frozen GEMI V5 dual-backbone ensemble (MedSigLIP-448 LoRA + ConvNeXtV2-Base @448)."""

    def __init__(
        self,
        lora_ckpt_path: str,
        convnext_ckpt_path: str,
        device: Optional[str] = None,
        verify_sha256: bool = True,
        tta_mode: str = FROZEN_ENSEMBLE_PROTOCOL["tta_mode"],
        weight_lora: float = FROZEN_ENSEMBLE_PROTOCOL["weight_lora"],
    ) -> None:
        import torch
        from .model import build_v5_model

        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        use_bf16 = self.device.type == "cuda" and torch.cuda.is_bf16_supported()
        self.amp_dtype = (
            torch.bfloat16
            if use_bf16
            else (torch.float16 if self.device.type == "cuda" else torch.float32)
        )
        self.tta_mode = tta_mode
        self.weight_lora = float(weight_lora)
        self.view_weights = np.asarray(get_tta_view_weights(tta_mode), dtype=np.float64)

        self.lora = self._load_one(
            name="lora_medsiglip",
            ckpt_path=lora_ckpt_path,
            expected_sha=CANONICAL_SHA256["lora"] if verify_sha256 else None,
            build_fn=build_v5_model,
        )
        self.convnext = self._load_one(
            name="convnextv2",
            ckpt_path=convnext_ckpt_path,
            expected_sha=CANONICAL_SHA256["convnext"] if verify_sha256 else None,
            build_fn=build_v5_model,
        )

    def _load_one(
        self,
        name: str,
        ckpt_path: str,
        expected_sha: Optional[str],
        build_fn,
    ) -> LoadedExpert:
        import torch

        sha = verify_checkpoint_sha256(ckpt_path, expected_sha)
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        cfg = V5ExperimentConfig.from_dict(ckpt["config"])
        cfg.model.gradient_checkpointing = False
        model = build_fn(cfg.model, autocast_dtype=self.amp_dtype, device=self.device)
        model.load_trainable_state_dict(ckpt["trainable_state_dict"])
        model.to(self.device)
        model.eval()
        tf = DermoscopicTransform(cfg.image, is_train=False, skip_base_preprocess=False)
        return LoadedExpert(name=name, model=model, transform=tf, config=cfg, sha256=sha)

    @classmethod
    def from_pretrained(
        cls,
        repo_id: str = DEFAULT_HF_REPO_ID,
        token: Optional[str] = None,
        device: Optional[str] = None,
        verify_sha256: bool = True,
        revision: Optional[str] = None,
    ) -> "GEMIV5Ensemble":
        """Downloads and SHA-256-verifies both frozen GEMI V5 checkpoints from Hugging Face Hub."""
        from huggingface_hub import hf_hub_download

        lora_path = hf_hub_download(
            repo_id=repo_id,
            filename=CANONICAL_CKPT_FILES["lora"],
            token=token,
            revision=revision,
        )
        convnext_path = hf_hub_download(
            repo_id=repo_id,
            filename=CANONICAL_CKPT_FILES["convnext"],
            token=token,
            revision=revision,
        )
        return cls(
            lora_ckpt_path=lora_path,
            convnext_ckpt_path=convnext_path,
            device=device,
            verify_sha256=verify_sha256,
        )

    def _predict_single_expert(
        self,
        expert: LoadedExpert,
        image: Image.Image,
    ) -> Tuple[float, np.ndarray]:
        import torch

        views = expert.transform.build_tta_views(image, tta_mode=self.tta_mode)
        x = torch.stack(views, dim=0).to(self.device, non_blocking=True)
        with torch.no_grad():
            with torch.amp.autocast(
                "cuda", dtype=self.amp_dtype, enabled=self.device.type == "cuda"
            ):
                out = expert.model(x)
        zb = out["binary_logit"].float().cpu().numpy().reshape(-1)
        za = out["aux_logits"].float().cpu().numpy().reshape(len(self.view_weights), len(CLASS_ORDER))
        z_bin = float(np.sum(zb * self.view_weights))
        z_aux = np.sum(za * self.view_weights[:, None], axis=0)
        return z_bin, z_aux

    def predict(
        self,
        image: Union[str, os.PathLike, Image.Image],
        apply_lockbox_platt: bool = False,
    ) -> Dict[str, object]:
        """Runs deterministic 11-step GEMI V5 inference on one dermoscopic image."""
        if isinstance(image, Image.Image):
            im = image.convert("RGB")
        else:
            im = Image.open(image).convert("RGB")

        z_bin_lo, z_aux_lo = self._predict_single_expert(self.lora, im)
        z_bin_cn, z_aux_cn = self._predict_single_expert(self.convnext, im)
        result = combine_expert_logits(
            z_bin_lora=z_bin_lo,
            z_aux_lora=z_aux_lo,
            z_bin_convnext=z_bin_cn,
            z_aux_convnext=z_aux_cn,
            weight_lora=self.weight_lora,
            aux_alpha=FROZEN_ENSEMBLE_PROTOCOL["aux_alpha"],
            apply_lockbox_platt=apply_lockbox_platt,
        )
        result["protocol"] = {
            "tta_mode": self.tta_mode,
            "fusion_mode": "logit",
            "weight_lora": self.weight_lora,
            "weight_convnext": 1.0 - self.weight_lora,
            "lora_sha256": self.lora.sha256,
            "convnext_sha256": self.convnext.sha256,
        }
        return result


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="GEMI V5 — Frozen Dermoscopy Ensemble Inference (Research Only)"
    )
    parser.add_argument("--image", required=True, help="Path to a dermoscopic RGB image (JPEG/PNG/BMP)")
    parser.add_argument("--repo-id", default=DEFAULT_HF_REPO_ID, help="Hugging Face repo ID")
    parser.add_argument("--lora-ckpt", default=None, help="Optional local path to gemi_v5_lora.pt")
    parser.add_argument("--convnext-ckpt", default=None, help="Optional local path to gemi_v5_convnext.pt")
    parser.add_argument("--device", default=None, help="Device override (cuda or cpu)")
    parser.add_argument("--no-verify-sha256", action="store_true", help="Skip canonical SHA-256 verification")
    parser.add_argument("--apply-lockbox-platt", action="store_true", help="Apply ISIC2019 Lockbox Fold 5 Platt calibration")
    args = parser.parse_args(argv)

    if args.lora_ckpt and args.convnext_ckpt:
        ens = GEMIV5Ensemble(
            lora_ckpt_path=args.lora_ckpt,
            convnext_ckpt_path=args.convnext_ckpt,
            device=args.device,
            verify_sha256=not args.no_verify_sha256,
        )
    else:
        ens = GEMIV5Ensemble.from_pretrained(
            repo_id=args.repo_id,
            token=os.environ.get("HF_TOKEN"),
            device=args.device,
            verify_sha256=not args.no_verify_sha256,
        )

    res = ens.predict(args.image, apply_lockbox_platt=args.apply_lockbox_platt)
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
