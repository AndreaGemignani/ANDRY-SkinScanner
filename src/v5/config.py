"""Central immutable configuration and reproducibility locks for ANDRY / SkinScanner V5."""

from dataclasses import dataclass, field, asdict
from typing import Tuple, Dict, Any

# Pinned MedSigLIP-448 foundation commit SHA (verified 2026-12-12)
BASE_MODEL_ID = "google/medsiglip-448"
BASE_MODEL_REVISION = "9cea28a1a1195f665105faa6e8544c112fd960a4"

# Pinned ConvNeXtV2-Base-22k-384 continuous CNN backbone commit SHA (verified 2026-12-19)
CONVNEXTV2_MODEL_ID = "facebook/convnextv2-base-22k-384"
CONVNEXTV2_MODEL_REVISION = "53ec0af6e1bd11bf7eba3e9131d29b69625accf3"

# Verified canonical raw dataset SHA-256 digests
RAW_ISIC2019_ZIP_SHA256 = "de46e88b1919c525c78baadf183edf1506b39180748f71c7d68b657abe63d7e3"
RAW_ISIC2018_VAL_ZIP_SHA256 = "eb60089b1e64ea086cfab5da0d37f108d526da20174a0e9b8c5082372be057e7"

# Official 8-class dermoscopy taxonomy (order immutable across V3B and V5)
CLASS_ORDER: Tuple[str, ...] = ("MEL", "NV", "BCC", "AKIEC", "BKL", "DF", "VASC", "SCC")
CLASS_TO_INDEX: Dict[str, int] = {c: i for i, c in enumerate(CLASS_ORDER)}
DANGER_CLASSES: Tuple[str, ...] = ("MEL", "BCC", "AKIEC", "SCC")
LOWER_RISK_CLASSES: Tuple[str, ...] = ("NV", "BKL", "DF", "VASC")
DANGER_INDICES: Tuple[int, ...] = tuple(CLASS_TO_INDEX[c] for c in DANGER_CLASSES)
LOWER_INDICES: Tuple[int, ...] = tuple(CLASS_TO_INDEX[c] for c in LOWER_RISK_CLASSES)
MEL_INDEX: int = CLASS_TO_INDEX["MEL"]

# ISIC2019 clinical center taxonomy (for training-only center-conditional de-biasing)
CENTER_ORDER: Tuple[str, ...] = ("BCN", "VIDIR", "MSK")
CENTER_TO_INDEX: Dict[str, int] = {c: i for i, c in enumerate(CENTER_ORDER)}

# V5.7 sub-domain taxonomy: splits each center into histopathology (excised/referred) vs non-histopathology
# (e.g. VIDIR MoleMax serial follow-up = 0% malignancy) so CCLA never distorts VIDIR histopathology logits.
SUBDOMAIN_ORDER: Tuple[str, ...] = (
    "BCN_HISTO",
    "BCN_OTHER",
    "VIDIR_HISTO",
    "VIDIR_OTHER",
    "MSK_HISTO",
    "MSK_OTHER",
)
SUBDOMAIN_TO_INDEX: Dict[str, int] = {s: i for i, s in enumerate(SUBDOMAIN_ORDER)}

# MedSigLIP normalization constants (from preprocessor_config.json)
IMAGE_SIZE: int = 448
IMAGE_MEAN: Tuple[float, float, float] = (0.5, 0.5, 0.5)
IMAGE_STD: Tuple[float, float, float] = (0.5, 0.5, 0.5)


@dataclass
class ImagePipelineConfig:
    """Dermoscopy-specific optical, geometric, and color processing configuration."""
    image_size: int = IMAGE_SIZE
    # Geometry: "aspect_crop" (recommended), "aspect_pad_edge", or "squash_v3b" (control)
    geometry_mode: str = "aspect_crop"
    # Conservative black optical vignette trimmer (never clips lesion tissue)
    enable_border_crop: bool = True
    border_luma_threshold: int = 14
    border_min_preserved_ratio: float = 0.72
    # V5.5 Optical Standardization:
    # 1) Tight optical FOV crop fixes deep circular diaphragms (e.g. BCN images >60% black)
    #    safely down to 0.35 ONLY when all 4 outer edges are >=95% pitch black.
    enable_tight_optical_fov: bool = False
    deep_diaphragm_min_preserved_ratio: float = 0.35
    # 2) Optical standardization to the BCN format (circular lens field + black corners):
    #    native circular images (BCN) are left UNTOUCHED; rectangular full-frame images are
    #    center-squared and reduced to their inscribed circle (feather only OUTWARD 0.985->1.0,
    #    no tissue inside r<0.985 is lost). Applied once at base level, before crops/zoom/ROI.
    enable_canonical_circle_mask: bool = False
    canonical_circle_inner_r: float = 0.985
    canonical_circle_outer_r: float = 1.0
    # 3) Guided Lesion ROI zoom (secondary high-magnification opinion with healthy skin margin)
    roi_train_prob: float = 0.0
    roi_min_scale: float = 0.38
    roi_max_scale: float = 0.85
    roi_margin_factor: float = 1.80
    # Color constancy (Shades of Gray, Minkowski p=6); 0.0 = raw RGB, 1.0 = full constancy
    color_constancy_alpha: float = 0.0
    color_constancy_power: float = 6.0
    # Training augmentations (NO hue rotation, NO GaussianBlur, NO gray-filled ±15° corners!)
    enable_d4_symmetry: bool = True
    rrc_scale_min: float = 0.85
    rrc_scale_max: float = 1.00
    rrc_ratio_min: float = 0.95
    rrc_ratio_max: float = 1.05
    # Mild physical illuminant jitter (LED temperature / exposure only; hue strictly preserved)
    enable_illuminant_jitter: bool = True
    illuminant_jitter_p: float = 0.50
    illuminant_channel_gain_delta: float = 0.03
    illuminant_gamma_delta: float = 0.07
    illuminant_contrast_delta: float = 0.06
    # V5.7 Training-only synthetic dermoscopic artifact immunization (breaks ruler/corner/hair shortcuts)
    enable_artifact_aug: bool = False
    artifact_ruler_p: float = 0.30
    artifact_corner_vignette_p: float = 0.25
    artifact_hair_p: float = 0.20
    # Inference TTA: "none", "d4_4", "d4_8", "d4_4_multiscale", "d4_4_ms8020",
    # "d4_8_ms8020", "d4_4_roi8020", or "d4_8_roi8020"
    eval_tta_mode: str = "d4_4"
    multiscale_zoom_ratio: float = 0.78
    # Stage-2 Gated Multi-View B2 parameters (global + tight zoom + 2x2 high-res overlapping tiles)
    multiview_zoom_ratio: float = 0.65
    multiview_tile_overlap: float = 0.15


@dataclass
class ModelConfig:
    """V5/V5.5/V5.7 MedSigLIP-448 & ConvNeXtV2 architecture & unfreezing configuration."""
    backbone_family: str = "medsiglip"  # "medsiglip" or "convnextv2"
    base_model_id: str = BASE_MODEL_ID
    base_model_revision: str = BASE_MODEL_REVISION
    last_n_blocks: int = 6
    # CRITICAL V5 FIX: always unfreeze post_layernorm + vision.head (15.24M MAP attention pooler)!
    unfreeze_vision_pooler: bool = True
    # Pooling: "map_gated_spatial" (MAP pooler_output || Ilse GatedSpatialAttentionPool over spatial tokens) or "map_only"
    pool_mode: str = "map_gated_spatial"
    head_dropout: float = 0.25
    # Optional LoRA across frozen prefix blocks (0 = disabled, e.g. 8 or 16 = LoRA on frozen prefix blocks)
    lora_rank: int = 0
    lora_alpha: float = 32.0
    lora_dropout: float = 0.05
    # V5.5 Parallel Physical Chromophore & Micro-Texture CNN Branch (Beer-Lambert Melanin,
    # Hemoglobin/Erythema, Blue-White Dermal Scatter, High-Pass Micro-Texture DoG; strict FP32)
    enable_chromophore_branch: bool = False
    chromophore_dim: int = 256
    chromophore_input_size: int = 224
    chromophore_inner_r: float = 0.97
    chromophore_init_gate: float = 0.25
    # ConvNeXtV2 stage unfreezing (1..4; 4 = all 4 stages with stage-wise LLRD) & stochastic depth
    convnext_unfreeze_stages: int = 4
    convnext_drop_path_rate: float = 0.0
    # Always keep SafetyHead & losses in strict FP32 outside autocast (fixes Stage 12 vs 13 drift)
    force_fp32_head: bool = True
    # Gradient checkpointing to allow larger microbatches on T4/L4
    gradient_checkpointing: bool = False


@dataclass
class LossConfig:
    """V5/V5.7 safety-aligned multi-task loss configuration (all computed in FP32)."""
    # Primary 8-class Logit-Adjusted Cross-Entropy (eliminates heuristic q/w division)
    use_logit_adjustment: bool = True
    logit_adjust_tau: float = 0.50
    label_smoothing: float = 0.03
    # Center-Conditional Logit Adjustment (training-only prevalence offset; dropped at inference!)
    # Neutralizes base-rate shortcuts without needing hospital metadata at test time.
    site_prior_tau: float = 0.0
    # V5.7 Sub-domain CCLA: computes bounded prior offsets per (center, histopathology vs non-histo)
    # so VIDIR histopathology (36.6% pos) is NOT shifted by VIDIR MoleMax serial follow-up (0% pos).
    use_subdomain_ccla: bool = False
    subdomain_delta_clip: float = 1.15
    # Multi-task loss weights: L = w_aux * CE_LA + w_bin * BCE + w_rank * MEL_Ranking + w_border * BorderAttn
    aux_loss_weight: float = 1.00
    binary_loss_weight: float = 0.50
    # Pairwise MEL vs {NV, BKL, DF, VASC} softplus ranking loss
    mel_rank_weight: float = 0.15
    mel_rank_margin: float = 0.0
    # Extra emphasis on hard MEL vs BKL/DF pairs if > 1.0 (1.0 = natural frequency)
    mel_bkl_pair_weight: float = 1.0
    # V5.7 Confirmation-aware negative weighting in MEL ranking (focuses gradient on biopsied hard nevi
    # instead of easy MoleMax serial-imaging follow-up nevi)
    histo_neg_rank_weight: float = 1.0
    serial_neg_rank_weight: float = 1.0
    # Within-center MEL ranking prevents cross-center shortcutting (BCN MEL vs VIDIR NV)
    within_center_mel_rank: bool = False
    within_center_rank_mix: float = 0.75
    # V5.7 Soft penalty on spatial attention mass parked on the outermost 1-token image perimeter
    border_attn_penalty_weight: float = 0.0
    # Score fusion weight at inference: sigmoid((1-alpha)*logit(p_bin) + alpha*logit(s_aux))
    inference_aux_fusion_alpha: float = 0.50


@dataclass
class TrainConfig:
    """Training, optimization, regularization, and hardware execution configuration."""
    epochs: int = 6
    micro_batch_size: int = 16
    grad_accum_steps: int = 4  # Effective logical batch = 64 (~11.4 MEL/step for stable ranking loss)
    num_workers: int = 4
    seed: int = 20261215
    # Differential LR + Layerwise LR Decay across vision blocks
    head_lr: float = 3e-4
    pooler_lr: float = 1e-4
    vision_top_lr: float = 3e-5
    lora_lr: float = 1e-4
    chromophore_lr: float = 3e-4
    llrd_decay: float = 0.85
    # Separated weight decay (0.0 on biases, LayerNorm, probes, GeM p)
    weight_decay_2d: float = 0.05
    weight_decay_1d: float = 0.0
    warmup_fraction: float = 0.08
    final_lr_multiplier: float = 0.05
    grad_clip_norm: float = 1.0
    # Model EMA for smooth calibration & ranking stability
    use_ema: bool = True
    ema_decay: float = 0.996
    # Center-balanced sampling ("none", "center_sqrt", "center_equal") to mitigate BCN/VIDIR/MSK shortcut
    center_balance_mode: str = "none"
    # Precision: "auto" (bf16 on Ampere/Ada L4/A100, fp16 on Turing T4, fp32 on CPU)
    precision: str = "auto"
    # Strict domain governance locks (NON-NEGOTIABLE for V5 dermoscopy expert)
    allow_pad_training: bool = False
    allow_isic2018_val_training: bool = False


@dataclass
class V5ExperimentConfig:
    experiment_name: str = "V5_EXP1_POOLER_LLRD_LOSS"
    image: ImagePipelineConfig = field(default_factory=ImagePipelineConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    loss: LossConfig = field(default_factory=LossConfig)
    train: TrainConfig = field(default_factory=TrainConfig)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "V5ExperimentConfig":
        """Reconstructs a V5ExperimentConfig from a saved checkpoint dict, ignoring unknown legacy/future keys."""
        from dataclasses import fields

        def _load_sub(sub_cls, raw):
            if not isinstance(raw, dict):
                return sub_cls()
            valid = {f.name for f in fields(sub_cls)}
            return sub_cls(**{k: v for k, v in raw.items() if k in valid})

        return cls(
            experiment_name=str(data.get("experiment_name", "V5_LOADED")),
            image=_load_sub(ImagePipelineConfig, data.get("image")),
            model=_load_sub(ModelConfig, data.get("model")),
            loss=_load_sub(LossConfig, data.get("loss")),
            train=_load_sub(TrainConfig, data.get("train")),
        )
