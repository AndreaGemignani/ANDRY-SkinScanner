"""
ANDRY / SkinScanner V5 — MedSigLIP-448 Fine-Tuning Architecture.

Key architectural fixes over V3B (verified from Stage 11/12/13 code audit):
1. UNFREEZES `vision.post_layernorm` (2,304 params) AND `vision.head`
   (`SiglipMultiheadAttentionPoolingHead`, 15,238,352 params) in FP32 alongside
   the last N encoder blocks. In V3B both remained frozen in FP16 downstream of
   the trainable blocks.
2. Dual pooling option (`pool_mode="map_gated_spatial"`): combines MedSigLIP's
   1152-d learned attention `pooler_output` with a Gated Spatial Attention Pooler
   (Ilse et al.) over all 1,024 patch tokens (32x32 grid), preserving local
   melanoma micro-structures AND producing interpretable 32x32 attention maps
   for anti-shortcut auditing.
3. Optional pure-PyTorch LoRA injection across frozen prefix blocks (`lora_rank > 0`)
   with zero external `peft` dependency.
4. Strict FP32 execution of pooling projection and SafetyHead OUTSIDE `autocast`
   (eliminates Stage 12 FP16 vs Stage 13 FP32 numerical drift).
5. Layerwise LR Decay (LLRD) + separated weight decay (0.0 on biases, LayerNorm,
   probes) + lightweight ModelEMA tracking only trainable parameters.
"""

import copy
import functools
import math
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint as torch_ckpt

from .config import CLASS_ORDER, ModelConfig, TrainConfig


class LoRALinear(nn.Module):
    """Lightweight pure-PyTorch LoRA wrapper around an existing frozen nn.Linear."""

    def __init__(self, base_linear: nn.Linear, rank: int, alpha: float = 32.0, dropout: float = 0.05):
        super().__init__()
        self.base = base_linear
        for p in self.base.parameters():
            p.requires_grad = False
        self.rank = int(rank)
        self.scale = float(alpha) / float(rank)
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.lora_A = nn.Parameter(torch.empty(rank, base_linear.in_features, dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros(base_linear.out_features, rank, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base(x)
        delta = F.linear(F.linear(self.drop(x.float()), self.lora_A), self.lora_B) * self.scale
        return base_out + delta.to(base_out.dtype)


class GatedSpatialAttentionPool(nn.Module):
    """
    Ilse et al. Gated Attention Pooling over ViT spatial patch tokens (B, L, D).
    Numerically safe for zero-mean signed ViT tokens (unlike ReLU-domain GeM) and
    returns normalized (B, L) spatial weights for shortcut/localization auditing.
    """

    def __init__(self, dim: int, hidden_dim: int = 256, dropout: float = 0.15):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.attn_v = nn.Linear(dim, hidden_dim)
        self.attn_u = nn.Linear(dim, hidden_dim)
        self.drop = nn.Dropout(dropout)
        self.attn_w = nn.Linear(hidden_dim, 1)

    def forward(self, tokens: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # tokens: (B, L, D) in FP32
        h = self.norm(tokens)
        gated = torch.tanh(self.attn_v(h)) * torch.sigmoid(self.attn_u(h))
        scores = self.attn_w(self.drop(gated)).squeeze(-1)  # (B, L)
        weights = torch.softmax(scores, dim=1)
        pooled = torch.bmm(weights.unsqueeze(1), h).squeeze(1)  # (B, D)
        return pooled, weights


class _DepthwiseSepResBlock(nn.Module):
    """Continuous overlapping convolution block (no 14x14 ViT patch grid) with GroupNorm."""

    def __init__(self, in_ch: int, out_ch: int, stride: int = 2, dw_kernel: int = 5, groups_norm: int = 8):
        super().__init__()
        self.down = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=stride, padding=1, bias=False),
            nn.GroupNorm(min(groups_norm, out_ch), out_ch),
            nn.GELU(),
        )
        pad = dw_kernel // 2
        self.refine = nn.Sequential(
            nn.Conv2d(out_ch, out_ch, kernel_size=dw_kernel, stride=1, padding=pad, groups=out_ch, bias=False),
            nn.GroupNorm(min(groups_norm, out_ch), out_ch),
            nn.GELU(),
            nn.Conv2d(out_ch, out_ch, kernel_size=1, stride=1, padding=0, bias=False),
            nn.GroupNorm(min(groups_norm, out_ch), out_ch),
        )
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.down(x)
        return self.act(h + self.refine(h))


class PhysicalChromophoreBranch(nn.Module):
    """
    Deterministic Beer-Lambert dermoscopic optical decomposition + lightweight continuous CNN
    (strict FP32, batch-size-independent GroupNorm).

    Computes 4 physically grounded channels strictly inside the canonical optical aperture
    (r <= inner_r, avoiding any circular vignette rim ring) and normalizes each channel
    per image against healthy tissue baseline:
      ch0: Melanin optical density        (0.65 * OD_R + 0.35 * OD_B)
      ch1: Hemoglobin / Erythema index    (OD_G - 0.88 * OD_R)  -> pink amelanotic MEL & vessels
      ch2: Blue-White / Dermal scatter    (OD_R - OD_B)         -> deep melanin vs superficial
      ch3: Micro-Texture High-Pass (DoG)  (luma_OD - 7x7 blur)  -> pigment network, dots, BKL milia
    """

    def __init__(
        self,
        out_dim: int = 256,
        input_size: int = 224,
        inner_r: float = 0.88,
        init_gate: float = 0.25,
        dropout: float = 0.15,
    ):
        super().__init__()
        self.out_dim = int(out_dim)
        self.input_size = int(input_size)
        self.inner_r = float(inner_r)

        # Precompute smooth inner-circle mask strictly inside canonical_circle_inner_r (0.90)
        s = self.input_size
        coords = torch.linspace(-1.0, 1.0, s, dtype=torch.float32)
        yy, xx = torch.meshgrid(coords, coords, indexing="ij")
        rr = torch.sqrt(xx * xx + yy * yy)
        r_start = max(0.50, self.inner_r - 0.03)
        t = torch.clamp((rr - r_start) / max(self.inner_r - r_start, 1e-4), 0.0, 1.0)
        mask = 0.5 * (1.0 + torch.cos(math.pi * t))
        mask[rr <= r_start] = 1.0
        mask[rr >= self.inner_r] = 0.0
        self.register_buffer("inner_mask", mask.view(1, 1, s, s), persistent=False)

        self.stem = nn.Sequential(
            nn.Conv2d(4, 32, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(8, 32),
            nn.GELU(),
        )
        self.block1 = _DepthwiseSepResBlock(32, 64, stride=2, dw_kernel=5, groups_norm=8)
        self.block2 = _DepthwiseSepResBlock(64, 128, stride=2, dw_kernel=5, groups_norm=16)
        self.block3 = _DepthwiseSepResBlock(128, self.out_dim, stride=2, dw_kernel=3, groups_norm=16)
        self.pool = GatedSpatialAttentionPool(dim=self.out_dim, hidden_dim=max(64, self.out_dim // 2), dropout=dropout)
        # Learnable gentle residual gate so pretrained RGB backbone stays undisturbed at epoch 0
        self.gate = nn.Parameter(torch.tensor(float(init_gate), dtype=torch.float32))

    def extract_physical_maps(self, pixel_values: torch.Tensor) -> torch.Tensor:
        """Converts canonical [-1, 1] RGB tensor (B, 3, H, W) -> 4-channel FP32 physics maps (B, 4, S, S)."""
        x = pixel_values.float()
        if x.shape[-2] != self.input_size or x.shape[-1] != self.input_size:
            x = F.interpolate(x, size=(self.input_size, self.input_size), mode="bilinear", align_corners=False)

        rgb = ((x + 1.0) * 0.5).clamp(0.0, 1.0)
        r_ch = rgb[:, 0:1]
        g_ch = rgb[:, 1:2]
        b_ch = rgb[:, 2:3]

        od_r = -torch.log(r_ch + 0.02)
        od_g = -torch.log(g_ch + 0.02)
        od_b = -torch.log(b_ch + 0.02)

        ch_mel = 0.65 * od_r + 0.35 * od_b
        ch_hb = od_g - 0.88 * od_r
        ch_bwv = od_r - od_b
        luma_od = 0.30 * od_r + 0.70 * od_g
        luma_blur = F.avg_pool2d(luma_od, kernel_size=7, stride=1, padding=3)
        ch_tex = luma_od - luma_blur

        maps = torch.cat([ch_mel, ch_hb, ch_bwv, ch_tex], dim=1)  # (B, 4, S, S)

        # Valid tissue pixels strictly inside inner aperture & above black frame threshold
        imask = self.inner_mask.to(device=maps.device, dtype=torch.float32)
        bright_tissue = (rgb.max(dim=1, keepdim=True).values > 0.14).float()
        valid = imask * bright_tissue
        denom = valid.sum(dim=(2, 3), keepdim=True).clamp(min=1.0)

        mu = (maps * valid).sum(dim=(2, 3), keepdim=True) / denom
        var = (((maps - mu) ** 2) * valid).sum(dim=(2, 3), keepdim=True) / denom
        normed = ((maps - mu) / torch.sqrt(var + 1e-4)).clamp(-4.0, 4.0)
        return normed * imask

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            phys = self.extract_physical_maps(pixel_values)
        h = self.stem(phys)
        h = self.block1(h)
        h = self.block2(h)
        h = self.block3(h)  # (B, out_dim, S/16, S/16)
        tokens = h.flatten(2).transpose(1, 2)  # (B, L, out_dim)
        pooled, _ = self.pool(tokens)
        return pooled * self.gate


class V5SafetyHead(nn.Module):
    """Dual-head FP32 triage & 8-class head."""

    def __init__(self, in_dim: int, num_classes: int = len(CLASS_ORDER), dropout: float = 0.25):
        super().__init__()
        self.binary = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Dropout(dropout),
            nn.Linear(in_dim, 1),
        )
        self.aux = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Dropout(dropout),
            nn.Linear(in_dim, num_classes),
        )

    def forward(self, feat: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        binary_logit = self.binary(feat).squeeze(-1)
        aux_logits = self.aux(feat)
        return binary_logit, aux_logits


def get_vision_module(hf_model: nn.Module) -> nn.Module:
    if hasattr(hf_model, "vision_model"):
        return hf_model.vision_model
    return hf_model


def get_encoder_layers(vision: nn.Module) -> nn.ModuleList:
    if hasattr(vision, "encoder") and hasattr(vision.encoder, "layers"):
        return vision.encoder.layers
    if hasattr(vision, "vision_model") and hasattr(vision.vision_model, "encoder"):
        return vision.vision_model.encoder.layers
    raise RuntimeError("Cannot locate MedSigLIP vision encoder layers.")


def _inject_lora_in_block(block: nn.Module, rank: int, alpha: float, dropout: float) -> int:
    injected = 0
    if hasattr(block, "self_attn"):
        attn = block.self_attn
        for proj_name in ("q_proj", "k_proj", "v_proj", "out_proj"):
            if hasattr(attn, proj_name):
                mod = getattr(attn, proj_name)
                if isinstance(mod, nn.Linear):
                    setattr(attn, proj_name, LoRALinear(mod, rank=rank, alpha=alpha, dropout=dropout))
                    injected += 1
    return injected


class ANDRYV5Model(nn.Module):
    """
    Complete V5 Dermoscopy Expert built on pinned google/medsiglip-448.
    Exposes clean `set_train_mode()` so frozen prefix always stays in eval()
    while trainable blocks, post_layernorm, vision.head, spatial pooler, and
    SafetyHead are in train().
    """

    def __init__(self, vision_backbone: nn.Module, cfg: ModelConfig, hidden_dim: int = 1152):
        super().__init__()
        self.cfg = cfg
        self.vision = get_vision_module(vision_backbone)
        self.hidden_dim = int(hidden_dim)

        # Configure freezing / unfreezing
        self.layers = get_encoder_layers(self.vision)
        n_layers = len(self.layers)
        if cfg.last_n_blocks < 0 or cfg.last_n_blocks > n_layers:
            raise ValueError(f"Invalid last_n_blocks={cfg.last_n_blocks} for {n_layers} layers.")

        # 1. Freeze everything first
        for p in self.vision.parameters():
            p.requires_grad = False

        # 2. Optional LoRA on frozen prefix blocks
        self.lora_modules_count = 0
        prefix_end = n_layers - cfg.last_n_blocks
        if cfg.lora_rank > 0:
            for idx in range(prefix_end):
                self.lora_modules_count += _inject_lora_in_block(
                    self.layers[idx], cfg.lora_rank, cfg.lora_alpha, cfg.lora_dropout
                )

        # 3. Unfreeze last_n encoder blocks in FP32
        for layer in self.layers[prefix_end:]:
            layer.float()
            for p in layer.parameters():
                p.requires_grad = True

        # 4. CRITICAL V5 FIX: Unfreeze post_layernorm + vision.head (MAP attention pooler) in FP32
        self.unfrozen_pooler_modules: List[nn.Module] = []
        if cfg.unfreeze_vision_pooler:
            for attr in ("post_layernorm", "head"):
                if hasattr(self.vision, attr) and getattr(self.vision, attr) is not None:
                    mod = getattr(self.vision, attr)
                    mod.float()
                    for p in mod.parameters():
                        p.requires_grad = True
                    self.unfrozen_pooler_modules.append(mod)

        self._encoder_module = getattr(self.vision, "encoder", None)
        if cfg.gradient_checkpointing:
            if self._encoder_module is not None:
                self._encoder_module.gradient_checkpointing = True
                self._encoder_module._gradient_checkpointing_func = functools.partial(
                    torch_ckpt.checkpoint, use_reentrant=False
                )
            elif hasattr(vision_backbone, "activation_checkpointing_enable"):
                vision_backbone.activation_checkpointing_enable(
                    gradient_checkpointing_kwargs={"use_reentrant": False}
                )
            elif hasattr(vision_backbone, "gradient_checkpointing_enable"):
                try:
                    vision_backbone.gradient_checkpointing_enable(
                        gradient_checkpointing_kwargs={"use_reentrant": False}
                    )
                except TypeError:
                    vision_backbone.gradient_checkpointing_enable()

        # 5. Spatial pooler + optional Physical Chromophore Branch + dual SafetyHead (always FP32)
        if cfg.pool_mode == "map_gated_spatial":
            self.spatial_pooler = GatedSpatialAttentionPool(dim=self.hidden_dim, hidden_dim=256, dropout=0.15)
            head_in_dim = self.hidden_dim * 2
        elif cfg.pool_mode == "map_only":
            self.spatial_pooler = None
            head_in_dim = self.hidden_dim
        else:
            raise ValueError(f"Unknown pool_mode: {cfg.pool_mode}")

        if cfg.enable_chromophore_branch:
            self.chromophore_branch = PhysicalChromophoreBranch(
                out_dim=cfg.chromophore_dim,
                input_size=cfg.chromophore_input_size,
                inner_r=cfg.chromophore_inner_r,
                init_gate=cfg.chromophore_init_gate,
                dropout=0.15,
            )
            head_in_dim += int(cfg.chromophore_dim)
        else:
            self.chromophore_branch = None

        self.safety_head = V5SafetyHead(
            in_dim=head_in_dim,
            num_classes=len(CLASS_ORDER),
            dropout=cfg.head_dropout,
        )

    def cast_frozen_prefix(self, dtype: torch.dtype):
        """Casts ONLY frozen parameters of the vision prefix to `dtype` (fp16 or bf16)."""
        n_layers = len(self.layers)
        prefix_end = n_layers - self.cfg.last_n_blocks
        if hasattr(self.vision, "embeddings"):
            self.vision.embeddings.to(dtype=dtype)
        for idx in range(prefix_end):
            for name, mod in self.layers[idx].named_modules():
                if isinstance(mod, LoRALinear):
                    mod.base.to(dtype=dtype)
                    mod.lora_A.data = mod.lora_A.data.float()
                    mod.lora_B.data = mod.lora_B.data.float()
                elif len(list(mod.children())) == 0:
                    # Leaf module not inside LoRA
                    if all(not p.requires_grad for p in mod.parameters()):
                        mod.to(dtype=dtype)
        # Guarantee trainable tail, pooler, spatial pooler, chromophore branch, and safety head remain FP32
        for layer in self.layers[prefix_end:]:
            layer.float()
        for mod in self.unfrozen_pooler_modules:
            mod.float()
        if self.spatial_pooler is not None:
            self.spatial_pooler.float()
        if self.chromophore_branch is not None:
            self.chromophore_branch.float()
        self.safety_head.float()

    def set_train_mode(self):
        """Keeps frozen prefix in eval() while activating train() on all trainable modules."""
        self.vision.eval()
        if self.cfg.gradient_checkpointing and self._encoder_module is not None:
            # Direct attribute assignment enables encoder gradient checkpointing without
            # recursing .train(True) into frozen prefix dropouts/norms.
            self._encoder_module.training = True
        n_layers = len(self.layers)
        prefix_end = n_layers - self.cfg.last_n_blocks
        if self.cfg.lora_rank > 0:
            for idx in range(prefix_end):
                for m in self.layers[idx].modules():
                    if isinstance(m, LoRALinear):
                        m.drop.train()
        for layer in self.layers[prefix_end:]:
            layer.train()
        for mod in self.unfrozen_pooler_modules:
            mod.train()
        if self.spatial_pooler is not None:
            self.spatial_pooler.train()
        if self.chromophore_branch is not None:
            self.chromophore_branch.train()
        self.safety_head.train()

    def set_eval_mode(self):
        self.eval()

    def forward(self, pixel_values: torch.Tensor, return_attention: bool = False) -> Dict[str, torch.Tensor]:
        outputs = self.vision(pixel_values=pixel_values, return_dict=True)
        pooler_out = outputs.pooler_output
        if pooler_out is None:
            pooler_out = outputs.last_hidden_state.mean(dim=1)

        # STRICT FP32 HEAD CONTRACT: outside autocast regardless of caller autocast context
        device_type = pixel_values.device.type if pixel_values.device.type in ("cuda", "cpu") else "cpu"
        with torch.autocast(device_type=device_type, enabled=False):
            p32 = pooler_out.float()
            attn_weights = None
            parts = [p32]
            if self.spatial_pooler is not None:
                tokens32 = outputs.last_hidden_state.float()
                sp32, attn_weights = self.spatial_pooler(tokens32)
                parts.append(sp32)
            if self.chromophore_branch is not None:
                ch32 = self.chromophore_branch(pixel_values)
                parts.append(ch32)
            feat = torch.cat(parts, dim=-1) if len(parts) > 1 else parts[0]
            binary_logit, aux_logits = self.safety_head(feat)

        res = {
            "binary_logit": binary_logit,
            "aux_logits": aux_logits,
            "embedding": p32,
            "fused_feature": feat,
        }
        if return_attention and attn_weights is not None:
            res["spatial_attention"] = attn_weights
        return res

    def trainable_state_dict(self) -> Dict[str, torch.Tensor]:
        """Saves ONLY trainable parameters (~420MB for LAST6+HEAD instead of full 1.7GB)."""
        trainable_names = {n for n, p in self.named_parameters() if p.requires_grad}
        return {k: v.detach().cpu() for k, v in self.state_dict().items() if k in trainable_names}

    def load_trainable_state_dict(self, state: Dict[str, torch.Tensor]) -> None:
        current = self.state_dict()
        missing = [k for k in state if k not in current]
        if missing:
            raise RuntimeError(f"Trainable checkpoint keys not found in V5 model: {missing[:5]}")
        current.update(state)
        self.load_state_dict(current, strict=False)

    def parameter_audit(self) -> Dict[str, int]:
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        pooler_tr = sum(
            p.numel() for m in self.unfrozen_pooler_modules for p in m.parameters() if p.requires_grad
        )
        head_tr = sum(p.numel() for p in self.safety_head.parameters() if p.requires_grad)
        sp_tr = (
            sum(p.numel() for p in self.spatial_pooler.parameters() if p.requires_grad)
            if self.spatial_pooler is not None
            else 0
        )
        ch_tr = (
            sum(p.numel() for p in self.chromophore_branch.parameters() if p.requires_grad)
            if self.chromophore_branch is not None
            else 0
        )
        lora_tr = sum(
            p.numel()
            for n, p in self.named_parameters()
            if p.requires_grad and (".lora_A" in n or ".lora_B" in n)
        )
        return {
            "total_params": int(total),
            "trainable_params": int(trainable),
            "trainable_pooler_params": int(pooler_tr),
            "trainable_spatial_pooler_params": int(sp_tr),
            "trainable_chromophore_params": int(ch_tr),
            "trainable_safety_head_params": int(head_tr),
            "trainable_lora_params": int(lora_tr),
            "trainable_encoder_params": int(trainable - pooler_tr - head_tr - sp_tr - ch_tr - lora_tr),
        }


class ANDRYV5ConvNeXtModel(nn.Module):
    """
    Continuous Convolutional Dermoscopy Expert built on pinned ConvNeXtV2-Base-22k-384.
    Zero 14x14 ViT checkerboard cuts: overlapping 7x7 depthwise convolutions + Global Response
    Normalization preserve fine capillaries, pigment network meshes, and BKL milia cysts.

    Accepts the exact same canonical [-1, 1] RGB tensor contract as ANDRYV5Model and re-normalizes
    to ImageNet mean/std internally on GPU while feeding raw reflectance to PhysicalChromophoreBranch.
    """

    def __init__(self, vision_backbone: nn.Module, cfg: ModelConfig, hidden_dim: Optional[int] = None):
        super().__init__()
        self.cfg = cfg
        self.vision = vision_backbone
        if hidden_dim is None:
            if hasattr(vision_backbone, "config") and hasattr(vision_backbone.config, "hidden_sizes"):
                hidden_dim = int(vision_backbone.config.hidden_sizes[-1])
            else:
                hidden_dim = 1024
        self.hidden_dim = int(hidden_dim)

        # Register ImageNet normalization buffers for GPU-side conversion from canonical [-1, 1]
        self.register_buffer(
            "imnet_mean", torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(1, 3, 1, 1), persistent=False
        )
        self.register_buffer(
            "imnet_std", torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(1, 3, 1, 1), persistent=False
        )

        # Locate stages (4 hierarchical CNN stages in ConvNextV2Model)
        self.layers = self.vision.encoder.stages
        n_stages = len(self.layers)
        unfreeze_n = max(1, min(int(cfg.convnext_unfreeze_stages), n_stages))
        self.prefix_end = n_stages - unfreeze_n

        for p in self.vision.parameters():
            p.requires_grad = False

        # If all 4 stages are unfrozen, also unfreeze embeddings stem with lowest LLRD LR
        if unfreeze_n >= n_stages and hasattr(self.vision, "embeddings"):
            self.vision.embeddings.float()
            for p in self.vision.embeddings.parameters():
                p.requires_grad = True

        for stage in self.layers[self.prefix_end:]:
            stage.float()
            for p in stage.parameters():
                p.requires_grad = True

        self.unfrozen_pooler_modules: List[nn.Module] = []
        if hasattr(self.vision, "layernorm") and self.vision.layernorm is not None:
            self.vision.layernorm.float()
            for p in self.vision.layernorm.parameters():
                p.requires_grad = True
            self.unfrozen_pooler_modules.append(self.vision.layernorm)

        # Spatial pooler over continuous (H/32 x W/32) feature grid (14x14 = 196 tokens at 448px)
        if cfg.pool_mode == "map_gated_spatial":
            self.spatial_pooler = GatedSpatialAttentionPool(dim=self.hidden_dim, hidden_dim=256, dropout=0.15)
            head_in_dim = self.hidden_dim * 2
        elif cfg.pool_mode == "map_only":
            self.spatial_pooler = None
            head_in_dim = self.hidden_dim
        else:
            raise ValueError(f"Unknown pool_mode: {cfg.pool_mode}")

        if cfg.enable_chromophore_branch:
            self.chromophore_branch = PhysicalChromophoreBranch(
                out_dim=cfg.chromophore_dim,
                input_size=cfg.chromophore_input_size,
                inner_r=cfg.chromophore_inner_r,
                init_gate=cfg.chromophore_init_gate,
                dropout=0.15,
            )
            head_in_dim += int(cfg.chromophore_dim)
        else:
            self.chromophore_branch = None

        self.safety_head = V5SafetyHead(
            in_dim=head_in_dim,
            num_classes=len(CLASS_ORDER),
            dropout=cfg.head_dropout,
        )

    def cast_frozen_prefix(self, dtype: torch.dtype):
        """Keeps all trainable ConvNeXtV2 weights in FP32 master precision for AMP stability."""
        if self.prefix_end > 0 and hasattr(self.vision, "embeddings"):
            self.vision.embeddings.to(dtype=dtype)
        for idx in range(self.prefix_end):
            self.layers[idx].to(dtype=dtype)
        for stage in self.layers[self.prefix_end:]:
            stage.float()
        for mod in self.unfrozen_pooler_modules:
            mod.float()
        if self.spatial_pooler is not None:
            self.spatial_pooler.float()
        if self.chromophore_branch is not None:
            self.chromophore_branch.float()
        self.safety_head.float()

    def set_train_mode(self):
        self.train(True)
        self.vision.eval()
        if self.prefix_end == 0 and hasattr(self.vision, "embeddings"):
            self.vision.embeddings.train()
        for stage in self.layers[self.prefix_end:]:
            stage.train()
        for mod in self.unfrozen_pooler_modules:
            mod.train()
        if self.spatial_pooler is not None:
            self.spatial_pooler.train()
        if self.chromophore_branch is not None:
            self.chromophore_branch.train()
        self.safety_head.train()

    def set_eval_mode(self):
        self.eval()

    def forward(self, pixel_values: torch.Tensor, return_attention: bool = False) -> Dict[str, torch.Tensor]:
        # Convert canonical [-1, 1] RGB -> [0, 1] -> ImageNet normalization for ConvNeXtV2
        rgb01 = ((pixel_values.float() + 1.0) * 0.5).clamp(0.0, 1.0)
        mean = self.imnet_mean.to(device=rgb01.device, dtype=rgb01.dtype)
        std = self.imnet_std.to(device=rgb01.device, dtype=rgb01.dtype)
        x_imnet = ((rgb01 - mean) / std).to(dtype=pixel_values.dtype)

        if self.cfg.gradient_checkpointing and self.training and torch.is_grad_enabled():
            # Native stage-level checkpointing (HF ConvNextV2Model lacks gradient_checkpointing_enable).
            # Keep frozen prefix (embeddings + stages[:prefix_end]) in no_grad to save VRAM and
            # avoid checkpointing stages with zero trainable parameters.
            if self.prefix_end > 0:
                with torch.no_grad():
                    h = self.vision.embeddings(x_imnet)
                    for idx in range(self.prefix_end):
                        h = self.layers[idx](h)
                for idx in range(self.prefix_end, len(self.layers)):
                    h = torch_ckpt.checkpoint(self.layers[idx], h, use_reentrant=False)
            else:
                h = self.vision.embeddings(x_imnet)
                for stage in self.layers:
                    h = torch_ckpt.checkpoint(stage, h, use_reentrant=False)
            last_map = h
            pooler_out = (
                self.vision.layernorm(last_map.mean(dim=(-2, -1)))
                if hasattr(self.vision, "layernorm") and self.vision.layernorm is not None
                else last_map.mean(dim=(-2, -1))
            )
        else:
            outputs = self.vision(pixel_values=x_imnet, return_dict=True)
            last_map = outputs.last_hidden_state  # (B, C, H_f, W_f)
            pooler_out = outputs.pooler_output
            if pooler_out is None:
                pooler_out = last_map.mean(dim=(-2, -1))

        device_type = pixel_values.device.type if pixel_values.device.type in ("cuda", "cpu") else "cpu"
        with torch.autocast(device_type=device_type, enabled=False):
            p32 = pooler_out.float()
            attn_weights = None
            parts = [p32]
            if self.spatial_pooler is not None:
                tokens32 = last_map.float().flatten(2).transpose(1, 2)  # (B, H_f*W_f, C)
                sp32, attn_weights = self.spatial_pooler(tokens32)
                parts.append(sp32)
            if self.chromophore_branch is not None:
                ch32 = self.chromophore_branch(pixel_values)
                parts.append(ch32)
            feat = torch.cat(parts, dim=-1) if len(parts) > 1 else parts[0]
            binary_logit, aux_logits = self.safety_head(feat)

        res = {
            "binary_logit": binary_logit,
            "aux_logits": aux_logits,
            "embedding": p32,
            "fused_feature": feat,
        }
        if return_attention and attn_weights is not None:
            res["spatial_attention"] = attn_weights
        return res

    def trainable_state_dict(self) -> Dict[str, torch.Tensor]:
        trainable_names = {n for n, p in self.named_parameters() if p.requires_grad}
        return {k: v.detach().cpu() for k, v in self.state_dict().items() if k in trainable_names}

    def load_trainable_state_dict(self, state: Dict[str, torch.Tensor]) -> None:
        current = self.state_dict()
        missing = [k for k in state if k not in current]
        if missing:
            raise RuntimeError(f"Trainable checkpoint keys not found in ConvNeXtV2 model: {missing[:5]}")
        current.update(state)
        self.load_state_dict(current, strict=False)

    def parameter_audit(self) -> Dict[str, int]:
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        pooler_tr = sum(
            p.numel() for m in self.unfrozen_pooler_modules for p in m.parameters() if p.requires_grad
        )
        head_tr = sum(p.numel() for p in self.safety_head.parameters() if p.requires_grad)
        sp_tr = (
            sum(p.numel() for p in self.spatial_pooler.parameters() if p.requires_grad)
            if self.spatial_pooler is not None
            else 0
        )
        ch_tr = (
            sum(p.numel() for p in self.chromophore_branch.parameters() if p.requires_grad)
            if self.chromophore_branch is not None
            else 0
        )
        return {
            "total_params": int(total),
            "trainable_params": int(trainable),
            "trainable_pooler_params": int(pooler_tr),
            "trainable_spatial_pooler_params": int(sp_tr),
            "trainable_chromophore_params": int(ch_tr),
            "trainable_safety_head_params": int(head_tr),
            "trainable_lora_params": 0,
            "trainable_encoder_params": int(trainable - pooler_tr - head_tr - sp_tr - ch_tr),
        }


def build_v5_model(
    cfg: ModelConfig,
    autocast_dtype: torch.dtype,
    device: torch.device,
) -> nn.Module:
    """Unified factory loading either pinned MedSigLIP-448 (ViT) or ConvNeXtV2-Base (CNN)."""
    from transformers import AutoModel

    family = getattr(cfg, "backbone_family", "medsiglip")
    if family == "medsiglip":
        hf_backbone = AutoModel.from_pretrained(
            cfg.base_model_id,
            revision=cfg.base_model_revision,
            dtype=autocast_dtype if device.type == "cuda" else torch.float32,
        )
        model = ANDRYV5Model(hf_backbone, cfg, hidden_dim=1152).to(device)
        if device.type == "cuda" and autocast_dtype in (torch.float16, torch.bfloat16):
            model.cast_frozen_prefix(autocast_dtype)
        return model
    if family == "convnextv2":
        # Load ConvNeXtV2 in FP32 master weights (89M params -> 356MB) for exact AMP updates
        extra_kwargs = {}
        dp = float(getattr(cfg, "convnext_drop_path_rate", 0.0) or 0.0)
        if dp > 0.0:
            extra_kwargs["drop_path_rate"] = dp
        hf_backbone = AutoModel.from_pretrained(
            cfg.base_model_id,
            revision=cfg.base_model_revision,
            dtype=torch.float32,
            **extra_kwargs,
        )
        model = ANDRYV5ConvNeXtModel(hf_backbone, cfg).to(device)
        if device.type == "cuda" and autocast_dtype in (torch.float16, torch.bfloat16):
            model.cast_frozen_prefix(autocast_dtype)
        return model
    raise ValueError(f"Unknown backbone_family: {family}")


def _is_no_decay_param(name: str, param: torch.Tensor) -> bool:
    if param.ndim < 2:
        return True
    lname = name.lower()
    if any(k in lname for k in ("bias", "layernorm", "layer_norm", "norm", "probe", "position_embedding", "grn", "gamma", "beta", "gate")):
        return True
    return False


def build_v5_optimizer_param_groups(model: nn.Module, train_cfg: TrainConfig) -> List[Dict]:
    """
    Constructs AdamW parameter groups with:
      - Layerwise LR Decay (LLRD) across ViT encoder layers OR ConvNeXtV2 stages
      - Dedicated lora_lr for frozen-prefix LoRA adapters
      - Dedicated chromophore_lr for PhysicalChromophoreBranch
      - Dedicated pooler_lr for vision.post_layernorm + vision.head / vision.layernorm
      - Dedicated head_lr for spatial_pooler + safety_head
      - Zero weight decay on all 1D / bias / LayerNorm / GRN / gate / probe parameters
    """
    n_layers = len(model.layers)
    grouped: Dict[Tuple[float, float, str], List[torch.nn.Parameter]] = {}

    def add(lr: float, wd: float, tag: str, p: torch.nn.Parameter):
        grouped.setdefault((lr, wd, tag), []).append(p)

    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        wd = train_cfg.weight_decay_1d if _is_no_decay_param(name, p) else train_cfg.weight_decay_2d

        if name.startswith("safety_head.") or name.startswith("spatial_pooler."):
            add(train_cfg.head_lr, wd, "head", p)
        elif name.startswith("chromophore_branch."):
            add(train_cfg.chromophore_lr, wd, "chromophore", p)
        elif (
            name.startswith("vision.head.")
            or name.startswith("vision.post_layernorm.")
            or name.startswith("vision.layernorm.")
        ):
            add(train_cfg.pooler_lr, wd, "vision_pooler", p)
        elif ".lora_A" in name or ".lora_B" in name:
            add(train_cfg.lora_lr, wd, "lora_prefix", p)
        elif ".stages." in name:
            after = name.split(".stages.", 1)[1]
            stage_idx = int(after.split(".", 1)[0])
            depth_from_top = max(0, (n_layers - 1) - stage_idx)
            lr = train_cfg.vision_top_lr * (train_cfg.llrd_decay ** depth_from_top)
            add(lr, wd, f"stage_{stage_idx}", p)
        elif name.startswith("vision.embeddings."):
            lr = train_cfg.vision_top_lr * (train_cfg.llrd_decay ** n_layers)
            add(lr, wd, "embeddings", p)
        elif ".layers." in name:
            # Extract layer index after ".layers."
            after = name.split(".layers.", 1)[1]
            layer_idx = int(after.split(".", 1)[0])
            depth_from_top = max(0, (n_layers - 1) - layer_idx)
            lr = train_cfg.vision_top_lr * (train_cfg.llrd_decay ** depth_from_top)
            add(lr, wd, f"encoder_L{layer_idx}", p)
        else:
            add(train_cfg.vision_top_lr, wd, "vision_other", p)

    param_groups = []
    for (lr, wd, tag), params in sorted(grouped.items(), key=lambda kv: (-kv[0][0], kv[0][2])):
        param_groups.append({
            "params": params,
            "lr": float(lr),
            "weight_decay": float(wd),
            "group_name": f"{tag}_{'wd' if wd > 0 else 'nowd'}",
        })
    return param_groups


class ModelEMA:
    """Lightweight EMA tracking ONLY trainable parameters (zero extra frozen-prefix VRAM)."""

    def __init__(self, model: ANDRYV5Model, decay: float = 0.996):
        self.decay = float(decay)
        self.num_updates = 0
        self.shadow: Dict[str, torch.Tensor] = {
            n: p.detach().clone().float()
            for n, p in model.named_parameters()
            if p.requires_grad
        }
        self._backup: Optional[Dict[str, torch.Tensor]] = None

    @torch.no_grad()
    def update(self, model: ANDRYV5Model):
        self.num_updates += 1
        # Warmup EMA decay smoothly during early steps
        d = min(self.decay, (1.0 + self.num_updates) / (10.0 + self.num_updates))
        for n, p in model.named_parameters():
            if p.requires_grad and n in self.shadow:
                self.shadow[n].mul_(d).add_(p.detach().float(), alpha=1.0 - d)

    @torch.no_grad()
    def apply_to(self, model: ANDRYV5Model):
        self._backup = {}
        for n, p in model.named_parameters():
            if p.requires_grad and n in self.shadow:
                self._backup[n] = p.detach().clone()
                p.data.copy_(self.shadow[n].to(device=p.device, dtype=p.dtype))

    @torch.no_grad()
    def restore(self, model: ANDRYV5Model):
        if self._backup is None:
            return
        for n, p in model.named_parameters():
            if n in self._backup:
                p.data.copy_(self._backup[n])
        self._backup = None

    def state_dict(self) -> Dict:
        return {
            "decay": self.decay,
            "num_updates": self.num_updates,
            "shadow": {k: v.cpu() for k, v in self.shadow.items()},
        }

    def load_state_dict(self, state: Dict, device: torch.device):
        self.decay = float(state["decay"])
        self.num_updates = int(state["num_updates"])
        self.shadow = {k: v.to(device=device, dtype=torch.float32) for k, v in state["shadow"].items()}
