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
            if hasattr(vision_backbone, "gradient_checkpointing_enable"):
                try:
                    vision_backbone.gradient_checkpointing_enable(
                        gradient_checkpointing_kwargs={"use_reentrant": False}
                    )
                except TypeError:
                    vision_backbone.gradient_checkpointing_enable()
            if self._encoder_module is not None:
                self._encoder_module.gradient_checkpointing = True
                self._encoder_module._gradient_checkpointing_func = functools.partial(
                    torch_ckpt.checkpoint, use_reentrant=False
                )

        # 5. Spatial pooler + dual SafetyHead (always FP32)
        if cfg.pool_mode == "map_gated_spatial":
            self.spatial_pooler = GatedSpatialAttentionPool(dim=self.hidden_dim, hidden_dim=256, dropout=0.15)
            head_in_dim = self.hidden_dim * 2
        elif cfg.pool_mode == "map_only":
            self.spatial_pooler = None
            head_in_dim = self.hidden_dim
        else:
            raise ValueError(f"Unknown pool_mode: {cfg.pool_mode}")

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
        # Guarantee trainable tail, pooler, spatial pooler, and safety head remain FP32
        for layer in self.layers[prefix_end:]:
            layer.float()
        for mod in self.unfrozen_pooler_modules:
            mod.float()
        if self.spatial_pooler is not None:
            self.spatial_pooler.float()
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
            if self.spatial_pooler is not None:
                tokens32 = outputs.last_hidden_state.float()
                sp32, attn_weights = self.spatial_pooler(tokens32)
                feat = torch.cat([p32, sp32], dim=-1)
            else:
                feat = p32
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
            "trainable_safety_head_params": int(head_tr),
            "trainable_lora_params": int(lora_tr),
            "trainable_encoder_params": int(trainable - pooler_tr - head_tr - sp_tr - lora_tr),
        }


def _is_no_decay_param(name: str, param: torch.Tensor) -> bool:
    if param.ndim < 2:
        return True
    lname = name.lower()
    if any(k in lname for k in ("bias", "layernorm", "layer_norm", "norm", "probe", "position_embedding")):
        return True
    return False


def build_v5_optimizer_param_groups(model: ANDRYV5Model, train_cfg: TrainConfig) -> List[Dict]:
    """
    Constructs AdamW parameter groups with:
      - Layerwise LR Decay (LLRD) across encoder layers (depth d=0 at top block)
      - Dedicated lora_lr for frozen-prefix LoRA adapters
      - Dedicated pooler_lr for vision.post_layernorm + vision.head
      - Dedicated head_lr for spatial_pooler + safety_head
      - Zero weight decay on all 1D / bias / LayerNorm / probe parameters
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
        elif name.startswith("vision.head.") or name.startswith("vision.post_layernorm."):
            add(train_cfg.pooler_lr, wd, "vision_pooler", p)
        elif ".lora_A" in name or ".lora_B" in name:
            add(train_cfg.lora_lr, wd, "lora_prefix", p)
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
