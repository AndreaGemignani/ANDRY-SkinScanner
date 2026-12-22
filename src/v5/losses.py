"""
ANDRY / SkinScanner V5 — Safety-Aligned Multi-Task & MEL-Ranking Loss (Strict FP32).

Design grounded in Step 01-02 empirical findings:
1. Primary 8-class Logit-Adjusted Cross-Entropy (Menon et al., ICLR 2021):
   Adds `tau * log(class_priors)` during training only, balancing gradients for rare
   classes (SCC, AKIEC, DF, VASC) while keeping inference `softmax(aux_logits)`
   directly calibrated to true empirical priors (no heuristic post-hoc `q / w`).
2. Auxiliary Binary Suspicious BCE for dual-head stability and V3B comparability.
3. Pairwise MEL-vs-Lower-Risk Softplus Ranking Loss on the fused suspicious logit:
   Directly targets the 71.25% of `(1 - AUC)` caused by melanoma vs {NV, BKL, DF, VASC},
   strictly excluding BCC/AKIEC/SCC from the negative pool.
"""

from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

from .config import (
    CENTER_ORDER,
    CLASS_ORDER,
    DANGER_INDICES,
    LOWER_INDICES,
    MEL_INDEX,
    CLASS_TO_INDEX,
    SUBDOMAIN_ORDER,
    SUBDOMAIN_TO_INDEX,
    LossConfig,
)

CLIP_EPS = 1e-7


def subdomain_name_from_meta(center: str, confirm_type: str) -> str:
    """Maps (center, diagnosis_confirm_type) -> one of SUBDOMAIN_ORDER (training-only)."""
    c = str(center).strip().upper()
    if c not in CENTER_ORDER:
        return ""
    ct = str(confirm_type or "").strip().lower()
    suffix = "HISTO" if ct == "histopathology" else "OTHER"
    return f"{c}_{suffix}"


def confirm_flag_from_meta(confirm_type: str) -> int:
    """Maps diagnosis_confirm_type -> 1 (histopathology), 2 (serial imaging), 0 (other)."""
    ct = str(confirm_type or "").strip().lower()
    if ct == "histopathology":
        return 1
    if "serial imaging" in ct:
        return 2
    return 0


def compute_class_priors(class_indices: np.ndarray, num_classes: int = len(CLASS_ORDER)) -> torch.Tensor:
    counts = np.bincount(np.asarray(class_indices, dtype=np.int64), minlength=num_classes).astype(np.float64)
    if (counts <= 0).any():
        raise RuntimeError(f"All {num_classes} classes must be present in training fold; got {counts}")
    priors = counts / counts.sum()
    return torch.tensor(priors, dtype=torch.float32)


def compute_center_prior_deltas(
    y_suspicious: np.ndarray,
    center_indices: np.ndarray,
    num_centers: int = len(CENTER_ORDER),
    delta_clip: Optional[float] = None,
) -> torch.Tensor:
    """
    Computes training-only per-center (or per-subdomain) binary suspicious log-odds offset
    relative to the global training prevalence:
      delta[c] = logit(P_train(Pos | group=c)) - logit(P_train(Pos))
    Adding `tau * delta[c]` inside training CE/BCE cancels hospital/sub-domain base-rate
    shortcuts without needing any metadata at inference time!
    When `delta_clip` is set (V5.7 sub-domain CCLA), clamps deltas to [-delta_clip, +delta_clip]
    so 0%-malignancy follow-up strata (e.g. VIDIR serial imaging) do not over-shift benign nevi.
    """
    y = np.asarray(y_suspicious, dtype=np.float64)
    c_idx = np.asarray(center_indices, dtype=np.int64)
    p_glob = float(np.clip(y.mean(), 0.01, 0.99))
    logit_glob = float(np.log(p_glob / (1.0 - p_glob)))
    deltas = np.zeros(num_centers, dtype=np.float32)
    for c in range(num_centers):
        m = c_idx == c
        if m.any():
            pc = float(np.clip(y[m].mean(), 0.01, 0.99))
            val = float(np.log(pc / (1.0 - pc)) - logit_glob)
            if delta_clip is not None and delta_clip > 0.0:
                val = float(np.clip(val, -float(delta_clip), float(delta_clip)))
            deltas[c] = val
    return torch.tensor(deltas, dtype=torch.float32)


def aux_logits_to_suspicious_logit(aux_logits: torch.Tensor) -> torch.Tensor:
    """
    Exact log-odds of `P(suspicious) = sum_{c in DANGER} P(c)` from 8-class logits:
      logit(P(D)) = logsumexp(aux_logits[:, DANGER]) - logsumexp(aux_logits[:, LOWER])
    Numerically exact, smooth, and avoids probability clipping underflow!
    """
    z_danger = torch.logsumexp(aux_logits[:, list(DANGER_INDICES)], dim=-1)
    z_lower = torch.logsumexp(aux_logits[:, list(LOWER_INDICES)], dim=-1)
    return z_danger - z_lower


def fused_suspicious_logit(
    binary_logit: torch.Tensor,
    aux_logits: torch.Tensor,
    aux_alpha: float = 0.50,
) -> torch.Tensor:
    """Smooth fused suspicious log-odds combining binary head and 8-class head."""
    z_aux = aux_logits_to_suspicious_logit(aux_logits)
    return (1.0 - float(aux_alpha)) * binary_logit + float(aux_alpha) * z_aux


def compute_border_attention_penalty(spatial_attention: torch.Tensor) -> torch.Tensor:
    """
    Soft penalty equal to the mean spatial attention mass placed on the outermost 1-token
    perimeter of an SxS spatial token grid (e.g. 14x14 for ConvNeXtV2, 32x32 for MedSigLIP).
    Discourages attention sinks on dead corners/rulers without hard-clipping edge lesions.
    """
    if spatial_attention.ndim != 2:
        return spatial_attention.sum() * 0.0
    n_tok = int(spatial_attention.shape[1])
    side = int(round(n_tok ** 0.5))
    if side < 3 or side * side != n_tok:
        return spatial_attention.sum() * 0.0
    grid = spatial_attention.float().view(-1, side, side)
    border_mask = torch.ones((1, side, side), dtype=torch.float32, device=grid.device)
    border_mask[:, 1:-1, 1:-1] = 0.0
    border_mass = (grid * border_mask).sum(dim=(1, 2))
    return border_mass.mean()


class ANDRYV5Loss(nn.Module):
    """
    Safety-aligned V5/V5.7 multi-task loss computed strictly in FP32:
      L = w_aux * CE_LogitAdjusted(aux_logits [+ site_sign * tau_site * delta_g], y_class)
        + w_bin * BCE(binary_logit [+ tau_site * delta_g], y_suspicious)
        + w_rank * PairwiseSoftplus(z_fused[lower] - z_fused[MEL] + margin)
        + w_border * BorderAttentionMass(spatial_attention)
    Supports both center-level and sub-domain-level CCLA, confirmation-weighted within-center
    MEL ranking, and DDP-gathered ranking across GPUs.
    """

    def __init__(
        self,
        cfg: LossConfig,
        class_priors: torch.Tensor,
        center_prior_deltas: Optional[torch.Tensor] = None,
    ):
        super().__init__()
        self.cfg = cfg
        log_priors = torch.log(torch.clamp(class_priors.float(), min=1e-12))
        self.register_buffer("log_priors", log_priors)
        self.register_buffer("lower_indices", torch.tensor(list(LOWER_INDICES), dtype=torch.long))
        if center_prior_deltas is None:
            n_g = len(SUBDOMAIN_ORDER) if cfg.use_subdomain_ccla else len(CENTER_ORDER)
            center_prior_deltas = torch.zeros(n_g, dtype=torch.float32)
        self.register_buffer("center_prior_deltas", center_prior_deltas.float())
        # +0.5 on DANGER classes, -0.5 on LOWER classes -> exact delta shift on danger-vs-lower log-odds
        sign_vec = torch.full((len(CLASS_ORDER),), -0.5, dtype=torch.float32)
        for idx in DANGER_INDICES:
            sign_vec[idx] = 0.5
        self.register_buffer("danger_sign_vec", sign_vec)
        self.bkl_idx = CLASS_TO_INDEX["BKL"]
        self.df_idx = CLASS_TO_INDEX["DF"]

    def _gather_for_ranking(
        self,
        z_score: torch.Tensor,
        y_class: torch.Tensor,
        center_index: Optional[torch.Tensor],
        confirm_flag: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor], int]:
        """
        In multi-GPU DDP (e.g. 2xT4 with micro_batch=8/GPU), gathers logits & labels across
        all ranks so pairwise within-center MEL ranking sees the full cross-GPU batch (16)
        just like single-GPU L4 — zero extra VRAM and zero backward collective deadlock.
        """
        if not (self.training and dist.is_available() and dist.is_initialized()):
            return z_score, y_class, center_index, confirm_flag, 1
        world_size = dist.get_world_size()
        if world_size <= 1:
            return z_score, y_class, center_index, confirm_flag, 1
        rank = dist.get_rank()

        with torch.no_grad():
            z_list = [torch.empty_like(z_score) for _ in range(world_size)]
            y_list = [torch.empty_like(y_class) for _ in range(world_size)]
            dist.all_gather(z_list, z_score.detach().contiguous())
            dist.all_gather(y_list, y_class.contiguous())
            c_all: Optional[torch.Tensor] = None
            if center_index is not None:
                c_list = [torch.empty_like(center_index) for _ in range(world_size)]
                dist.all_gather(c_list, center_index.contiguous())
                c_all = torch.cat(c_list, dim=0)
            cf_all: Optional[torch.Tensor] = None
            if confirm_flag is not None:
                cf_list = [torch.empty_like(confirm_flag) for _ in range(world_size)]
                dist.all_gather(cf_list, confirm_flag.contiguous())
                cf_all = torch.cat(cf_list, dim=0)

        # Keep live gradient strictly on this rank's slice; peers are detached.
        z_list[rank] = z_score
        return torch.cat(z_list, dim=0), torch.cat(y_list, dim=0), c_all, cf_all, world_size

    def _mel_pairwise_ranking_loss(
        self,
        z_score: torch.Tensor,
        y_class: torch.Tensor,
        center_index: Optional[torch.Tensor] = None,
        confirm_flag: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, int]:
        if confirm_flag is None:
            gathered = self._gather_for_ranking(z_score, y_class, center_index)
        else:
            gathered = self._gather_for_ranking(z_score, y_class, center_index, confirm_flag)
        # Support 4-tuple monkeypatch in legacy unit tests and 5-tuple V5.7 signature
        if len(gathered) == 4:
            z_all, y_all, c_all, world_size = gathered
            cf_all = None
        else:
            z_all, y_all, c_all, cf_all, world_size = gathered

        mel_mask = y_all == MEL_INDEX
        low_mask = (
            (y_all == LOWER_INDICES[0])
            | (y_all == LOWER_INDICES[1])
            | (y_all == LOWER_INDICES[2])
            | (y_all == LOWER_INDICES[3])
        )
        n_mel = int(mel_mask.sum().item())
        n_low = int(low_mask.sum().item())
        if n_mel == 0 or n_low == 0:
            return z_score.sum() * 0.0, 0

        z_mel = z_all[mel_mask]  # (P,)
        z_low = z_all[low_mask]  # (N,)
        # Pairwise diff: z_neg - z_mel -> shape (P, N); we want z_mel > z_neg
        diff = z_low.unsqueeze(0) - z_mel.unsqueeze(1) + float(self.cfg.mel_rank_margin)
        pair_loss = F.softplus(diff)

        w_neg = torch.ones_like(z_low)
        if self.cfg.mel_bkl_pair_weight != 1.0:
            low_cls = y_all[low_mask]
            hard_neg = (low_cls == self.bkl_idx) | (low_cls == self.df_idx)
            w_neg = torch.where(hard_neg, w_neg * float(self.cfg.mel_bkl_pair_weight), w_neg)
        if cf_all is not None and (
            self.cfg.histo_neg_rank_weight != 1.0 or self.cfg.serial_neg_rank_weight != 1.0
        ):
            low_cf = cf_all[low_mask]
            if self.cfg.histo_neg_rank_weight != 1.0:
                w_neg = torch.where(low_cf == 1, w_neg * float(self.cfg.histo_neg_rank_weight), w_neg)
            if self.cfg.serial_neg_rank_weight != 1.0:
                w_neg = torch.where(low_cf == 2, w_neg * float(self.cfg.serial_neg_rank_weight), w_neg)
        w_mat = w_neg.unsqueeze(0).expand_as(pair_loss)
        global_loss = (pair_loss * w_mat).sum() / torch.clamp(w_mat.sum(), min=1.0)

        loss = global_loss
        n_pairs = n_mel * n_low
        if self.cfg.within_center_mel_rank and c_all is not None:
            c_mel = c_all[mel_mask]
            c_low = c_all[low_mask]
            same_c = (c_mel.unsqueeze(1) == c_low.unsqueeze(0)) & (c_mel.unsqueeze(1) >= 0)
            if bool(same_c.any().item()):
                w_same = w_mat * same_c.float()
                within_loss = (pair_loss * w_same).sum() / torch.clamp(w_same.sum(), min=1.0)
                mix = float(np.clip(self.cfg.within_center_rank_mix, 0.0, 1.0))
                loss = mix * within_loss + (1.0 - mix) * global_loss
                n_pairs = int(same_c.sum().item())

        if world_size > 1:
            # Straight-through gradient scale: preserves exact logged scalar loss while scaling
            # local rank gradient by world_size so DDP's 1/world_size average matches full-batch.
            ws = float(world_size)
            loss = loss * ws - (loss * (ws - 1.0)).detach()

        return loss, n_pairs

    def forward(
        self,
        binary_logit: torch.Tensor,
        aux_logits: torch.Tensor,
        y_suspicious: torch.Tensor,
        y_class: torch.Tensor,
        center_index: Optional[torch.Tensor] = None,
        subdomain_index: Optional[torch.Tensor] = None,
        confirm_flag: Optional[torch.Tensor] = None,
        spatial_attention: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        device_type = binary_logit.device.type if binary_logit.device.type in ("cuda", "cpu") else "cpu"
        with torch.autocast(device_type=device_type, enabled=False):
            b_logit = binary_logit.float()
            a_logits = aux_logits.float()
            yb = y_suspicious.float()
            yc = y_class.long()

            # Optional training-only Center / Sub-Domain Conditional Logit Adjustment (CCLA)
            site_delta = None
            ccla_idx = subdomain_index if (self.cfg.use_subdomain_ccla and subdomain_index is not None) else center_index
            if self.cfg.site_prior_tau > 0.0 and ccla_idx is not None:
                c_idx = ccla_idx.long()
                valid_c = (c_idx >= 0) & (c_idx < self.center_prior_deltas.shape[0])
                safe_c = torch.where(valid_c, c_idx, torch.zeros_like(c_idx))
                raw_delta = self.center_prior_deltas[safe_c]
                site_delta = torch.where(valid_c, raw_delta, torch.zeros_like(raw_delta)) * float(self.cfg.site_prior_tau)

            # 1. Primary 8-class Logit-Adjusted Cross-Entropy (+ optional CCLA danger-vs-lower offset)
            if self.cfg.use_logit_adjustment and self.cfg.logit_adjust_tau > 0.0:
                adj_logits = a_logits + float(self.cfg.logit_adjust_tau) * self.log_priors.unsqueeze(0)
            else:
                adj_logits = a_logits

            if site_delta is not None:
                adj_logits = adj_logits + site_delta.unsqueeze(1) * self.danger_sign_vec.unsqueeze(0)

            aux_loss = F.cross_entropy(
                adj_logits,
                yc,
                label_smoothing=float(self.cfg.label_smoothing),
            )

            # 2. Binary suspicious BCE (+ optional CCLA offset)
            b_logit_for_bce = b_logit + site_delta if site_delta is not None else b_logit
            bin_loss = F.binary_cross_entropy_with_logits(b_logit_for_bce, yb)

            # 3. MEL-vs-Lower pairwise ranking loss on UNSHIFTED (center-debiased) fused suspicious logit
            z_fused = fused_suspicious_logit(b_logit, a_logits, aux_alpha=self.cfg.inference_aux_fusion_alpha)
            if self.cfg.mel_rank_weight > 0.0:
                rank_loss, n_pairs = self._mel_pairwise_ranking_loss(
                    z_fused, yc, center_index=center_index, confirm_flag=confirm_flag
                )
            else:
                rank_loss, n_pairs = b_logit.sum() * 0.0, 0

            # 4. V5.7 Soft Border Attention Penalty (discourages 4-corner / ruler attention sinks)
            if self.cfg.border_attn_penalty_weight > 0.0 and spatial_attention is not None:
                border_attn_loss = compute_border_attention_penalty(spatial_attention)
            else:
                border_attn_loss = b_logit.sum() * 0.0

            total_loss = (
                float(self.cfg.aux_loss_weight) * aux_loss
                + float(self.cfg.binary_loss_weight) * bin_loss
                + float(self.cfg.mel_rank_weight) * rank_loss
                + float(self.cfg.border_attn_penalty_weight) * border_attn_loss
            )

        return {
            "loss": total_loss,
            "aux_loss": aux_loss.detach(),
            "binary_loss": bin_loss.detach(),
            "rank_loss": rank_loss.detach(),
            "border_attn_loss": border_attn_loss.detach(),
            "n_mel_pairs": n_pairs,
        }
