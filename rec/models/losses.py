"""Training objectives and D/S/U selective revision consistency losses (Section 4.3).

Supports five consistency modes:

* ``full_rec``:        ``L_score + lambda_d * L_D + lambda_s * L_S``
* ``none``:            ``L_score`` (REC-No consistency)
* ``d_only``:          ``L_score + lambda_d * L_D``
* ``s_weight_matched``:``L_score + lambda_d * L_D + (lambda_s * n_S* / (n_S* + n_U)) * L_S``
* ``u_all_s``:         ``L_score + lambda_d * L_D + lambda_s * (n_S* L_S + n_U L_U) / (n_S* + n_U)``
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass
class LossOutput:
    total: torch.Tensor
    score: torch.Tensor
    direction: torch.Tensor
    stability: torch.Tensor
    u_stability: torch.Tensor


def score_loss(
    orig_scores: torch.Tensor,
    targets: torch.Tensor,
    trait_mask: torch.Tensor,
    beta: float = 1.0,
) -> torch.Tensor:
    """Smooth L1 (beta=1.0) on original essays only; revised essays never inherit original labels."""
    s = orig_scores.masked_select(trait_mask)
    t = targets.masked_select(trait_mask)
    if s.numel() == 0:
        return torch.zeros((), device=orig_scores.device, dtype=orig_scores.dtype)
    return F.smooth_l1_loss(s, t, beta=beta, reduction="mean")


def d_direction_loss(
    orig_scores: torch.Tensor,
    rev_scores: torch.Tensor,
    d_star_mask: torch.Tensor,
    d_directions: torch.Tensor,
    step_sizes: torch.Tensor,
) -> torch.Tensor:
    """``L_D = mean_{m in D*} max(0, 0.5 - s_m * (y_rev - y_orig) / delta_m)``."""
    if not d_star_mask.any():
        return torch.zeros((), device=orig_scores.device, dtype=orig_scores.dtype)
    delta = (rev_scores - orig_scores).masked_select(d_star_mask)
    dirs = d_directions.masked_select(d_star_mask)
    steps = step_sizes.masked_select(d_star_mask).clamp(min=1e-8)
    loss = F.relu(0.5 - dirs * (delta / steps))
    return loss.mean()


def tolerance_stability_loss(
    orig_scores: torch.Tensor,
    rev_scores: torch.Tensor,
    mask: torch.Tensor,
    step_sizes: torch.Tensor,
    beta: float = 1.0,
) -> torch.Tensor:
    """``mean_{m in mask} SmoothL1(max(|y_rev - y_orig| / delta_m - 0.5, 0), 0)``."""
    if not mask.any():
        return torch.zeros((), device=orig_scores.device, dtype=orig_scores.dtype)
    delta = (rev_scores - orig_scores).abs().masked_select(mask)
    steps = step_sizes.masked_select(mask).clamp(min=1e-8)
    excess = F.relu(delta / steps - 0.5)
    return F.smooth_l1_loss(excess, torch.zeros_like(excess), beta=beta, reduction="mean")


def compute_loss(
    orig_scores: torch.Tensor,
    rev_scores: torch.Tensor,
    targets: torch.Tensor,
    trait_mask: torch.Tensor,
    d_star_mask: torch.Tensor,
    s_star_mask: torch.Tensor,
    u_mask: torch.Tensor,
    d_directions: torch.Tensor,
    step_sizes: torch.Tensor,
    lambda_d: float = 0.30,
    lambda_s: float = 0.10,
    mode: str = "full_rec",
    beta: float = 1.0,
) -> LossOutput:
    """Compute the full or ablated training objective."""
    l_score = score_loss(orig_scores, targets, trait_mask, beta=beta)
    l_d = d_direction_loss(orig_scores, rev_scores, d_star_mask, d_directions, step_sizes)
    l_s = tolerance_stability_loss(orig_scores, rev_scores, s_star_mask, step_sizes, beta=beta)
    l_u = tolerance_stability_loss(orig_scores, rev_scores, u_mask, step_sizes, beta=beta)

    n_s = int(s_star_mask.sum().item())
    n_u = int(u_mask.sum().item())

    if mode == "none":
        total = l_score
    elif mode == "d_only":
        total = l_score + lambda_d * l_d
    elif mode == "full_rec":
        total = l_score + lambda_d * l_d + lambda_s * l_s
    elif mode == "s_weight_matched":
        scale = (n_s / float(n_s + n_u)) if (n_s + n_u) > 0 else 0.0
        total = l_score + lambda_d * l_d + (lambda_s * scale) * l_s
    elif mode == "u_all_s":
        if (n_s + n_u) > 0:
            l_su = (n_s * l_s + n_u * l_u) / float(n_s + n_u)
        else:
            l_su = torch.zeros_like(l_score)
        total = l_score + lambda_d * l_d + lambda_s * l_su
    else:
        raise ValueError(f"Unknown consistency_mode: {mode!r}")

    return LossOutput(
        total=total,
        score=l_score,
        direction=l_d,
        stability=l_s,
        u_stability=l_u,
    )
