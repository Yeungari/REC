"""D/S/U supervision adapter for the MOOSE + D/S/U baseline (Chen et al., ACL 2025).

Applies the exact same D/S/U auxiliary loss definition, ``D*`` / ``S*`` source-train
eligibility masks, and loss coefficients ``(lambda_d, lambda_s)`` to any multi-trait
scoring backbone exposing original and revised continuous trait predictions.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from .losses import LossOutput, compute_loss


class MOOSEConsistencyWrapper(nn.Module):
    """Wrap a multi-trait scorer with REC's D/S/U selective revision consistency objective."""

    def __init__(
        self,
        backbone: nn.Module,
        lambda_d: float = 0.30,
        lambda_s: float = 0.10,
        consistency_mode: str = "full_rec",
        beta: float = 1.0,
    ):
        super().__init__()
        self.backbone = backbone
        self.lambda_d = lambda_d
        self.lambda_s = lambda_s
        self.consistency_mode = consistency_mode
        self.beta = beta

    def forward(self, batch):
        return self.backbone(batch)

    def compute_objective(self, out, batch) -> LossOutput:
        device = out.scores.device
        return compute_loss(
            orig_scores=out.scores,
            rev_scores=out.rev_scores,
            targets=batch.targets.to(device),
            trait_mask=batch.trait_mask.to(device),
            d_star_mask=batch.d_star_mask.to(device),
            s_star_mask=batch.s_star_mask.to(device),
            u_mask=batch.u_mask.to(device),
            d_directions=batch.d_directions.to(device),
            step_sizes=batch.step_sizes.to(device),
            lambda_d=self.lambda_d,
            lambda_s=self.lambda_s,
            mode=self.consistency_mode,
            beta=self.beta,
        )
