"""Checkpoint loading helpers."""
from __future__ import annotations

import torch

from .models.rec import RECModel


def load_model(cfg, checkpoint: str, device: str, eval_mode: bool = True):
    """Load REC weights, move the model to ``device``, and set eval mode by default."""
    model = RECModel(cfg.model)
    state = torch.load(checkpoint, map_location=device)
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    model.load_state_dict(state)
    model = model.to(device)
    if eval_mode:
        model.eval()
    return model
