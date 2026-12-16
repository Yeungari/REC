"""Training, unified QWK checkpoint selection, and evaluation for REC (Section 4.6)."""
from __future__ import annotations

import copy
import logging
from collections import defaultdict
from typing import Any, Dict, List, Sequence, Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from .config import Config
from .data.dataset import PromptMeta, RecBatch, map_prediction, normalize_score
from .evaluation.metrics import (
    discretize_prediction,
    normalized_mae,
    prompt_macro_qwk,
    quadratic_weighted_kappa,
    trait_macro_qwk,
)
from .models.losses import compute_loss

logger = logging.getLogger("rec.trainer")


def _to_device(batch: RecBatch, device: str) -> RecBatch:
    for field_name in (
        "prompt_ids",
        "prompt_mask",
        "rubric_ids",
        "rubric_mask",
        "trait_mask",
        "targets",
        "raw_scores",
        "step_sizes",
        "d_star_mask",
        "s_star_mask",
        "u_mask",
        "d_directions",
    ):
        setattr(batch, field_name, getattr(batch, field_name).to(device))
    return batch


def select_best_qwk_checkpoint(
    history: Sequence[Tuple[int, float, Any]],
) -> Tuple[int, float, Any]:
    """Select the single checkpoint maximizing source-validation Prompt-macro QWK.

    Ties are broken by the earlier training epoch.
    """
    if not history:
        raise ValueError("Empty checkpoint history")
    return max(history, key=lambda x: (x[1], -x[0]))


class Trainer:
    def __init__(self, model: nn.Module, cfg: Config, device: str):
        self.model = model.to(device)
        self.cfg = cfg
        self.device = device
        self.use_amp = (
            cfg.train.use_amp and torch.cuda.is_available() and str(device).startswith("cuda")
        )
        self.scaler = torch.cuda.amp.GradScaler(enabled=self.use_amp)
        params = [p for p in model.parameters() if p.requires_grad]
        self.optimizer = torch.optim.AdamW(
            params, lr=cfg.train.lr, weight_decay=cfg.train.weight_decay
        )

    def train_epoch(self, loader: DataLoader) -> float:
        self.model.train()
        total = 0.0
        n = 0
        accum = max(1, self.cfg.train.grad_accum_steps)
        self.optimizer.zero_grad()
        for step, batch in enumerate(loader):
            batch = _to_device(batch, self.device)
            with torch.cuda.amp.autocast(enabled=self.use_amp):
                out = self.model(batch)
                loss_out = compute_loss(
                    orig_scores=out.scores,
                    rev_scores=out.rev_scores,
                    targets=batch.targets,
                    trait_mask=batch.trait_mask,
                    d_star_mask=batch.d_star_mask,
                    s_star_mask=batch.s_star_mask,
                    u_mask=batch.u_mask,
                    d_directions=batch.d_directions,
                    step_sizes=batch.step_sizes,
                    lambda_d=self.cfg.train.lambda_d,
                    lambda_s=self.cfg.train.lambda_s,
                    mode=self.cfg.train.consistency_mode,
                    beta=self.cfg.train.smooth_l1_beta,
                )
                loss = loss_out.total / accum
            self.scaler.scale(loss).backward()
            if (step + 1) % accum == 0 or (step + 1) == len(loader):
                self.scaler.unscale_(self.optimizer)
                nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.train.grad_clip)
                self.scaler.step(self.optimizer)
                self.scaler.update()
                self.optimizer.zero_grad()
            total += float(loss.item()) * accum
            n += 1
        return total / max(n, 1)

    def fit(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        metas: Dict[str, PromptMeta],
    ) -> float:
        """Train up to ``max_epochs`` with early stopping and unified QWK checkpoint selection."""
        history: List[Tuple[int, float, dict]] = []
        best_qwk = -float("inf")
        patience = 0
        epochs = self.cfg.train.max_epochs

        for epoch in range(epochs):
            train_loss = self.train_epoch(train_loader)
            static = evaluate_static(self.model, val_loader, metas, self.device)
            val_qwk = static["prompt_macro_qwk"]

            logger.info(
                "epoch=%d/%d loss=%.4f val_prompt_qwk=%.4f",
                epoch + 1, epochs, train_loss, val_qwk,
            )
            state = copy.deepcopy(self.model.state_dict())
            history.append((epoch, val_qwk, state))

            if val_qwk > best_qwk:
                best_qwk = val_qwk
                patience = 0
            else:
                patience += 1
                if patience >= self.cfg.train.early_stop_patience:
                    logger.info("early stop at epoch %d", epoch + 1)
                    break

        if history:
            best_ep, best_val, best_state = select_best_qwk_checkpoint(history)
            self.model.load_state_dict(best_state)
            logger.info("selected unified QWK checkpoint epoch=%d val_qwk=%.4f", best_ep + 1, best_val)
            return best_val
        return 0.0


@torch.no_grad()
def evaluate_static(
    model: nn.Module,
    loader: DataLoader,
    metas: Dict[str, PromptMeta],
    device: str,
) -> Dict[str, Any]:
    """Compute per-(prompt, trait) QWK, prompt-macro QWK, trait-macro QWK, and normalized MAE."""
    model.eval()
    groups: Dict[Tuple[str, str], List[Tuple[int, int]]] = defaultdict(list)
    y_true_norm: List[float] = []
    y_pred_norm: List[float] = []
    for batch in loader:
        batch = _to_device(batch, device)
        out = model(batch)
        for e in range(len(batch.essays)):
            pid = batch.prompt_ids_batch[e]
            meta = metas[pid]
            for ti, trait in enumerate(batch.trait_names[e]):
                if not batch.trait_mask[e, ti]:
                    continue
                y = float(out.scores[e, ti].item())
                level = map_prediction(y, meta.valid_scores[trait])
                truth = int(batch.raw_scores[e, ti].item())
                groups[(pid, trait)].append((truth, level))
                y_true_norm.append(normalize_score(truth, meta.valid_scores[trait]))
                y_pred_norm.append(y)

    per_prompt_trait: Dict[str, Dict[str, float]] = {}
    for (pid, trait), pairs in groups.items():
        y_true = [t for t, _ in pairs]
        y_pred = [p for _, p in pairs]
        q = quadratic_weighted_kappa(y_true, y_pred, metas[pid].valid_scores[trait])
        per_prompt_trait.setdefault(pid, {})[trait] = q

    return {
        "per_prompt_trait": per_prompt_trait,
        "prompt_macro_qwk": prompt_macro_qwk(per_prompt_trait),
        "trait_macro_qwk": trait_macro_qwk(per_prompt_trait),
        "normalized_mae": normalized_mae(y_true_norm, y_pred_norm),
    }


@torch.no_grad()
def evaluate_revision_loader(
    model: nn.Module,
    items: Sequence[dict],
    metas: Dict[str, PromptMeta],
    device: str,
    batch_size: int = 32,
) -> List[dict]:
    """Score revision items and return evaluation record dicts for ``compute_dsu_metrics``."""
    from .data.dataset import collate

    model.eval()
    records: List[dict] = []
    for i in range(0, len(items), batch_size):
        chunk = list(items[i : i + batch_size])
        batch = _to_device(collate(chunk), device)
        out = model(batch)
        for e, raw_item in enumerate(chunk):
            pid = batch.prompt_ids_batch[e]
            meta = metas[pid]
            dsu_map = raw_item["dsu_map"]
            deltas = raw_item["human_deltas_norm"]
            for ti, trait in enumerate(batch.trait_names[e]):
                if not batch.trait_mask[e, ti] or trait not in dsu_map:
                    continue
                po = float(out.scores[e, ti].item())
                pr = float(out.rev_scores[e, ti].item())
                vs = meta.valid_scores[trait]
                records.append(
                    {
                        "pair_id": raw_item["pair_id"],
                        "prompt_id": pid,
                        "trait": trait,
                        "dsu": dsu_map[trait],
                        "step_size": float(batch.step_sizes[e, ti].item()),
                        "pred_orig": po,
                        "pred_rev": pr,
                        "pred_orig_disc": discretize_prediction(po, vs),
                        "pred_rev_disc": discretize_prediction(pr, vs),
                        "human_delta_norm": float(deltas[trait]),
                    }
                )
    return records
