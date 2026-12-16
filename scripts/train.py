"""Train REC (and structural/supervision ablations) under 8-fold leave-one-prompt CV."""
from __future__ import annotations

import argparse
import os
from typing import Dict, List, Tuple

import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from rec.config import Config
from rec.data.dataset import (
    PromptMeta,
    RecDataset,
    collate,
    leave_one_prompt_folds,
    load_dataset,
    load_revision_pairs,
    split_essays,
)
from rec.evaluation.metrics import prompt_macro_qwk, trait_macro_qwk
from rec.models.rec import RECModel
from rec.tokenization import EssayTokenizer
from rec.trainer import Trainer, evaluate_static
from rec.utils import get_logger, save_json, set_seed


def build_tokenizer(cfg: Config) -> EssayTokenizer:
    tok = AutoTokenizer.from_pretrained(cfg.model.encoder_name)
    return EssayTokenizer(
        tokenizer=tok,
        window_len=cfg.model.window_len,
        window_stride=cfg.model.window_stride,
        max_windows=cfg.model.max_windows,
        max_sentences=cfg.model.max_sentences,
        max_paragraphs=cfg.model.max_paragraphs,
    )


def build_fold_data(
    cfg: Config,
    data,
    source: List[str],
    et: EssayTokenizer,
    rev_pairs: dict,
):
    """Build 90%/10% source train/val loaders (split by original essay ID)."""
    train_items: List[Tuple[PromptMeta, object]] = []
    val_items: List[Tuple[PromptMeta, object]] = []
    metas: Dict[str, PromptMeta] = {}
    for pid in source:
        meta, essays = data[pid]
        metas[pid] = meta
        tr, val = split_essays(essays, cfg.data.train_ratio, cfg.data.seed)
        train_items += [(meta, e) for e in tr]
        val_items += [(meta, e) for e in val]

    train_ds = RecDataset(
        train_items,
        et,
        cfg.model.max_prompt_len,
        cfg.model.max_rubric_len,
        is_source_train=True,
        revision_pairs=rev_pairs,
        irrelevant_rubric=cfg.model.irrelevant_rubric,
        seed=cfg.data.seed,
    )
    val_ds = RecDataset(
        val_items,
        et,
        cfg.model.max_prompt_len,
        cfg.model.max_rubric_len,
        is_source_train=False,
        revision_pairs=None,
        irrelevant_rubric=cfg.model.irrelevant_rubric,
        seed=cfg.data.seed,
    )
    train_loader = DataLoader(
        train_ds, batch_size=cfg.train.batch_size, shuffle=True, collate_fn=collate
    )
    val_loader = DataLoader(
        val_ds, batch_size=cfg.train.batch_size, shuffle=False, collate_fn=collate
    )
    return train_loader, val_loader, metas


def main() -> None:
    parser = argparse.ArgumentParser(description="Train REC (leave-one-prompt CV)")
    parser.add_argument("--config", default="config/asapp.yaml")
    parser.add_argument("--data-dir", default=None)
    parser.add_argument("--revision-pairs", default=None)
    parser.add_argument("--test-prompt", default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--arch", choices=["full_rec", "rubric_pooled", "roberta_mt"], default=None)
    parser.add_argument(
        "--consistency-mode",
        choices=["full_rec", "none", "d_only", "s_weight_matched", "u_all_s"],
        default=None,
    )
    parser.add_argument("--no-paragraph", action="store_true")
    parser.add_argument("--no-transition", action="store_true")
    parser.add_argument("--no-document", action="store_true")
    parser.add_argument("--irrelevant-rubric", action="store_true")
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--lambda-d", type=float, default=None)
    parser.add_argument("--lambda-s", type=float, default=None)
    args = parser.parse_args()

    cfg = Config.from_yaml(args.config)
    if args.data_dir:
        cfg.data.data_dir = args.data_dir
    if args.revision_pairs:
        cfg.data.revision_pairs_path = args.revision_pairs
    if args.output_dir:
        cfg.output_dir = args.output_dir
    if args.device:
        cfg.device = args.device
    if args.arch:
        cfg.model.arch = args.arch
    if args.consistency_mode:
        cfg.train.consistency_mode = args.consistency_mode
    if args.no_paragraph:
        cfg.model.use_paragraph = False
    if args.no_transition:
        cfg.model.use_transition = False
    if args.no_document:
        cfg.model.use_document = False
    if args.irrelevant_rubric:
        cfg.model.irrelevant_rubric = True
    if args.lr is not None:
        cfg.train.lr = args.lr
    if args.lambda_d is not None:
        cfg.train.lambda_d = args.lambda_d
    if args.lambda_s is not None:
        cfg.train.lambda_s = args.lambda_s

    seed = args.seed if args.seed is not None else cfg.seed
    device = cfg.resolve_device()

    os.makedirs(cfg.output_dir, exist_ok=True)
    logger = get_logger("rec.train", os.path.join(cfg.output_dir, cfg.log_file))
    set_seed(seed)
    logger.info(
        "arch=%s mode=%s seed=%d lr=%.1e ld=%.2f ls=%.2f",
        cfg.model.arch, cfg.train.consistency_mode, seed,
        cfg.train.lr, cfg.train.lambda_d, cfg.train.lambda_s,
    )

    data = load_dataset(cfg.data.data_dir)
    rev_pairs = load_revision_pairs(cfg.data.revision_pairs_path) if cfg.data.revision_pairs_path else {}
    et = build_tokenizer(cfg)
    prompt_ids = sorted(data.keys())

    if args.test_prompt:
        folds = [(args.test_prompt, [p for p in prompt_ids if p != args.test_prompt])]
    else:
        folds = leave_one_prompt_folds(prompt_ids)

    results = {}
    combined: dict = {}
    for test_prompt, source in folds:
        logger.info("=== fold: test=%s source=%s ===", test_prompt, source)
        # Ensure held-out prompt revision pairs are completely excluded from training.
        source_rev_pairs = {k: v for k, v in rev_pairs.items() if k[0] != test_prompt}
        train_loader, val_loader, metas = build_fold_data(
            cfg, data, source, et, source_rev_pairs
        )

        model = RECModel(cfg.model)
        trainer = Trainer(model, cfg, device)
        best_val = trainer.fit(train_loader, val_loader, metas)

        test_meta, test_essays = data[test_prompt]
        test_ds = RecDataset(
            [(test_meta, e) for e in test_essays],
            et,
            cfg.model.max_prompt_len,
            cfg.model.max_rubric_len,
            is_source_train=False,
            irrelevant_rubric=cfg.model.irrelevant_rubric,
        )
        test_loader = DataLoader(
            test_ds, batch_size=cfg.train.batch_size, shuffle=False, collate_fn=collate
        )
        test_res = evaluate_static(model, test_loader, {test_prompt: test_meta}, device)
        logger.info(
            "test=%s prompt_qwk=%.4f nmae=%.4f",
            test_prompt, test_res["prompt_macro_qwk"], test_res["normalized_mae"],
        )

        results[test_prompt] = {
            "prompt_macro_qwk": round(test_res["prompt_macro_qwk"], 4),
            "normalized_mae": round(test_res["normalized_mae"], 4),
            "best_val": round(best_val, 4),
            "per_trait": test_res["per_prompt_trait"].get(test_prompt, {}),
        }
        combined[test_prompt] = test_res["per_prompt_trait"].get(test_prompt, {})

        fold_dir = os.path.join(cfg.output_dir, f"fold_{test_prompt}")
        os.makedirs(fold_dir, exist_ok=True)
        torch.save(model.state_dict(), os.path.join(fold_dir, "model.pt"))
        save_json(results[test_prompt], os.path.join(fold_dir, "results.json"))

    agg_prompt = prompt_macro_qwk(combined) if len(results) > 1 else None
    agg_trait = trait_macro_qwk(combined) if len(results) > 1 else None
    if agg_prompt is not None:
        logger.info("aggregate prompt_macro_qwk=%.4f trait_macro_qwk=%.4f", agg_prompt, agg_trait)
    save_json(
        {
            "folds": results,
            "prompt_macro_qwk": agg_prompt,
            "trait_macro_qwk": agg_trait,
        },
        os.path.join(cfg.output_dir, "results.json"),
    )


if __name__ == "__main__":
    main()
