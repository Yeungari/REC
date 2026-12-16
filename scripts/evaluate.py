"""Evaluate a trained REC checkpoint on a held-out prompt (QWK and Normalized MAE)."""
from __future__ import annotations

import argparse

from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from rec.checkpoint import load_model
from rec.config import Config
from rec.data.dataset import RecDataset, collate, load_dataset
from rec.tokenization import EssayTokenizer
from rec.trainer import evaluate_static
from rec.utils import get_logger, set_seed


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/asapp.yaml")
    parser.add_argument("--data-dir", default=None)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--test-prompt", required=True)
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    cfg = Config.from_yaml(args.config)
    if args.data_dir:
        cfg.data.data_dir = args.data_dir
    if args.device:
        cfg.device = args.device
    device = cfg.resolve_device()
    set_seed(cfg.seed)
    logger = get_logger("rec.evaluate")

    data = load_dataset(cfg.data.data_dir)
    meta, essays = data[args.test_prompt]
    tok = AutoTokenizer.from_pretrained(cfg.model.encoder_name)
    et = EssayTokenizer(
        tokenizer=tok,
        window_len=cfg.model.window_len,
        window_stride=cfg.model.window_stride,
        max_windows=cfg.model.max_windows,
        max_sentences=cfg.model.max_sentences,
        max_paragraphs=cfg.model.max_paragraphs,
    )
    ds = RecDataset(
        [(meta, e) for e in essays],
        et,
        cfg.model.max_prompt_len,
        cfg.model.max_rubric_len,
        is_source_train=False,
    )
    loader = DataLoader(ds, batch_size=cfg.train.batch_size, shuffle=False, collate_fn=collate)
    model = load_model(cfg, args.checkpoint, device)
    res = evaluate_static(model, loader, {args.test_prompt: meta}, device)
    logger.info(
        "prompt=%s prompt_macro_qwk=%.4f normalized_mae=%.4f",
        args.test_prompt, res["prompt_macro_qwk"], res["normalized_mae"],
    )
    for trait, q in res["per_prompt_trait"].get(args.test_prompt, {}).items():
        logger.info("  %s: %.4f", trait, q)


if __name__ == "__main__":
    main()
