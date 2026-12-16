"""Export long-format per-essay predictions for paired static inference."""
from __future__ import annotations

import argparse
import json
import os
from typing import List

import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from rec.checkpoint import load_model
from rec.config import Config
from rec.data.dataset import RecDataset, collate, load_dataset, map_prediction
from rec.tokenization import EssayTokenizer
from rec.trainer import _to_device


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config/asapp.yaml")
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--checkpoint-root", required=True)
    ap.add_argument("--seeds", nargs="+", type=int, default=[12, 22, 32, 42, 52])
    ap.add_argument("--model-name", default="REC")
    ap.add_argument("--output", required=True)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()
    cfg = Config.from_yaml(args.config)
    if args.data_dir: cfg.data.data_dir = args.data_dir
    if args.device: cfg.device = args.device
    device = cfg.resolve_device(); data = load_dataset(cfg.data.data_dir)
    tok = AutoTokenizer.from_pretrained(cfg.model.encoder_name)
    et = EssayTokenizer(tok, cfg.model.window_len, cfg.model.window_stride,
                        cfg.model.max_windows, cfg.model.max_sentences, cfg.model.max_paragraphs)
    rows: List[dict] = []
    for seed in args.seeds:
        for prompt_id in sorted(data):
            meta, essays = data[prompt_id]
            checkpoint = os.path.join(args.checkpoint_root, f"seed_{seed}", f"fold_{prompt_id}", "model.pt")
            if not os.path.isfile(checkpoint): raise FileNotFoundError(checkpoint)
            model = load_model(cfg, checkpoint, device); model.eval()
            ds = RecDataset([(meta, e) for e in essays], et, cfg.model.max_prompt_len,
                            cfg.model.max_rubric_len, is_source_train=False)
            loader = DataLoader(ds, batch_size=cfg.train.batch_size, shuffle=False, collate_fn=collate)
            with torch.no_grad():
                for batch in loader:
                    batch = _to_device(batch, device); out = model(batch)
                    for i, essay_id in enumerate(batch.essay_ids):
                        for ti, trait in enumerate(batch.trait_names[i]):
                            if not batch.trait_mask[i, ti]:
                                continue
                            pred = float(out.scores[i, ti].item())
                            rows.append({
                                "model": args.model_name, "seed": seed, "prompt_id": prompt_id,
                                "essay_id": essay_id, "trait": trait,
                                "true_level": float(batch.raw_scores[i, ti].item()),
                                "pred_level": map_prediction(pred, meta.valid_scores[trait]),
                                "pred_normalized": pred, "levels": list(meta.valid_scores[trait]),
                            })
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as h: json.dump({"rows": rows}, h, ensure_ascii=False, indent=2)


if __name__ == "__main__": main()
